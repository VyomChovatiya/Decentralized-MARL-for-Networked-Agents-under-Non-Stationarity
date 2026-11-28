"""
Non-Stationarity Shock Controller (Track 2 / Track 3)
Supports 6 decoupled shock regimes:
  - sensor_spoofing: OOD observation corruption + action override
  - stealthy_action: Zero observation corruption; action policy shift only
  - transient: Shock activates at shock_step and turns off at shock_end_step
  - migrating: Shocked cluster shifts to a new node subset across phases
  - contagious: Faults propagate probabilistically along physical graph edges
  - topology_churn: Dynamic physical edge dropouts per episode
"""
from typing import List, Dict, Optional, Set
import numpy as np
import networkx as nx


VALID_SHOCK_REGIMES = {
    "reward_redistribution",
    "sensor_spoofing",
    "stealthy_action",
    "transient",
    "migrating",
    "contagious",
    "topology_churn",
}


class NonStationarityShockController:
    """
    Manages mid-training policy, observation, and topology perturbations on a subset of agents.
    """

    def __init__(
        self,
        shock_step: Optional[int] = 500,
        fraction: float = 0.3,
        selection_mode: str = "random",
        behavior: str = "adversarial",
        graph: Optional[nx.Graph] = None,
        num_agents: int = 10,
        seed: int = 42,
        shock_regime: str = "sensor_spoofing",
        shock_end_step: Optional[int] = None,
        corrupt_obs: Optional[bool] = None,
        corrupt_actions: Optional[bool] = None,
        act_dim: int = 2,
        migrate_interval: int = 30,
        contagion_prob: float = 0.15,
        max_contagion_fraction: float = 0.5,
        edge_drop_prob: float = 0.25,
        reward_strength: float = 1.0,
        redistribute_rewards: bool = False,
    ):
        self.shock_step = shock_step
        self.fraction = float(fraction)
        if not 0 <= self.fraction <= 1:
            raise ValueError("fraction must be in [0, 1]")
        if not np.isfinite(reward_strength) or reward_strength < 0:
            raise ValueError("reward_strength must be finite and nonnegative")
        self.reward_strength = float(reward_strength)
        self.redistribute_rewards = redistribute_rewards or shock_regime == "reward_redistribution"
        count = int(np.floor(num_agents * self.fraction + 0.5))
        if self.redistribute_rewards and self.fraction > 0 and count < 2:
            raise ValueError("Reward redistribution requires at least two selected agents")
        self.selection_mode = selection_mode.lower() if selection_mode else "none"
        self.behavior = behavior
        self.graph = graph
        self.num_agents = num_agents
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.act_dim = max(2, int(act_dim))

        self.shock_regime = (shock_regime or "sensor_spoofing").lower()
        if self.shock_regime not in VALID_SHOCK_REGIMES:
            raise ValueError(
                f"Unknown shock_regime '{shock_regime}'. Choose from {sorted(VALID_SHOCK_REGIMES)}"
            )

        if shock_step is not None and shock_step >= 0 and self.shock_regime == "transient":
            self.shock_end_step = (
                shock_end_step if shock_end_step is not None else shock_step + 35
            )
        else:
            self.shock_end_step = shock_end_step

        self.migrate_interval = max(1, int(migrate_interval))
        self.contagion_prob = float(contagion_prob)
        self.max_contagion_fraction = float(max_contagion_fraction)
        self.edge_drop_prob = float(edge_drop_prob)

        # Resolve decoupled observation vs action corruption flags
        if corrupt_obs is not None:
            self.corrupt_obs = bool(corrupt_obs)
        elif self.shock_regime in {"stealthy_action", "topology_churn", "reward_redistribution"}:
            self.corrupt_obs = False
        else:
            self.corrupt_obs = True

        if corrupt_actions is not None:
            self.corrupt_actions = bool(corrupt_actions)
        elif self.shock_regime in {"topology_churn", "reward_redistribution"}:
            self.corrupt_actions = False
        else:
            self.corrupt_actions = True

        self._disabled = (
            shock_step is None
            or shock_step < 0
            or (self.shock_regime != "topology_churn" and (self.fraction <= 0.0 or self.selection_mode == "none"))
        )

        if self._disabled or self.shock_regime == "topology_churn" and not self.corrupt_actions and not self.corrupt_obs:
            self.initial_shocked_nodes: List[int] = []
        else:
            k = max(1, int(np.floor(num_agents * self.fraction + 0.5)))
            if self.selection_mode == "hubs" and graph is not None:
                degree_order = sorted(graph.degree, key=lambda x: (-x[1], x[0]))
                self.initial_shocked_nodes = [int(node) for node, _ in degree_order[:k]]
            elif (
                self.selection_mode in ["boundary", "periphery", "peripheral"]
                and graph is not None
            ):
                degree_order = sorted(graph.degree, key=lambda x: (x[1], x[0]))
                self.initial_shocked_nodes = [int(node) for node, _ in degree_order[:k]]
            else:
                self.initial_shocked_nodes = [
                    int(x) for x in self.rng.choice(num_agents, size=k, replace=False)
                ]

        self.shocked_nodes: List[int] = list(self.initial_shocked_nodes)
        self.shocked_agents: Set[str] = {f"agent_{i}" for i in self.shocked_nodes}
        self.is_active: bool = False
        self._last_episode_seen: Optional[int] = None
        self._migration_phase: int = 0
        self._cached_churn_ep: Optional[int] = None
        self._cached_churn_adj: Optional[np.ndarray] = None

        # Precompute node permutation for deterministic disjoint migration phases
        self._migration_order = list(self.rng.permutation(num_agents))

    @property
    def has_compromised_agents(self) -> bool:
        """True if individual agents are compromised (actions or obs overridden) right now."""
        return bool(
            self.is_active
            and len(self.shocked_agents) > 0
            and (self.corrupt_actions or self.corrupt_obs)
        )

    def _sync_agent_set(self) -> None:
        self.shocked_agents = {f"agent_{i}" for i in self.shocked_nodes}

    def check_and_update(self, current_step: int) -> bool:
        """Returns True if shock is active at current_step (1-based episode index)."""
        if self._disabled:
            self.is_active = False
            return False

        if self.shock_regime != "topology_churn" and len(self.shocked_nodes) == 0:
            self.is_active = False
            return False

        if current_step < self.shock_step:
            self.is_active = False
            return False

        if self.shock_end_step is not None and current_step >= self.shock_end_step:
            self.is_active = False
            return False

        self.is_active = True
        return True

    def on_episode_start(self, current_step: int) -> bool:
        """
        Update episode-level shock dynamics (migration, contagion, churn) once per episode.
        Returns whether the shock is active at current_step.
        """
        active = self.check_and_update(current_step)
        if self._last_episode_seen == current_step:
            return active
        self._last_episode_seen = current_step

        if not active:
            return False

        if self.shock_regime == "migrating":
            phase = (current_step - self.shock_step) // self.migrate_interval
            if phase != self._migration_phase:
                self._migration_phase = phase
                k = max(1, len(self.initial_shocked_nodes))
                if phase == 0:
                    self.shocked_nodes = list(self.initial_shocked_nodes)
                else:
                    # Pick a disjoint block from migration order
                    pool = [n for n in self._migration_order if n not in self.shocked_nodes]
                    if len(pool) < k:
                        pool = self._migration_order
                    offset = ((phase - 1) * k) % max(1, len(pool))
                    shifted = pool[offset:] + pool[:offset]
                    self.shocked_nodes = [int(n) for n in shifted[:k]]
                self._sync_agent_set()

        elif self.shock_regime == "contagious" and current_step > self.shock_step:
            max_nodes = max(
                len(self.initial_shocked_nodes),
                int(round(self.num_agents * self.max_contagion_fraction)),
            )
            if len(self.shocked_nodes) < max_nodes and self.graph is not None:
                newly_infected: List[int] = []
                shocked_set = set(self.shocked_nodes)
                for u in self.shocked_nodes:
                    for v in self.graph.neighbors(u):
                        if v not in shocked_set and v not in newly_infected:
                            if self.rng.random() < self.contagion_prob:
                                newly_infected.append(int(v))
                                if len(self.shocked_nodes) + len(newly_infected) >= max_nodes:
                                    break
                    if len(self.shocked_nodes) + len(newly_infected) >= max_nodes:
                        break
                if newly_infected:
                    self.shocked_nodes.extend(newly_infected)
                    self._sync_agent_set()

        return True

    def get_effective_adjacency(self, current_step: int, base_adj: np.ndarray) -> np.ndarray:
        """
        Return physical adjacency matrix for current episode.
        Under 'topology_churn', stochastically drops physical edges while keeping self-loops.
        """
        if self.shock_regime != "topology_churn" or not self.check_and_update(current_step):
            return base_adj

        if self._cached_churn_ep == current_step and self._cached_churn_adj is not None:
            return self._cached_churn_adj

        N = base_adj.shape[0]
        keep_upper = (self.rng.random((N, N)) >= self.edge_drop_prob).astype(np.float32)
        keep_upper = np.triu(keep_upper, k=1)
        keep_sym = keep_upper + keep_upper.T
        np.fill_diagonal(keep_sym, 1.0)
        churned = (base_adj * keep_sym).astype(np.float32)
        self._cached_churn_ep = current_step
        self._cached_churn_adj = churned
        return churned

    def apply_shock_observations(
        self, current_step: int, obs: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        Applies non-stationary feature shift to shocked agents' observations if enabled.
        Under 'stealthy_action', observations remain completely unmodified.
        """
        if not self.check_and_update(current_step) or not self.corrupt_obs:
            return obs

        modified_obs = {k: v.copy() for k, v in obs.items()}
        for agent_id in self.shocked_agents:
            if agent_id not in modified_obs:
                continue
            vec = modified_obs[agent_id]
            dim = vec.shape[0]
            if self.behavior == "adversarial":
                if dim == 3:
                    vec[0] = -vec[0] * 3.5
                    vec[1] = -vec[1] * 4.0 - 3.5
                else:
                    sl = slice(0, max(1, dim - 1))
                    vec[sl] = -vec[sl] * 3.5 - 2.0
            elif self.behavior == "random":
                if dim >= 2:
                    vec[0] = float(self.rng.choice([-3.0, 3.0]))
                    vec[1:max(2, dim - 1)] = self.rng.normal(
                        0.0, 4.5, size=max(1, dim - 2)
                    ).astype(np.float32)
                else:
                    vec[0] = float(self.rng.normal(0.0, 4.5))
            elif self.behavior == "stubborn_0":
                sl = slice(0, max(1, dim - 1))
                vec[sl] = -3.8
            elif self.behavior == "stubborn_1":
                sl = slice(0, max(1, dim - 1))
                vec[sl] = 3.8
            modified_obs[agent_id] = vec
        return modified_obs

    def apply_shock_actions(
        self, current_step: int, actions: Dict[str, int]
    ) -> Dict[str, int]:
        """
        Overrides actions of shocked agents if shock is active and corrupt_actions is True.
        """
        if not self.check_and_update(current_step) or not self.corrupt_actions:
            return actions

        modified_actions = dict(actions)
        for agent_id in self.shocked_agents:
            if agent_id not in modified_actions:
                continue
            if self.behavior == "random":
                modified_actions[agent_id] = int(self.rng.integers(0, self.act_dim))
            elif self.behavior == "adversarial":
                orig_act = int(actions.get(agent_id, 0))
                modified_actions[agent_id] = (orig_act + 1) % self.act_dim
            elif self.behavior == "stubborn_0":
                modified_actions[agent_id] = 0
            elif self.behavior == "stubborn_1":
                modified_actions[agent_id] = min(1, self.act_dim - 1)
        return modified_actions

    def apply_shock_rewards(self, current_step, rewards):
        """Return learning rewards and zero-sum transfers; never mutate native rewards."""
        learning = dict(rewards)
        transfers = {a: 0.0 for a in rewards}
        if not self.redistribute_rewards or not self.check_and_update(current_step):
            return learning, transfers
        selected = sorted(self.shocked_agents.intersection(rewards))
        if len(selected) < 2:
            return learning, transfers
        values = np.array([rewards[a] for a in selected], dtype=np.float64)
        delta = self.reward_strength * (values - values.mean())
        delta[-1] = -delta[:-1].sum()
        for a, d in zip(selected, delta):
            transfers[a] = float(d)
            learning[a] += float(d)
        return learning, transfers
