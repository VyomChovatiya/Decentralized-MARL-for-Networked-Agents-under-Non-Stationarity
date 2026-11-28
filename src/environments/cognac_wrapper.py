"""
COGNAC Benchmark Environment Wrapper (Track 1 / Track 4)
Unifies native NetworkedConsensusEnv with the official NeurIPS 2025 COGNAC
PettingZoo environments (SysAdmin, BinaryConsensus, FirefightingGraph, MultiCommodityFlow).
"""
import math
from typing import Dict, Any, Tuple, List, Optional, Set
import networkx as nx
import numpy as np

from .graphs import generate_topology
from .toy_consensus import NetworkedConsensusEnv

try:
    import cognac.env as cognac_env
    COGNAC_AVAILABLE = True
except ImportError:  # pragma: no cover
    cognac_env = None
    COGNAC_AVAILABLE = False


def _closest_grid_factors(num_agents: int) -> Tuple[int, int]:
    side_a = int(math.isqrt(num_agents))
    while num_agents % side_a != 0 and side_a > 1:
        side_a -= 1
    return side_a, num_agents // side_a


class CognacEnvAdapter:
    """
    Adapter exposing official COGNAC PettingZoo environments through the same
    interface as NetworkedConsensusEnv:
      - attributes: agents, num_agents, obs_dim, act_dim, graph, max_steps
      - methods: reset(seed=...), step(actions, shocked_agents=...)
    """

    def __init__(
        self,
        env_name: str,
        topology_type: str = "ring",
        num_agents: int = 10,
        max_steps: int = 40,
        graph: Optional[nx.Graph] = None,
        seed: int = 42,
        **kwargs,
    ):
        if not COGNAC_AVAILABLE:
            raise ImportError(
                "Official 'cognac' package is not installed. Run `pip install cognac`."
            )

        self.env_name = env_name.lower()
        self.max_steps = int(max_steps)
        self.seed = int(seed)
        self.current_step = 0

        if self.env_name == "cognac_firefighting":
            # Row firefighting couples adjacent houses in a 1D chain
            self.graph = nx.path_graph(num_agents) if graph is None else graph
            self.num_agents = self.graph.number_of_nodes()
            self._raw_env = cognac_env.RowFireFightingGraphEnvironment(
                n=self.num_agents,
                max_steps=self.max_steps,
                max_fire_level=int(kwargs.get("max_fire_level", 3)),
                is_shared_reward=bool(kwargs.get("is_shared_reward", False)),
            )
            self._raw_keys = list(range(self.num_agents))
            self.act_dim = 2
            self.obs_dim = 1 + self.act_dim + 1  # [flame_obs, prev_act_onehot, norm_pos]

        elif self.env_name == "cognac_firefighting_grid":
            h, w = _closest_grid_factors(num_agents)
            self.num_agents = h * w
            G_grid = nx.grid_2d_graph(h, w)
            self.graph = nx.convert_node_labels_to_integers(G_grid)
            self._raw_env = cognac_env.GridFireFightingGraphEnvironment(
                n_width=w,
                n_height=h,
                max_steps=self.max_steps,
                max_fire_level=int(kwargs.get("max_fire_level", 3)),
                is_shared_reward=bool(kwargs.get("is_shared_reward", False)),
            )
            self._raw_keys = [(r, c) for r in range(h) for c in range(w)]
            self.act_dim = 4
            self.obs_dim = 1 + self.act_dim + 1  # [flame_obs, prev_act_onehot, norm_deg]

        elif self.env_name == "cognac_sysadmin":
            self.graph = (
                graph
                if graph is not None
                else generate_topology(topology_type, num_agents, seed=seed, **kwargs)
            )
            self.num_agents = self.graph.number_of_nodes()
            A_raw = nx.to_numpy_array(self.graph, dtype=np.float64)
            np.fill_diagonal(A_raw, 0.0)
            # Scale influence matrix into valid probability range [0, 1]
            row_max = max(1.0, float(np.max(A_raw.sum(axis=1))))
            A_prob = 0.6 * (A_raw / row_max) if row_max > 1.0 else 0.4 * A_raw
            self._raw_env = cognac_env.SysAdminNetworkEnvironment(
                adjacency_matrix=A_prob,
                max_steps=self.max_steps,
                show_neighborhood_state=False,
                is_shared_reward=bool(kwargs.get("is_shared_reward", False)),
                base_arrival_rate=float(kwargs.get("base_arrival_rate", 0.45)),
                base_fail_rate=float(kwargs.get("base_fail_rate", 0.10)),
                dead_rate_multiplier=float(kwargs.get("dead_rate_multiplier", 0.12)),
            )
            self._raw_keys = list(range(self.num_agents))
            self.act_dim = 2
            self.obs_dim = 7  # onehot(status=3) + onehot(job=3) + norm_deg

        elif self.env_name == "cognac_consensus":
            self.graph = (
                graph
                if graph is not None
                else generate_topology(topology_type, num_agents, seed=seed, **kwargs)
            )
            self.num_agents = self.graph.number_of_nodes()
            A_raw = nx.to_numpy_array(self.graph, dtype=np.float64)
            np.fill_diagonal(A_raw, 0.0)
            A_prob = 0.5 * A_raw
            self._raw_env = cognac_env.BinaryConsensusNetworkEnvironment(
                adjacency_matrix=A_prob,
                max_steps=self.max_steps + 1,
                show_neighborhood_state=False,
                is_shared_reward=bool(kwargs.get("is_shared_reward", False)),
            )
            self._raw_keys = list(range(self.num_agents))
            self.act_dim = 2
            self.obs_dim = 2  # [signed_binary_state, norm_deg]

        elif self.env_name == "cognac_flow":
            self.graph = (
                graph
                if graph is not None
                else generate_topology(topology_type, num_agents, seed=seed, **kwargs)
            )
            self.num_agents = self.graph.number_of_nodes()
            A_raw = nx.to_numpy_array(self.graph, dtype=np.float64)
            np.fill_diagonal(A_raw, 0.0)
            self._n_commodities = int(kwargs.get("n_commodities", 3))
            self._max_capacity = int(kwargs.get("max_capacity", 50))
            self._raw_env = cognac_env.MultiCommodityFlowEnvironment(
                adjacency_matrix=A_raw,
                n_commodities=self._n_commodities,
                max_capacity=self._max_capacity,
                max_steps=self.max_steps,
                is_shared_reward=bool(kwargs.get("is_shared_reward", False)),
            )
            self._raw_keys = list(range(self.num_agents))
            self.act_dim = 4
            self.obs_dim = 3 * self._n_commodities + 1

        else:
            raise ValueError(f"Unsupported COGNAC env_name: {env_name}")

        self.agents: List[str] = [f"agent_{i}" for i in range(self.num_agents)]
        self._id_to_raw = {f"agent_{i}": k for i, k in enumerate(self._raw_keys)}
        self._norm_degrees = np.array(
            [self.graph.degree(i) / max(1, self.num_agents - 1) for i in range(self.num_agents)],
            dtype=np.float32,
        )
        self._prev_actions = np.zeros(self.num_agents, dtype=np.int64)

    def _encode_obs(self, raw_obs: Dict[Any, np.ndarray]) -> Dict[str, np.ndarray]:
        encoded: Dict[str, np.ndarray] = {}
        for i, agent_id in enumerate(self.agents):
            rk = self._raw_keys[i]
            val = np.asarray(raw_obs[rk], dtype=np.float32).reshape(-1)
            deg = self._norm_degrees[i]

            if self.env_name == "cognac_sysadmin":
                status = int(np.clip(round(float(val[0])), 0, 2))
                job = int(np.clip(round(float(val[1])), 0, 2))
                vec = np.zeros(7, dtype=np.float32)
                vec[status] = 1.0
                vec[3 + job] = 1.0
                vec[6] = deg
                encoded[agent_id] = vec

            elif self.env_name == "cognac_consensus":
                s = float(val[0])
                encoded[agent_id] = np.array([2.0 * s - 1.0, deg], dtype=np.float32)

            elif self.env_name in {"cognac_firefighting", "cognac_firefighting_grid"}:
                vec = np.zeros(self.obs_dim, dtype=np.float32)
                vec[0] = float(val[0])
                vec[1 + int(self._prev_actions[i])] = 1.0
                vec[-1] = (
                    float(i / max(1, self.num_agents - 1))
                    if self.env_name == "cognac_firefighting"
                    else deg
                )
                encoded[agent_id] = vec

            elif self.env_name == "cognac_flow":
                commodities = np.asarray(
                    self._raw_env.network.nodes[rk].get("commodities", np.zeros(self._n_commodities)),
                    dtype=np.float32,
                ) / max(1.0, float(self._max_capacity))
                inflows = val.reshape(-1, self._n_commodities) / max(1.0, float(self._max_capacity))
                in_mean = inflows.mean(axis=0) if inflows.shape[0] > 0 else np.zeros(self._n_commodities, dtype=np.float32)
                in_max = inflows.max(axis=0) if inflows.shape[0] > 0 else np.zeros(self._n_commodities, dtype=np.float32)
                encoded[agent_id] = np.concatenate(
                    [commodities, in_mean, in_max, np.array([deg], dtype=np.float32)]
                ).astype(np.float32)

        return encoded

    def _map_actions_to_raw(self, actions: Dict[str, int]) -> Dict[Any, Any]:
        raw_actions: Dict[Any, Any] = {}
        for i, agent_id in enumerate(self.agents):
            rk = self._raw_keys[i]
            act = int(actions.get(agent_id, 0))
            self._prev_actions[i] = act

            if self.env_name == "cognac_flow":
                out_edges = list(self._raw_env.network.out_edges(rk))
                out_deg = len(out_edges)
                if out_deg == 0:
                    raw_actions[rk] = np.zeros((0,), dtype=np.float32)
                else:
                    mat = np.full((self._n_commodities, out_deg), 0.1, dtype=np.float32)
                    if act == 0:
                        mat.fill(1.0 / out_deg)
                    elif act == 1:
                        mat[:, 0] = 1.0
                    elif act == 2:
                        mat[:, -1] = 1.0
                    else:
                        for c in range(self._n_commodities):
                            mat[c, c % out_deg] = 1.0
                    raw_actions[rk] = mat
            else:
                raw_actions[rk] = act
        return raw_actions

    def _compute_status_info(self, shocked_agents: Optional[Set[str]] = None) -> Dict[str, Any]:
        shocked_idx = (
            {int(a.split("_")[1]) for a in shocked_agents if "_" in a}
            if shocked_agents
            else set()
        )
        active = [i for i in range(self.num_agents) if i not in shocked_idx]
        if not active:
            active = list(range(self.num_agents))

        if self.env_name == "cognac_sysadmin":
            statuses = self._raw_env._state[active, 0]
            working_ratio = float(np.mean(statuses == 0))
            return {
                "working_ratio": working_ratio,
                "consensus": bool(working_ratio >= 0.75),
                "step": self.current_step,
            }
        elif self.env_name == "cognac_consensus":
            vals = self._raw_env._state[active]
            consensus = bool(np.all(vals == 0) or np.all(vals == 1))
            maj = float(max(np.mean(vals == 0), np.mean(vals == 1)))
            return {"consensus": consensus, "agreement_ratio": maj, "step": self.current_step}
        elif self.env_name in {"cognac_firefighting", "cognac_firefighting_grid"}:
            mean_fire = float(np.mean(self._raw_env.state))
            extinguished = bool(np.all(self._raw_env.state == 0))
            return {
                "mean_fire_level": mean_fire,
                "consensus": extinguished,
                "step": self.current_step,
            }
        elif self.env_name == "cognac_flow":
            total_stock = float(
                sum(
                    np.sum(d["commodities"])
                    for _, d in self._raw_env.network.nodes(data=True)
                )
            )
            return {"total_stock": total_stock, "consensus": False, "step": self.current_step}
        return {"consensus": False, "step": self.current_step}

    def reset(self, seed: Optional[int] = None) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        eff_seed = self.seed if seed is None else int(seed)
        np.random.seed(eff_seed)
        self.current_step = 0
        self._prev_actions.fill(0)
        raw_obs, _ = self._raw_env.reset(seed=eff_seed)
        obs = self._encode_obs(raw_obs)
        info = self._compute_status_info()
        return obs, info

    def step(
        self,
        actions: Dict[str, int],
        shocked_agents: Optional[Set[str]] = None,
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Any],
    ]:
        self.current_step += 1
        raw_actions = self._map_actions_to_raw(actions)
        raw_obs, raw_rewards, raw_terms, raw_truncs, _ = self._raw_env.step(raw_actions)

        # Normalize COGNAC's termination vs timeout truncation handling
        is_truncated = bool(any(raw_truncs.values())) or (self.current_step >= self.max_steps)
        is_terminated = bool(any(raw_terms.values())) and not is_truncated

        obs = self._encode_obs(raw_obs)
        rewards = {
            agent_id: float(raw_rewards[self._raw_keys[i]])
            for i, agent_id in enumerate(self.agents)
        }
        terminations = {agent_id: is_terminated for agent_id in self.agents}
        truncations = {agent_id: is_truncated for agent_id in self.agents}
        info = self._compute_status_info(shocked_agents=shocked_agents)

        return obs, rewards, terminations, truncations, info


def make_networked_env(
    env_name: str = "consensus",
    topology_type: str = "ring",
    num_agents: int = 10,
    max_steps: int = 40,
    seed: int = 42,
    graph: Optional[nx.Graph] = None,
    **kwargs,
):
    """
    Factory function creating a networked MARL environment.

    Args:
        env_name: 'consensus' (native noisy target consensus), or official COGNAC envs:
                  'cognac_sysadmin', 'cognac_consensus', 'cognac_firefighting',
                  'cognac_firefighting_grid', 'cognac_flow'
        topology_type: 'ring', 'grid', 'erdos_renyi', 'scale_free',
                       'watts_strogatz', 'sbm', 'regular'
        num_agents: number of networked agents
        max_steps: episode horizon
        seed: random seed
    """
    name = (env_name or "consensus").lower()
    if graph is None:
        if name == "cognac_firefighting":
            G = nx.path_graph(num_agents)
        elif name == "cognac_firefighting_grid":
            h, w = _closest_grid_factors(num_agents)
            G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(h, w))
        else:
            G = generate_topology(topology_type, num_agents, seed=seed, **kwargs)
    else:
        G = graph

    if name in {"consensus", "toy_consensus"}:
        return NetworkedConsensusEnv(
            num_agents=num_agents,
            topology_type=topology_type,
            max_steps=max_steps,
            graph=G,
            seed=seed,
            **kwargs,
        )

    return CognacEnvAdapter(
        env_name=name,
        topology_type=topology_type,
        num_agents=num_agents,
        max_steps=max_steps,
        graph=G,
        seed=seed,
        **kwargs,
    )
