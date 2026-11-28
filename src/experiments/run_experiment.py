"""
Universal Experiment Runner (Track 1–4)
Entry point for training, greedy evaluation, and benchmarking decentralized networked MARL
across IPPO, Networked-PPO, BayesG ablations, GAT-PPO, Median/Trimmed-Mean GNN, GIB, and Gossip PPO.
"""
from typing import Dict, Any, Optional, List
import os
import sys
import time
import platform
import subprocess
import json
import argparse
import copy
import functools
import random

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import yaml
import torch
import numpy as np
from tqdm import tqdm

from src.environments.graphs import (
    get_adjacency_matrix,
    compute_graph_metrics,
    compute_quarantine_spectral_metrics,
)
from src.environments.cognac_wrapper import make_networked_env
from src.algorithms.adaptive_bayesg import AdaptiveBayesGTrainer
from src.algorithms.ippo import IPPOTrainer
from src.algorithms.networked_ppo import NetworkedPPOTrainer
from src.algorithms.bayesg import BayesGTrainer
from src.algorithms.gat_ppo import GATPPOTrainer
from src.algorithms.robust_gnn_ppo import RobustGNNPPOTrainer
from src.algorithms.gib_ppo import GIBPPOTrainer
from src.algorithms.gossip_ppo import IndependentGossipPPOTrainer
from src.experiments.shock_protocol import NonStationarityShockController
from src.evaluation.metrics import compute_experiment_metrics
from src.evaluation.plot_results import plot_learning_curve


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def parse_args():
    parser = argparse.ArgumentParser(description="Networked MARL Experiment Runner")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--env_name", type=str, default=None, help="Environment: consensus, cognac_sysadmin, cognac_consensus, cognac_firefighting, cognac_firefighting_grid, cognac_flow")
    parser.add_argument("--topology", type=str, default=None, help="Topology: ring, grid, erdos_renyi, scale_free, watts_strogatz, sbm, regular")
    parser.add_argument("--num_agents", type=int, default=None, help="Number of agents")
    parser.add_argument("--max_steps", type=int, default=None, help="Max steps per episode")
    parser.add_argument("--algorithm", type=str, default=None, help="Algorithm name")
    parser.add_argument("--bayesg_mode", type=str, default=None, help="BayesG mode: legacy, heuristic_only, pure_elbo, temporal_bayesg")
    parser.add_argument("--k_hops", type=int, default=None, help="Communication radius k")
    parser.add_argument("--total_episodes", type=int, default=None, help="Total training episodes")
    parser.add_argument("--shock_step", type=int, default=None, help="1-based episode when shock triggers (-1 for none)")
    parser.add_argument("--shock_end_step", type=int, default=None, help="1-based episode when transient shock stops")
    parser.add_argument("--reward_strength", type=float, default=None, help="Zero-sum transfer strength")
    parser.add_argument("--redistribute_rewards", action="store_true", help="Compose reward transfers with another shock")
    parser.add_argument("--shock_fraction", type=float, default=None, help="Fraction of nodes shocked")
    parser.add_argument("--selection_mode", type=str, default=None, help="Shock node selection: random, hubs, boundary, none")
    parser.add_argument("--shock_regime", type=str, default=None, help="Shock regime: sensor_spoofing, stealthy_action, transient, migrating, contagious, topology_churn")
    parser.add_argument("--shock_behavior", type=str, default=None, help="Shock behavior: adversarial, random, stubborn_0, stubborn_1")
    parser.add_argument("--train_on_shocked", action="store_true", help="Include overridden shocked agents in PPO buffer updates")
    parser.add_argument("--eval_interval", type=int, default=None, help="Held-out greedy eval interval (0 disables)")
    parser.add_argument("--eval_episodes", type=int, default=None, help="Episodes per held-out eval checkpoint")
    parser.add_argument("--device", type=str, default=None, help="Device override: auto, cpu, cuda, xpu")
    parser.add_argument("--output_dir", type=str, default="results/run_latest", help="Output directory")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--record_trajectory", action="store_true", help="Save per-episode graph snapshots for interactive demo")
    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    if config_path and os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f) or {}
    return {}


def build_trainer(
    algorithm: str,
    obs_dim: int,
    act_dim: int,
    hidden_dim: int,
    k_hops: int,
    lr: float,
    gamma: float,
    gae_lambda: float,
    clip_ratio: float,
    epochs: int,
    device: str,
    num_agents: int = 10,
    bayesg_mode: Optional[str] = None,
    adaptive_options: Optional[Dict] = None,
):
    algo = algorithm.lower()
    if algo == "bayesg_adaptive":
        return AdaptiveBayesGTrainer(obs_dim=obs_dim,act_dim=act_dim,gnn_dim=hidden_dim,
            k_hops=k_hops,lr=lr,gamma=gamma,gae_lambda=gae_lambda,clip_ratio=clip_ratio,
            epochs=epochs,device=device,**(adaptive_options or {}))
    if algo == "ippo":
        return IPPOTrainer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=hidden_dim,
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            epochs=epochs,
            device=device,
        )
    elif algo in {"networked_ppo", "gnn", "net_ppo"}:
        return NetworkedPPOTrainer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            k_hops=k_hops,
            gnn_dim=hidden_dim,
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            epochs=epochs,
            device=device,
        )
    elif algo in {"bayesg", "bayesg_legacy"}:
        return BayesGTrainer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            gnn_dim=hidden_dim,
            k_hops=k_hops,
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            epochs=epochs,
            device=device,
            mode=bayesg_mode or "legacy",
        )
    elif algo in {"bayesg_heuristic", "bayesg_heuristic_only", "heuristic_only"}:
        return BayesGTrainer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            gnn_dim=hidden_dim,
            k_hops=k_hops,
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            epochs=epochs,
            device=device,
            mode="heuristic_only",
        )
    elif algo in {"bayesg_pure_elbo", "pure_elbo"}:
        return BayesGTrainer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            gnn_dim=hidden_dim,
            k_hops=k_hops,
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            epochs=epochs,
            device=device,
            mode="pure_elbo",
        )
    elif algo in {"bayesg_temporal", "temporal_bayesg"}:
        return BayesGTrainer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            gnn_dim=hidden_dim,
            k_hops=k_hops,
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            epochs=epochs,
            device=device,
            mode="temporal_bayesg",
        )
    elif algo in {"gat_ppo", "gat"}:
        return GATPPOTrainer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            k_hops=k_hops,
            gnn_dim=hidden_dim,
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            epochs=epochs,
            device=device,
        )
    elif algo == "median_gnn":
        return RobustGNNPPOTrainer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            k_hops=k_hops,
            gnn_dim=hidden_dim,
            aggregator="median",
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            epochs=epochs,
            device=device,
        )
    elif algo == "trimmed_mean_gnn":
        return RobustGNNPPOTrainer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            k_hops=k_hops,
            gnn_dim=hidden_dim,
            aggregator="trimmed_mean",
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            epochs=epochs,
            device=device,
        )
    elif algo in {"gib_ppo", "gib"}:
        return GIBPPOTrainer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            k_hops=k_hops,
            gnn_dim=hidden_dim,
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            epochs=epochs,
            device=device,
        )
    elif algo == "independent_ppo":
        return IndependentGossipPPOTrainer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            num_agents=num_agents,
            hidden_dim=min(hidden_dim, 48),
            gossip_enabled=False,
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            epochs=epochs,
            device=device,
        )
    elif algo == "gossip_ppo":
        return IndependentGossipPPOTrainer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            num_agents=num_agents,
            hidden_dim=min(hidden_dim, 48),
            gossip_enabled=True,
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            epochs=epochs,
            device=device,
        )
    else:
        raise ValueError(
            f"Unknown algorithm: {algorithm}. Choose from 'ippo', 'networked_ppo', 'bayesg', "
            "'bayesg_heuristic', 'bayesg_pure_elbo', 'bayesg_temporal', 'gat_ppo', "
            "'median_gnn', 'trimmed_mean_gnn', 'gib_ppo', 'independent_ppo', 'gossip_ppo'."
        )


def _isolated_rng(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
            device = (args[1] if len(args) > 1 else kwargs["trainer"]).device
            devices = [device.index or 0] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                return fn(*args, **kwargs)
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
    return wrapped


@_isolated_rng
def _evaluate_greedy(
    env,
    trainer,
    shock_controller: NonStationarityShockController,
    ep: int,
    adj_ep_tensor: torch.Tensor,
    num_eval_episodes: int,
    base_seed: int,
    device: str,
) -> Dict[str, float]:
    """Run held-out deterministic evaluation without updating parameters or controller state."""
    env = copy.deepcopy(env)
    shock_controller = copy.deepcopy(shock_controller)
    trainer = copy.deepcopy(trainer)
    initial_trainer = copy.deepcopy(trainer)
    initial_controller = copy.deepcopy(shock_controller)
    eval_learning_returns = []
    eval_returns: List[float] = []
    eval_successes: List[float] = []
    num_agents = env.num_agents
    has_comp = shock_controller.has_compromised_agents
    active_ids = (
        [a for a in env.agents if a not in shock_controller.shocked_agents]
        if has_comp
        else list(env.agents)
    )
    if not active_ids:
        active_ids = list(env.agents)

    saved_temporal_state = (
        trainer.get_temporal_state() if hasattr(trainer, "get_temporal_state") else None
    )

    for j in range(num_eval_episodes):
        trainer = copy.deepcopy(initial_trainer)
        shock_controller = copy.deepcopy(initial_controller)
        trainer.reset_episode(num_agents)
        obs, _ = env.reset(seed=base_seed * 50000 + ep * 100 + j)
        obs = shock_controller.apply_shock_observations(ep, obs)
        prev_exec_t: Optional[torch.Tensor] = None
        ep_learning = 0.0
        ep_r = 0.0
        ep_succ = False
        done = False

        while not done:
            obs_np = np.stack([obs[a] for a in env.agents], axis=0)
            obs_t = torch.tensor(obs_np, dtype=torch.float32, device=device)
            out = trainer.select_action(
                obs_t, adj_ep_tensor, eval_mode=True, prev_action=prev_exec_t
            )
            actions_t = out[0]
            actions_dict = {
                aid: int(actions_t[i].item()) for i, aid in enumerate(env.agents)
            }
            eff_actions = shock_controller.apply_shock_actions(ep, actions_dict)
            active_shock_set = shock_controller.shocked_agents if has_comp else None

            obs, rewards, terms, truncs, step_info = env.step(
                eff_actions, shocked_agents=active_shock_set
            )
            obs = shock_controller.apply_shock_observations(ep, obs)
            prev_exec_t = torch.tensor(
                [eff_actions[a] for a in env.agents], dtype=torch.int64, device=device
            )
            learning_rewards, _ = shock_controller.apply_shock_rewards(ep, rewards)
            ep_learning += float(np.mean(list(learning_rewards.values())))
            if hasattr(trainer, "observe_outcome"):
                trainer.observe_outcome(prev_exec_t,[learning_rewards[a] for a in env.agents])
            elif hasattr(trainer, "observe_executed_actions"):
                trainer.observe_executed_actions(prev_exec_t)

            step_r = sum(rewards[a] for a in active_ids) / len(active_ids)
            ep_r += step_r
            if step_info.get("consensus", False):
                ep_succ = True
            done = any(terms.values()) or any(truncs.values())

        eval_learning_returns.append(ep_learning)
        eval_returns.append(float(ep_r))
        eval_successes.append(1.0 if ep_succ else 0.0)

    if saved_temporal_state is not None and hasattr(trainer, "set_temporal_state"):
        trainer.set_temporal_state(saved_temporal_state)

    return {
        "eval_learning_return": float(np.mean(eval_learning_returns)),
        "eval_return": float(np.mean(eval_returns)),
        "eval_success_rate": float(np.mean(eval_successes)),
    }


def run_single_experiment(
    topology: str = "ring",
    num_agents: int = 10,
    algorithm: str = "ippo",
    k_hops: int = 1,
    hidden_dim: int = 64,
    max_steps: int = 35,
    total_episodes: int = 120,
    lr: float = 1e-3,
    gamma: float = 0.98,
    gae_lambda: float = 0.95,
    clip_ratio: float = 0.2,
    epochs: int = 4,
    shock_step: Optional[int] = 60,
    shock_fraction: float = 0.3,
    selection_mode: str = "random",
    shock_behavior: str = "adversarial",
    seed: int = 42,
    output_dir: Optional[str] = None,
    device: Optional[str] = None,
    verbose: bool = True,
    env_name: str = "consensus",
    shock_regime: str = "sensor_spoofing",
    shock_end_step: Optional[int] = None,
    corrupt_obs: Optional[bool] = None,
    corrupt_actions: Optional[bool] = None,
    bayesg_mode: Optional[str] = None,
    train_on_shocked: bool = False,
    eval_interval: int = 0,
    eval_episodes: int = 5,
    record_trajectory: bool = False,
    reward_strength: float = 1.0,
    redistribute_rewards: bool = False,
    env_options: Optional[Dict] = None,
    adaptive_options: Optional[Dict] = None,
) -> Dict[str, Any]:
    resolved_config = {k: copy.deepcopy(v) for k,v in locals().items()}
    if device is None or device == "auto":
        device = get_device()

    t_start = time.perf_counter()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    torch.manual_seed(seed)
    np.random.seed(seed)

    if shock_step is not None and shock_step < 0:
        shock_step = None

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    if verbose:
        print("=" * 68)
        print("[LAUNCH] Decentralized MARL Experiment")
        print(
            f"   Env: {env_name} | Algo: {algorithm.upper()} | Topology: {topology} | "
            f"N={num_agents} | Device: {device}"
        )
        print(
            f"   Episodes: {total_episodes} | Shock Ep: {shock_step} "
            f"({shock_regime}/{selection_mode}/{shock_behavior})"
        )
        print("=" * 68)

    # 1. Environment & Graph Setup
    env = make_networked_env(
        env_name=env_name,
        topology_type=topology,
        num_agents=num_agents,
        max_steps=max_steps,
        seed=seed,
        **(env_options or {}),
    )
    graph = env.graph
    num_agents = env.num_agents
    graph_stats = compute_graph_metrics(graph)
    layout = None
    if record_trajectory:
        from src.evaluation.visualize_demo import _compute_layout
        layout = _compute_layout(graph, topology)
    if verbose:
        print(
            f"[GRAPH] Metrics: Diameter={graph_stats['diameter']}, "
            f"Alg. Connectivity={graph_stats['algebraic_connectivity']:.4f}"
        )

    adj_raw = get_adjacency_matrix(graph, normalized=False)
    adj_with_self = adj_raw + np.eye(num_agents, dtype=np.float32)

    # 2. Shock Controller
    shock_controller = NonStationarityShockController(
        shock_step=shock_step,
        fraction=shock_fraction,
        selection_mode=selection_mode,
        behavior=shock_behavior,
        graph=graph,
        num_agents=num_agents,
        seed=seed,
        shock_regime=shock_regime,
        shock_end_step=shock_end_step,
        corrupt_obs=corrupt_obs,
        corrupt_actions=corrupt_actions,
        act_dim=env.act_dim,
        reward_strength=reward_strength,
        redistribute_rewards=redistribute_rewards,
    )
    if verbose:
        print(
            f"[SHOCK] Initial Targets ({shock_regime}): "
            f"{len(shock_controller.shocked_agents)} nodes {shock_controller.shocked_nodes}"
        )

    # 3. Trainer Setup
    trainer = build_trainer(
        algorithm=algorithm,
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        hidden_dim=hidden_dim,
        k_hops=k_hops,
        lr=lr,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_ratio=clip_ratio,
        epochs=epochs,
        device=device,
        num_agents=num_agents,
        bayesg_mode=bayesg_mode,
        adaptive_options=adaptive_options,
    )
    param_count = trainer.count_parameters()

    episode_returns: List[float] = []
    comm_costs: List[float] = []
    hard_comm_costs: List[float] = []
    discrete_messages: List[float] = []
    successes: List[float] = []
    episode_lengths: List[int] = []
    pre_shock_masks: List[np.ndarray] = []
    post_shock_masks: List[np.ndarray] = []
    post_recovery_masks: List[np.ndarray] = []
    eval_episodes_x: List[int] = []
    eval_returns_list: List[float] = []
    eval_success_list: List[float] = []
    eval_learning_list = []
    trajectory_frames: List[Dict[str, Any]] = []
    reward_history = []
    loss_history = []
    step_frames = []
    if output_dir:
        with open(os.path.join(output_dir,"config.json"),"w") as f:
            json.dump(resolved_config,f,indent=2)
        for name in ("events.jsonl", "steps.jsonl"):
            open(os.path.join(output_dir,name),"w").close()

    # 4. Training Loop
    iterator = tqdm(
        range(1, total_episodes + 1), desc=f"Train {algorithm.upper()}", disable=not verbose
    )
    for ep in iterator:
        shock_controller.on_episode_start(ep)
        adj_ep_raw = shock_controller.get_effective_adjacency(ep, adj_raw)
        adj_ep_with_self = adj_ep_raw.copy()
        np.fill_diagonal(adj_ep_with_self, 1.0)
        adj_ep_tensor = torch.tensor(adj_ep_with_self, dtype=torch.float32, device=device)

        trainer.set_progress(ep / max(1, total_episodes))
        trainer.reset_episode(num_agents)

        obs, _ = env.reset(seed=seed * 1000 + ep)
        obs = shock_controller.apply_shock_observations(ep, obs)

        has_comp = shock_controller.has_compromised_agents
        if has_comp:
            active_agent_ids = [
                a for a in env.agents if a not in shock_controller.shocked_agents
            ]
            if not active_agent_ids:
                active_agent_ids = list(env.agents)
        else:
            active_agent_ids = list(env.agents)

        agent_mask_np = np.array(
            [
                0.0 if (has_comp and not train_on_shocked and a in shock_controller.shocked_agents) else 1.0
                for a in env.agents
            ],
            dtype=np.float32,
        )
        agent_mask_t = torch.tensor(agent_mask_np, dtype=torch.float32, device=device)

        ep_reward = 0.0
        ep_native = np.zeros(num_agents)
        ep_learning = np.zeros(num_agents)
        ep_transfers = np.zeros(num_agents)
        ep_comm: List[float] = []
        ep_hard_comm: List[float] = []
        ep_disc_msgs: List[float] = []
        ep_steps = 0
        ep_success = False
        done = False
        prev_executed_tensor: Optional[torch.Tensor] = None
        last_step_mask: Optional[np.ndarray] = None

        while not done:
            ep_steps += 1
            obs_np = np.stack([obs[a] for a in env.agents], axis=0)
            obs_t = torch.tensor(obs_np, dtype=torch.float32, device=device)

            out = trainer.select_action(
                obs_t, adj_ep_tensor, eval_mode=False, prev_action=prev_executed_tensor
            )
            actions_t, log_probs_t, vals_t = out[0], out[1], out[2]

            actions_dict = {
                agent_id: int(actions_t[i].item())
                for i, agent_id in enumerate(env.agents)
            }

            effective_actions = shock_controller.apply_shock_actions(ep, actions_dict)
            active_shock_set = shock_controller.shocked_agents if has_comp else None

            next_obs, rewards, terms, truncs, step_info = env.step(
                effective_actions, shocked_agents=active_shock_set
            )
            native_rewards = dict(rewards)
            rewards, transfers = shock_controller.apply_shock_rewards(ep, native_rewards)
            ep_native += [native_rewards[a] for a in env.agents]
            ep_learning += [rewards[a] for a in env.agents]
            ep_transfers += [transfers[a] for a in env.agents]
            next_obs = shock_controller.apply_shock_observations(ep, next_obs)

            step_r = sum(native_rewards[a] for a in active_agent_ids) / len(active_agent_ids)
            ep_reward += step_r
            if step_info.get("consensus", False):
                ep_success = True

            terminated = any(terms.values())
            truncated = any(truncs.values()) and not terminated
            done = terminated or truncated

            if truncated:
                next_obs_np = np.stack([next_obs[a] for a in env.agents], axis=0)
                next_obs_t = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
                next_val_t = trainer.compute_value(next_obs_t, adj_ep_tensor)
            else:
                next_val_t = None

            rewards_vec = np.array([rewards[a] for a in env.agents], dtype=np.float32)
            trainer.store_transition(
                obs_t,
                actions_t,
                log_probs_t,
                rewards_vec,
                done,
                vals_t,
                adj=adj_ep_tensor,
                terminated=terminated,
                truncated=truncated,
                next_val=next_val_t,
                agent_mask=agent_mask_t,
                prev_action=prev_executed_tensor,
            )

            prev_executed_tensor = torch.tensor(
                [effective_actions[a] for a in env.agents], dtype=torch.int64, device=device
            )
            if hasattr(trainer, "observe_outcome"):
                trainer.observe_outcome(prev_executed_tensor,rewards_vec)
            elif hasattr(trainer, "observe_executed_actions"):
                trainer.observe_executed_actions(prev_executed_tensor)
            if truncated:
                trainer.buffer.next_values[-1] = trainer.compute_value(next_obs_t, adj_ep_tensor).detach().cpu()
            if record_trajectory and (ep == 1 or ep == total_episodes or ep % 10 == 0 or
                (shock_step is not None and abs(ep-shock_step) <= 1) or
                (shock_end_step is not None and abs(ep-shock_end_step) <= 1)):
                frame = dict(kind="step",episode=ep,step=ep_steps,
                    observations={a:obs[a].tolist() for a in env.agents},
                    actions=effective_actions,native_rewards=native_rewards,
                    learning_rewards=rewards,transfers=transfers,
                    adjacency=adj_ep_raw.tolist(),positions=layout,
                    edge_weights=getattr(trainer,"last_edge_mask",None).tolist() if getattr(trainer,"last_edge_mask",None) is not None else (adj_ep_raw * float(getattr(trainer,"last_comm_cost",0.0)>0)).tolist(),
                    algorithm=algorithm,env_name=env_name,
                    task_info={k:v for k,v in step_info.items() if isinstance(v,(float,int,bool,str))},
                    change_scores=trainer.change.detach().cpu().tolist() if hasattr(trainer,"change") else [],
                    selected_nodes=list(shock_controller.shocked_nodes) if shock_controller.is_active else [])
                step_frames.append(frame)
                if output_dir:
                    with open(os.path.join(output_dir,"steps.jsonl"),"a") as f:
                        f.write(json.dumps(frame)+"\n")

            ep_comm.append(float(getattr(trainer, "last_comm_cost", 0.0)))
            ep_hard_comm.append(float(getattr(trainer, "last_hard_comm_cost", 0.0)))
            ep_disc_msgs.append(float(getattr(trainer, "last_discrete_messages", 0.0)))

            if hasattr(trainer, "last_edge_mask") and trainer.last_edge_mask is not None:
                last_step_mask = trainer.last_edge_mask.copy()
                if shock_step is not None:
                    if max(1, shock_step - 15) <= ep < shock_step:
                        pre_shock_masks.append(last_step_mask)
                    elif ep >= shock_step + 5 and (
                        shock_controller.shock_end_step is None
                        or ep < shock_controller.shock_end_step
                    ):
                        post_shock_masks.append(last_step_mask)
                    elif (
                        shock_controller.shock_end_step is not None
                        and ep >= shock_controller.shock_end_step + 5
                    ):
                        post_recovery_masks.append(last_step_mask)

            obs = next_obs

        losses = trainer.update(adj_ep_tensor)
        loss_history.append(losses)
        selected = shock_controller.shocked_nodes if shock_controller.is_active else []
        other = [i for i in range(num_agents) if i not in selected]
        reward_summary = dict(native=ep_native.tolist(),learning=ep_learning.tolist(),
            transfers=ep_transfers.tolist(),dispersion=float(np.std(ep_learning)),
            conservation_error=float(abs(ep_transfers.sum())),
            selected_return=float(ep_learning[selected].mean()) if selected else None,
            unselected_return=float(ep_learning[other].mean()) if other else None)
        reward_history.append(reward_summary)
        if output_dir:
            with open(os.path.join(output_dir,"events.jsonl"),"a") as f:
                f.write(json.dumps(dict(kind="episode",episode=ep,total=total_episodes,
                    native_return=ep_reward,rewards=reward_summary,losses=losses))+"\n")

        episode_returns.append(float(ep_reward))
        comm_costs.append(float(np.mean(ep_comm)) if ep_comm else 0.0)
        hard_comm_costs.append(float(np.mean(ep_hard_comm)) if ep_hard_comm else 0.0)
        discrete_messages.append(float(np.mean(ep_disc_msgs)) if ep_disc_msgs else 0.0)
        successes.append(1.0 if ep_success else 0.0)
        episode_lengths.append(int(ep_steps))

        if eval_interval > 0 and (ep % eval_interval == 0 or ep == total_episodes):
            ev = _evaluate_greedy(
                env, trainer, shock_controller, ep, adj_ep_tensor, eval_episodes, seed, device
            )
            eval_episodes_x.append(ep)
            eval_returns_list.append(ev["eval_return"])
            eval_learning_list.append(ev["eval_learning_return"])
            eval_success_list.append(ev["eval_success_rate"])

        if record_trajectory:
            node_states = [float(obs[a][0]) for a in env.agents]
            frame: Dict[str, Any] = {
                "episode": ep,
                "return": round(float(ep_reward), 3),
                "success": bool(ep_success),
                "shock_active": bool(shock_controller.is_active),
                "shocked_nodes": list(shock_controller.shocked_nodes) if shock_controller.is_active else [],
                "node_states": [round(x, 3) for x in node_states],
                "comm_cost": round(comm_costs[-1], 4),
            }
            if last_step_mask is not None:
                frame["edge_mask"] = np.round(last_step_mask, 3).tolist()
            else:
                frame["edge_mask"] = (adj_ep_raw > 0).astype(float).tolist()
            trajectory_frames.append(frame)

        if verbose and (ep % 10 == 0 or ep == total_episodes):
            recent_mean = np.mean(episode_returns[-10:])
            iterator.set_postfix(
                {"Return": f"{recent_mean:.2f}", "Comm": f"{comm_costs[-1]:.2f}"}
            )

    wall_time_sec = float(time.perf_counter() - t_start)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
        if device.startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )

    # 5. Compute Final Metrics & Save Artifacts
    metrics = compute_experiment_metrics(
        episode_returns,
        shock_step=shock_step,
        comm_costs=comm_costs,
        successes=successes,
        episode_lengths=episode_lengths,
        discrete_messages=discrete_messages,
    )
    metrics["algorithm"] = algorithm
    metrics["bayesg_mode"] = bayesg_mode
    metrics["env_name"] = env_name
    metrics["topology"] = topology
    metrics["num_agents"] = num_agents
    metrics["seed"] = seed
    metrics["shock_step"] = shock_step
    metrics["shock_end_step"] = shock_controller.shock_end_step
    metrics["shock_regime"] = shock_regime
    metrics["shock_behavior"] = shock_behavior
    metrics["selection_mode"] = selection_mode
    metrics["shocked_nodes"] = shock_controller.shocked_nodes
    metrics["initial_shocked_nodes"] = shock_controller.initial_shocked_nodes
    metrics["graph_stats"] = graph_stats
    metrics["returns"] = episode_returns
    metrics["comm_costs"] = comm_costs
    metrics["hard_comm_costs"] = hard_comm_costs
    metrics["discrete_messages"] = discrete_messages
    metrics["successes"] = successes
    metrics["episode_lengths"] = episode_lengths
    metrics["adj_matrix"] = adj_raw.tolist()

    if eval_episodes_x:
        metrics["eval_episodes_x"] = eval_episodes_x
        metrics["eval_returns"] = eval_returns_list
        metrics["eval_learning_returns"] = eval_learning_list
        metrics["eval_successes"] = eval_success_list
        metrics["eval_final_return"] = float(eval_returns_list[-1])
        if shock_step is not None:
            post_ev = [
                r for x, r in zip(eval_episodes_x, eval_returns_list) if x >= shock_step
            ]
            if post_ev:
                metrics["eval_post_shock_return"] = float(np.mean(post_ev))

    if pre_shock_masks:
        metrics["pre_shock_mask"] = np.mean(pre_shock_masks, axis=0).tolist()
    if post_shock_masks:
        post_mask_arr = np.mean(post_shock_masks, axis=0)
        metrics["post_shock_mask"] = post_mask_arr.tolist()
        metrics["quarantine_spectral_stats"] = compute_quarantine_spectral_metrics(
            graph, post_mask_arr, shock_controller.shocked_nodes
        )
    if post_recovery_masks:
        metrics["post_recovery_mask"] = np.mean(post_recovery_masks, axis=0).tolist()

    if record_trajectory:
        metrics["trajectory_frames"] = trajectory_frames

    # Reproducibility & compute provenance
    metrics["wall_time_sec"] = wall_time_sec
    metrics["peak_vram_mb"] = peak_vram_mb
    metrics["param_count"] = param_count
    metrics["provenance"] = {
        "git_sha": _get_git_sha(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": device,
        "cuda_name": torch.cuda.get_device_name(0)
        if device.startswith("cuda") and torch.cuda.is_available()
        else None,
        "resolved_config": {
            "env_name": env_name,
            "topology": topology,
            "num_agents": num_agents,
            "algorithm": algorithm,
            "bayesg_mode": bayesg_mode,
            "k_hops": k_hops,
            "hidden_dim": hidden_dim,
            "max_steps": max_steps,
            "total_episodes": total_episodes,
            "lr": lr,
            "gamma": gamma,
            "gae_lambda": gae_lambda,
            "clip_ratio": clip_ratio,
            "epochs": epochs,
            "shock_step": shock_step,
            "shock_end_step": shock_controller.shock_end_step,
            "shock_fraction": shock_fraction,
            "selection_mode": selection_mode,
            "shock_regime": shock_regime,
            "shock_behavior": shock_behavior,
            "train_on_shocked": train_on_shocked,
            "seed": seed,
        },
    }

    metrics["reward_history"] = reward_history
    metrics["loss_history"] = loss_history
    metrics["step_frames"] = step_frames
    metrics["provenance"]["resolved_config"] = resolved_config
    metrics["provenance"]["git_dirty"] = bool(subprocess.check_output(["git","status","--porcelain"],text=True).strip())
    if output_dir:
        checkpoint = {name: module.state_dict() for name,module in vars(trainer).items() if isinstance(module,torch.nn.Module)}
        checkpoint["config"] = resolved_config
        if hasattr(trainer,"get_temporal_state"):
            checkpoint["temporal_state"] = trainer.get_temporal_state()
        torch.save(checkpoint,os.path.join(output_dir,"model.pt"))
        metrics_path = os.path.join(output_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        plot_path = os.path.join(output_dir, "learning_curve.png")
        plot_learning_curve(
            episode_returns,
            title=f"{algorithm.upper()} on {topology.capitalize()} ({env_name}, N={num_agents})",
            shock_step=shock_step,
            save_path=plot_path,
        )

    if verbose:
        print("\n" + "=" * 68)
        print(f"[DONE] Run Complete in {wall_time_sec:.2f}s | Params: {param_count:,}")
        print(f"   Mean Return: {metrics['mean_return']:.3f} | Final Return: {metrics['final_mean_return']:.3f}")
        print(f"   Instability Index: {metrics['instability_index']:.3f} | Adapt Latency: {metrics['adaptation_latency']} eps")
        print(f"   Avg Comm Cost: {metrics['avg_communication_cost']:.3f}")
        if output_dir:
            print(f"   Results saved to: {output_dir}")
        print("=" * 68)

    return metrics


def main():
    args = parse_args()
    cfg = load_config(args.config)

    env_name = args.env_name or cfg.get("env", {}).get("name", "consensus")
    topology = args.topology or cfg.get("env", {}).get("topology", "ring")
    num_agents = args.num_agents or cfg.get("env", {}).get("num_agents", 10)
    max_steps = args.max_steps or cfg.get("env", {}).get("max_steps", 35)

    algorithm = args.algorithm or cfg.get("algorithm", {}).get("name", "ippo")
    hidden_dim = cfg.get("algorithm", {}).get("hidden_dim", 64)
    k_hops = args.k_hops or cfg.get("algorithm", {}).get("k_hops", 1)
    bayesg_mode = args.bayesg_mode or cfg.get("algorithm", {}).get("bayesg_mode")

    total_episodes = args.total_episodes or cfg.get("train", {}).get("total_episodes", 120)
    lr = float(cfg.get("train", {}).get("lr", 1e-3))
    gamma = float(cfg.get("train", {}).get("gamma", 0.98))
    gae_lambda = float(cfg.get("train", {}).get("gae_lambda", 0.95))
    clip_ratio = float(cfg.get("train", {}).get("clip_ratio", 0.2))
    epochs = int(cfg.get("train", {}).get("epochs", 4))
    train_on_shocked = bool(args.train_on_shocked or cfg.get("train", {}).get("train_on_shocked", False))
    eval_interval = (
        args.eval_interval
        if args.eval_interval is not None
        else int(cfg.get("train", {}).get("eval_interval", 0))
    )
    eval_episodes = (
        args.eval_episodes
        if args.eval_episodes is not None
        else int(cfg.get("train", {}).get("eval_episodes", 5))
    )

    shock_step = args.shock_step if args.shock_step is not None else cfg.get("shock", {}).get("step", 60)
    shock_end_step = (
        args.shock_end_step
        if args.shock_end_step is not None
        else cfg.get("shock", {}).get("end_step")
    )
    shock_fraction = (
        args.shock_fraction
        if args.shock_fraction is not None
        else cfg.get("shock", {}).get("fraction", 0.3)
    )
    selection_mode = args.selection_mode or cfg.get("shock", {}).get("selection_mode", "random")
    shock_regime = args.shock_regime or cfg.get("shock", {}).get("regime", "sensor_spoofing")
    shock_behavior = args.shock_behavior or cfg.get("shock", {}).get("behavior", "adversarial")
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    device = args.device or cfg.get("device", "auto")

    run_single_experiment(
        topology=topology,
        num_agents=num_agents,
        algorithm=algorithm,
        k_hops=k_hops,
        hidden_dim=hidden_dim,
        max_steps=max_steps,
        total_episodes=total_episodes,
        lr=lr,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_ratio=clip_ratio,
        epochs=epochs,
        shock_step=shock_step,
        shock_fraction=shock_fraction,
        selection_mode=selection_mode,
        shock_behavior=shock_behavior,
        seed=seed,
        output_dir=args.output_dir,
        device=device,
        verbose=True,
        env_name=env_name,
        shock_regime=shock_regime,
        shock_end_step=shock_end_step,
        bayesg_mode=bayesg_mode,
        train_on_shocked=train_on_shocked,
        eval_interval=eval_interval,
        eval_episodes=eval_episodes,
        record_trajectory=args.record_trajectory,
        reward_strength=args.reward_strength if args.reward_strength is not None else cfg.get("shock",{}).get("strength",1.0),
        redistribute_rewards=args.redistribute_rewards or cfg.get("shock",{}).get("redistribute_rewards",False),
        env_options=cfg.get("env",{}).get("options",{}),
        adaptive_options=cfg.get("algorithm",{}).get("adaptive_options",{}),
    )


if __name__ == "__main__":
    main()
