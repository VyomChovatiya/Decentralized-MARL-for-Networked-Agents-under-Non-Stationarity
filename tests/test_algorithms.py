"""
Unit Tests for All Trainers & Neural Communication Architectures (Track 3).
"""
import pytest
import numpy as np
import torch
from src.experiments.run_experiment import build_trainer


ALL_ALGOS = [
    "ippo",
    "networked_ppo",
    "bayesg",
    "bayesg_heuristic",
    "bayesg_pure_elbo",
    "bayesg_temporal",
    "gat_ppo",
    "median_gnn",
    "trimmed_mean_gnn",
    "gib_ppo",
    "independent_ppo",
    "gossip_ppo",
]


@pytest.mark.parametrize("algo", ALL_ALGOS)
def test_all_trainers_rollout_and_dynamic_adj_update(algo):
    num_agents = 6
    obs_dim = 4
    act_dim = 3
    trainer = build_trainer(
        algorithm=algo,
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=16,
        k_hops=2,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        epochs=2,
        device="cpu",
        num_agents=num_agents,
    )
    assert trainer.count_parameters() > 0

    trainer.set_progress(0.5)
    trainer.reset_episode(num_agents)

    base_adj = torch.eye(num_agents)
    for i in range(num_agents):
        base_adj[i, (i + 1) % num_agents] = 1.0
        base_adj[(i + 1) % num_agents, i] = 1.0

    prev_act = None
    for t in range(4):
        obs = torch.randn(num_agents, obs_dim)
        # Vary adjacency at t=2 to verify dynamic topology support
        adj_t = base_adj.clone()
        if t == 2:
            adj_t[0, 1] = 0.0
            adj_t[1, 0] = 0.0

        out = trainer.select_action(obs, adj_t, eval_mode=False, prev_action=prev_act)
        acts, logp, vals = out[0], out[1], out[2]
        assert acts.shape == (num_agents,)
        assert vals.shape == (num_agents,)

        rews = np.ones(num_agents, dtype=np.float32)
        next_val = trainer.compute_value(obs, adj_t) if t == 3 else None
        trainer.store_transition(
            obs,
            acts,
            logp,
            rews,
            t == 3,
            vals,
            adj=adj_t,
            terminated=False,
            truncated=(t == 3),
            next_val=next_val,
            agent_mask=torch.ones(num_agents),
            prev_action=prev_act,
        )
        prev_act = acts

    stats = trainer.update(base_adj)
    assert "actor_loss" in stats
    assert not np.isnan(stats["actor_loss"])


def test_heuristic_only_freezes_edge_mlp():
    trainer = build_trainer(
        algorithm="bayesg_heuristic",
        obs_dim=3,
        act_dim=2,
        hidden_dim=16,
        k_hops=1,
        lr=1e-3,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        epochs=2,
        device="cpu",
    )
    w_before = trainer.bayes_ego.edge_mlp[0].weight.detach().clone()
    adj = torch.ones(4, 4)
    for t in range(3):
        obs = torch.randn(4, 3)
        out = trainer.select_action(obs, adj)
        trainer.store_transition(
            obs, out[0], out[1], np.ones(4), t == 2, out[2], adj=adj
        )
    trainer.update(adj)
    w_after = trainer.bayes_ego.edge_mlp[0].weight.detach().clone()
    assert torch.allclose(w_before, w_after)


def test_temporal_bayesg_observe_executed_actions_suppresses_adversarial_1step():
    trainer = build_trainer(
        algorithm="bayesg_temporal",
        obs_dim=3,
        act_dim=2,
        hidden_dim=16,
        k_hops=1,
        lr=1e-3,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        epochs=2,
        device="cpu",
    )
    N = 6
    adj = torch.ones(N, N)
    obs = torch.randn(N, 3)

    # Bias actor cleanly toward action 0 across all nodes
    with torch.no_grad():
        for p in trainer.actor.parameters():
            p.zero_()
        trainer.actor.net[-1].bias.copy_(torch.tensor([3.0, -3.0]))

    # Simulate 3 1-step episodes where agent 0 executes adversarial action 1
    for _ in range(3):
        trainer.reset_episode(N)
        trainer.select_action(obs, adj, eval_mode=True)
        executed = torch.tensor([1, 0, 0, 0, 0, 0], dtype=torch.int64)
        trainer.observe_executed_actions(executed)

    trainer.reset_episode(N)
    trainer.select_action(obs, adj, eval_mode=True)
    mask = trainer.last_edge_mask
    shocked_edge_mean = float(np.mean([mask[i, 0] for i in range(1, N)]))
    healthy_edge_mean = float(np.mean([mask[i, j] for i in range(1, N) for j in range(1, N) if i != j]))
    assert trainer.bayes_ego._surprise_state[0].item() > trainer.bayes_ego._surprise_state[1].item()
    assert shocked_edge_mean < healthy_edge_mean - 0.30
