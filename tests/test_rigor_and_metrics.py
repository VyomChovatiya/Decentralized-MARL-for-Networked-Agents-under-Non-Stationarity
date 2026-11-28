"""
Unit Tests for Scientific Rigor, Metrics Alignment, GAE Truncation, and Statistics (Track 1).
"""
import numpy as np
import torch
from src.algorithms.base import compute_gae
from src.algorithms.ippo import IPPOTrainer
from src.evaluation.metrics import (
    compute_experiment_metrics,
    interquartile_mean,
    bootstrap_ci,
    statistical_comparison,
    aggregate_multi_seed_metrics,
)


def test_shock_step_1based_alignment():
    # Episodes 1..4 are pre-shock (index 0..3 -> 10.0)
    # Episode 5 (index 4 -> 0.0) is the first shocked episode!
    returns = [10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 10.0, 10.0, 10.0, 10.0]
    metrics = compute_experiment_metrics(returns, shock_step=5)
    assert np.isclose(metrics["pre_shock_mean"], 10.0)
    assert np.isclose(metrics["shock_drop"], 10.0)
    assert metrics["adaptation_latency"] >= 1


def test_sustained_adaptation_latency():
    # Pre-shock=10.0 -> recovery target = 8.5
    # Immediate no-drop recovery gives latency 0
    no_drop = [10.0] * 10
    m0 = compute_experiment_metrics(no_drop, shock_step=6)
    assert m0["adaptation_latency"] == 0

    # Brief single-window bump should NOT falsely trigger recovery before dropping again
    # Post-shock starts at idx 5 (ep 6): [10, 10, 10, 10, 0, 0, 0, 10, 10, 10, 10, 10]
    false_bump = [10.0] * 5 + [10.0, 10.0, 10.0, 6.0, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    m1 = compute_experiment_metrics(false_bump, shock_step=6, sustained_k=2)
    assert m1["adaptation_latency"] > 0


def test_gae_truncation_vs_termination():
    rewards = np.array([[1.0, 1.0]], dtype=np.float32)
    values = np.array([[0.5, 0.5]], dtype=np.float32)
    next_vals = np.array([[2.0, 2.0]], dtype=np.float32)

    adv_term, _ = compute_gae(
        rewards, values, next_vals, terminateds=[True], truncateds=[False], gamma=0.9, gae_lambda=0.95
    )
    adv_trunc, _ = compute_gae(
        rewards, values, next_vals, terminateds=[False], truncateds=[True], gamma=0.9, gae_lambda=0.95
    )
    assert np.allclose(adv_term, 0.5)
    assert np.allclose(adv_trunc, 2.3)


def test_ippo_agent_masking_and_greedy_eval():
    trainer = IPPOTrainer(obs_dim=3, act_dim=2, hidden_dim=16, epochs=2)
    obs = torch.randn(4, 3)
    acts_det1, _, _ = trainer.select_action(obs, eval_mode=True)
    acts_det2, _, _ = trainer.select_action(obs, eval_mode=True)
    assert torch.equal(acts_det1, acts_det2)

    for t in range(3):
        a, lp, v = trainer.select_action(obs)
        trainer.store_transition(
            obs,
            a,
            lp,
            np.ones(4, dtype=np.float32),
            t == 2,
            v,
            terminated=False,
            truncated=(t == 2),
            next_val=torch.ones(4) if t == 2 else None,
            agent_mask=torch.tensor([0.0, 1.0, 1.0, 1.0]),
        )
    stats = trainer.update()
    assert "actor_loss" in stats and not np.isnan(stats["actor_loss"])


def test_multi_seed_statistics():
    assert np.isclose(interquartile_mean([1.0, 2.0, 3.0, 100.0]), 2.5)
    ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]

    comp = statistical_comparison([10.0, 11.0, 12.0, 10.5, 11.5], [1.0, 2.0, 1.5, 0.5, 1.2])
    assert comp["welch_p"] < 0.01
    assert comp["cohens_d"] > 2.0

    fake_runs = [
        {
            "algorithm": "bayesg",
            "topology": "ring",
            "num_agents": 10,
            "seed": 42 + i,
            "mean_return": 5.0 + 0.2 * i,
            "instability_index": 2.0,
            "adaptation_latency": 3,
            "returns": [float(ep + i) for ep in range(20)],
        }
        for i in range(5)
    ]
    agg = aggregate_multi_seed_metrics(fake_runs)
    assert agg["n_seeds"] == 5
    assert "mean_return" in agg["scalars"]
    assert len(agg["curves"]["ci_low"]) == 20
