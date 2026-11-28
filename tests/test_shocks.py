"""
Unit Tests for 6 Non-Stationarity Shock Regimes (Track 2).
"""
import numpy as np
from src.environments.graphs import generate_topology, get_adjacency_matrix
from src.experiments.shock_protocol import NonStationarityShockController


def _sample_obs(num_agents=8):
    return {f"agent_{i}": np.array([1.0, 0.8, 0.25], dtype=np.float32) for i in range(num_agents)}


def test_stealthy_action_leaves_obs_untouched():
    ctrl = NonStationarityShockController(
        shock_step=5,
        fraction=0.25,
        selection_mode="random",
        behavior="adversarial",
        num_agents=8,
        seed=42,
        shock_regime="stealthy_action",
    )
    obs = _sample_obs(8)
    obs_after = ctrl.apply_shock_observations(6, obs)
    for k in obs:
        assert np.allclose(obs[k], obs_after[k])

    actions = {f"agent_{i}": 0 for i in range(8)}
    eff = ctrl.apply_shock_actions(6, actions)
    for s in ctrl.shocked_agents:
        assert eff[s] == 1


def test_sensor_spoofing_corrupts_both():
    ctrl = NonStationarityShockController(
        shock_step=5,
        fraction=0.25,
        behavior="adversarial",
        num_agents=8,
        seed=42,
        shock_regime="sensor_spoofing",
    )
    obs = _sample_obs(8)
    obs_after = ctrl.apply_shock_observations(6, obs)
    for s in ctrl.shocked_agents:
        assert not np.allclose(obs[s], obs_after[s])


def test_transient_shock_recovers():
    ctrl = NonStationarityShockController(
        shock_step=5,
        shock_end_step=10,
        fraction=0.25,
        num_agents=8,
        seed=42,
        shock_regime="transient",
    )
    assert not ctrl.check_and_update(4)
    assert ctrl.check_and_update(5)
    assert ctrl.check_and_update(9)
    assert not ctrl.check_and_update(10)


def test_migrating_and_contagious_and_churn():
    G = generate_topology("ring", 10, seed=42)
    base_adj = get_adjacency_matrix(G, normalized=False)

    mig = NonStationarityShockController(
        shock_step=5,
        fraction=0.2,
        num_agents=10,
        graph=G,
        seed=42,
        shock_regime="migrating",
        migrate_interval=5,
    )
    mig.on_episode_start(5)
    phase0 = set(mig.shocked_nodes)
    mig.on_episode_start(10)
    phase1 = set(mig.shocked_nodes)
    assert phase0 != phase1

    cont = NonStationarityShockController(
        shock_step=5,
        fraction=0.1,
        num_agents=10,
        graph=G,
        seed=42,
        shock_regime="contagious",
        contagion_prob=1.0,
        max_contagion_fraction=0.5,
    )
    cont.on_episode_start(5)
    n0 = len(cont.shocked_nodes)
    cont.on_episode_start(6)
    assert len(cont.shocked_nodes) > n0

    churn = NonStationarityShockController(
        shock_step=5,
        num_agents=10,
        graph=G,
        seed=42,
        shock_regime="topology_churn",
        edge_drop_prob=0.5,
    )
    churn.on_episode_start(6)
    base_with_self = base_adj + np.eye(10, dtype=np.float32)
    adj_churn = churn.get_effective_adjacency(6, base_with_self)
    assert adj_churn.shape == (10, 10)
    assert np.all(np.diag(adj_churn) == 1.0)
    assert np.sum(adj_churn - np.eye(10)) <= np.sum(base_adj)
