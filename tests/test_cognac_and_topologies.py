"""
Unit Tests for Controlled Topologies, Quarantine Spectral Metrics, and Official COGNAC Envs (Track 4).
"""
import pytest
import numpy as np
import networkx as nx
from src.environments.graphs import (
    generate_topology,
    compute_graph_metrics,
    compute_quarantine_spectral_metrics,
)
from src.environments.cognac_wrapper import make_networked_env
from src.experiments.run_experiment import run_single_experiment


@pytest.mark.parametrize("topology", ["watts_strogatz", "sbm", "regular"])
@pytest.mark.parametrize("num_nodes", [6, 12])
def test_new_topologies_connected(topology, num_nodes):
    G = generate_topology(topology, num_nodes, seed=42)
    assert G.number_of_nodes() == num_nodes
    assert nx.is_connected(G)
    stats = compute_graph_metrics(G)
    assert stats["algebraic_connectivity"] > 0.0


def test_quarantine_spectral_fragmentation():
    # Two cliques joined via bridge node 0 and healthy bridge (2, 3)
    G = nx.Graph()
    G.add_edges_from([(0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (3, 4), (2, 3)])
    N = G.number_of_nodes()

    full_mask = np.ones((N, N))
    spec_full = compute_quarantine_spectral_metrics(G, full_mask, shocked_nodes=[0])
    assert spec_full["effective_algebraic_connectivity"] > 0.0
    assert spec_full["giant_healthy_component_ratio"] == 1.0

    # Quarantining node 0 plus bridge (2, 3) disconnects healthy subcomponents {1,2} and {3,4}
    pruned_mask = np.ones((N, N))
    pruned_mask[0, :] = 0.0
    pruned_mask[:, 0] = 0.0
    pruned_mask[2, 3] = 0.0
    pruned_mask[3, 2] = 0.0
    spec_pruned = compute_quarantine_spectral_metrics(G, pruned_mask, shocked_nodes=[0])
    assert spec_pruned["effective_algebraic_connectivity"] == 0.0
    assert spec_pruned["healthy_subgraph_lambda2"] == 0.0
    assert spec_pruned["giant_healthy_component_ratio"] == 0.5
    assert spec_pruned["shocked_edge_suppression_ratio"] == 1.0


@pytest.mark.parametrize(
    "env_name",
    [
        "cognac_sysadmin",
        "cognac_consensus",
        "cognac_firefighting",
        "cognac_firefighting_grid",
        "cognac_flow",
    ],
)
def test_official_cognac_envs_and_runner(env_name):
    env = make_networked_env(
        env_name=env_name,
        topology_type="ring",
        num_agents=6,
        max_steps=8,
        seed=42,
    )
    obs, info = env.reset(seed=42)
    assert len(obs) == env.num_agents
    for aid, vec in obs.items():
        assert vec.shape == (env.obs_dim,)

    actions = {aid: 0 for aid in env.agents}
    next_obs, rewards, terms, truncs, step_info = env.step(actions)
    assert len(next_obs) == env.num_agents
    assert len(rewards) == env.num_agents

    # Smoke test 3-episode training with temporal BayesG
    res = run_single_experiment(
        env_name=env_name,
        topology="ring",
        num_agents=6,
        algorithm="bayesg_temporal",
        k_hops=1,
        hidden_dim=16,
        max_steps=8,
        total_episodes=3,
        shock_step=2,
        shock_regime="stealthy_action",
        seed=42,
        device="cpu",
        verbose=False,
    )
    assert len(res["returns"]) == 3
