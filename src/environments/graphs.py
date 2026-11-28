"""
Graph Topology Generators and Spectral Analysis (Track 1 / Track 4)
Supports Ring, 2D Grid, Erdős-Rényi, Barabási-Albert, Watts-Strogatz, SBM, and d-Regular.
Includes post-quarantine spectral connectivity diagnostics.
"""
from typing import Dict, Any, List, Optional
import math
import networkx as nx
import numpy as np


def _bridge_disconnected_components(G: nx.Graph, rng: np.random.Generator) -> nx.Graph:
    """Connect any disconnected components with minimal bridging edges."""
    if nx.is_connected(G):
        return G
    components = [list(c) for c in nx.connected_components(G)]
    for i in range(len(components) - 1):
        u = int(rng.choice(components[i]))
        v = int(rng.choice(components[i + 1]))
        G.add_edge(u, v)
    return G


def generate_topology(topology_type: str, num_nodes: int, seed: int = 42, **kwargs) -> nx.Graph:
    """
    Generate a connected network topology.

    Args:
        topology_type: One of 'ring', 'grid', 'erdos_renyi', 'scale_free',
                       'watts_strogatz', 'sbm', 'regular'
        num_nodes: Total number of agents/nodes
        seed: Random seed for stochastic graphs
        **kwargs: Additional graph-specific parameters (e.g. p for ER/WS, m for BA, d for regular)

    Returns:
        nx.Graph: Connected undirected networkx Graph with integer labels 0..num_nodes-1
    """
    top = topology_type.lower()
    rng = np.random.default_rng(seed)

    if top == "ring":
        G = nx.cycle_graph(num_nodes)

    elif top == "grid":
        side_a = int(math.isqrt(num_nodes))
        while num_nodes % side_a != 0 and side_a > 1:
            side_a -= 1
        side_b = num_nodes // side_a
        G_grid = nx.grid_2d_graph(side_a, side_b)
        G = nx.convert_node_labels_to_integers(G_grid)

    elif top in ["erdos_renyi", "er", "random"]:
        p = kwargs.get("p", max(0.15, 2.0 * math.log(max(2, num_nodes)) / max(2, num_nodes)))
        G = nx.erdos_renyi_graph(num_nodes, p, seed=seed)
        for attempt in range(100):
            G = nx.erdos_renyi_graph(num_nodes, p, seed=seed + attempt)
            if nx.is_connected(G):
                break
        G = _bridge_disconnected_components(G, rng)

    elif top in ["scale_free", "barabasi_albert", "ba"]:
        m = kwargs.get("m", max(1, min(2, num_nodes - 1)))
        G = nx.barabasi_albert_graph(num_nodes, m, seed=seed)

    elif top in ["watts_strogatz", "ws", "small_world"]:
        if num_nodes <= 3:
            G = nx.complete_graph(num_nodes)
        else:
            k_ws = int(kwargs.get("k", min(4, num_nodes - 1)))
            if k_ws % 2 == 1:
                k_ws = max(2, k_ws - 1)
            if k_ws >= num_nodes:
                k_ws = max(2, (num_nodes - 1) - ((num_nodes - 1) % 2))
            p_ws = float(kwargs.get("p", 0.25))
            G = nx.connected_watts_strogatz_graph(num_nodes, k_ws, p_ws, tries=100, seed=seed)

    elif top in ["sbm", "modular", "stochastic_block_model"]:
        if num_nodes <= 3:
            G = nx.complete_graph(num_nodes)
        else:
            num_blocks = int(kwargs.get("num_blocks", 2 if num_nodes < 20 else 3))
            num_blocks = max(2, min(num_blocks, num_nodes // 2))
            base, rem = divmod(num_nodes, num_blocks)
            sizes = [base + (1 if i < rem else 0) for i in range(num_blocks)]
            p_in = float(kwargs.get("p_in", 0.70))
            p_out = float(kwargs.get("p_out", 0.06))
            probs = np.full((num_blocks, num_blocks), p_out, dtype=float)
            np.fill_diagonal(probs, p_in)
            G = nx.stochastic_block_model(sizes, probs.tolist(), seed=seed)
            for attempt in range(50):
                G = nx.stochastic_block_model(sizes, probs.tolist(), seed=seed + attempt)
                if nx.is_connected(G):
                    break
            G = _bridge_disconnected_components(G, rng)

    elif top in ["regular", "d_regular"]:
        if num_nodes <= 2:
            G = nx.complete_graph(num_nodes)
        else:
            d_reg = int(kwargs.get("d", min(4, num_nodes - 1)))
            if d_reg >= num_nodes:
                d_reg = num_nodes - 1
            if (d_reg * num_nodes) % 2 != 0:
                d_reg = max(2, d_reg - 1)
            if d_reg <= 0:
                d_reg = 2 if num_nodes > 2 else 1
            G = nx.random_regular_graph(d_reg, num_nodes, seed=seed)
            for attempt in range(50):
                G = nx.random_regular_graph(d_reg, num_nodes, seed=seed + attempt)
                if nx.is_connected(G):
                    break
            G = _bridge_disconnected_components(G, rng)

    else:
        raise ValueError(
            f"Unknown topology type: {topology_type}. "
            "Choose from 'ring', 'grid', 'erdos_renyi', 'scale_free', "
            "'watts_strogatz', 'sbm', 'regular'."
        )

    G = nx.convert_node_labels_to_integers(G)
    return G


def get_adjacency_matrix(graph: nx.Graph, normalized: bool = True) -> np.ndarray:
    """
    Compute dense adjacency matrix, optionally symmetric normalized A_hat = D^{-1/2} (A + I) D^{-1/2}.
    """
    A = nx.to_numpy_array(graph, dtype=np.float32)
    if not normalized:
        return A

    A_tilde = A + np.eye(graph.number_of_nodes(), dtype=np.float32)
    degrees = np.sum(A_tilde, axis=1)
    deg_inv_sqrt = np.zeros_like(degrees, dtype=np.float32)
    positive_mask = degrees > 0
    deg_inv_sqrt[positive_mask] = np.power(degrees[positive_mask], -0.5)
    D_inv_sqrt = np.diag(deg_inv_sqrt)
    return D_inv_sqrt @ A_tilde @ D_inv_sqrt


def get_ego_graph(graph: nx.Graph, node: int, radius: int = 1) -> nx.Graph:
    """Extract the k-hop ego-graph around a specific node."""
    return nx.ego_graph(graph, node, radius=radius)


def _laplacian_fiedler(graph: nx.Graph) -> float:
    N = graph.number_of_nodes()
    if N <= 1:
        return 0.0
    L = nx.laplacian_matrix(graph).toarray().astype(float)
    eigenvalues = np.sort(np.real(np.linalg.eigvals(L)))
    return float(max(0.0, eigenvalues[1]))


def compute_graph_metrics(graph: nx.Graph) -> Dict[str, Any]:
    """Compute graph-theoretic properties useful for analyzing MARL convergence."""
    N = graph.number_of_nodes()
    E = graph.number_of_edges()
    is_connected = nx.is_connected(graph) if N > 0 else False

    algebraic_connectivity = _laplacian_fiedler(graph)

    if is_connected:
        diameter = nx.diameter(graph)
        avg_path_length = nx.average_shortest_path_length(graph)
    else:
        diameter = float("inf")
        avg_path_length = float("inf")

    avg_clustering = nx.average_clustering(graph) if N > 0 else 0.0
    degrees = [d for _, d in graph.degree()] if N > 0 else [0]

    return {
        "num_nodes": N,
        "num_edges": E,
        "is_connected": is_connected,
        "diameter": diameter,
        "avg_path_length": avg_path_length,
        "algebraic_connectivity": algebraic_connectivity,
        "avg_clustering": avg_clustering,
        "degree_mean": float(np.mean(degrees)),
        "degree_std": float(np.std(degrees)),
        "degree_max": int(np.max(degrees)),
    }


def compute_quarantine_spectral_metrics(
    graph: nx.Graph,
    edge_mask: np.ndarray,
    shocked_nodes: Optional[List[int]] = None,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute spectral connectivity and component fragmentation of the post-quarantine
    communication subgraph G_eff = {(u, v) in E : 0.5*(Z_uv + Z_vu) >= threshold}.
    """
    N = graph.number_of_nodes()
    shocked_set = set(shocked_nodes or [])
    mask_arr = np.asarray(edge_mask, dtype=np.float64)
    if mask_arr.ndim == 3 and mask_arr.shape[0] == 1:
        mask_arr = mask_arr.squeeze(0)
    mask_sym = 0.5 * (mask_arr + mask_arr.T)

    G_eff = nx.Graph()
    G_eff.add_nodes_from(range(N))
    shocked_weights = []
    incoming_shocked_weights = []
    healthy_weights = []

    for u, v in graph.edges():
        w = float(mask_sym[u, v])
        if (u in shocked_set) or (v in shocked_set):
            shocked_weights.append(w)
            if u not in shocked_set and v in shocked_set:
                incoming_shocked_weights.append(float(mask_arr[u, v]))
            elif v not in shocked_set and u in shocked_set:
                incoming_shocked_weights.append(float(mask_arr[v, u]))
        else:
            healthy_weights.append(w)
        if w >= threshold:
            G_eff.add_edge(u, v)

    healthy_nodes = [i for i in range(N) if i not in shocked_set]
    G_healthy = G_eff.subgraph(healthy_nodes)

    if len(healthy_nodes) > 0:
        largest_cc = max(len(c) for c in nx.connected_components(G_healthy))
        giant_ratio = float(largest_cc / len(healthy_nodes))
    else:
        giant_ratio = 0.0

    return {
        "effective_algebraic_connectivity": _laplacian_fiedler(G_eff),
        "healthy_subgraph_lambda2": _laplacian_fiedler(G_healthy),
        "giant_healthy_component_ratio": giant_ratio,
        "shocked_edge_suppression_ratio": (
            float(1.0 - np.mean(shocked_weights)) if shocked_weights else 0.0
        ),
        "incoming_shocked_suppression_ratio": (
            float(1.0 - np.mean(incoming_shocked_weights))
            if incoming_shocked_weights
            else 0.0
        ),
        "healthy_edge_retention_ratio": (
            float(np.mean(healthy_weights)) if healthy_weights else 1.0
        ),
    }
