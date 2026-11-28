"""
Automated Plotting and Visualization Pipeline (Track 1 / Track 3 / Track 4)
Generates single-run curves, multi-seed IQM + 95% CI comparisons, grouped ablation bars,
algorithm x regime resilience heatmaps, spectral connectivity scatter panels, and edge pruning plots.
"""
from typing import List, Dict, Optional, Any, Sequence
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx


ALGO_COLORS = {
    "ippo": "#7f7f7f",
    "networked_ppo": "#1f77b4",
    "bayesg": "#2ca02c",
    "bayesg_legacy": "#2ca02c",
    "bayesg_heuristic": "#ff7f0e",
    "bayesg_pure_elbo": "#9467bd",
    "bayesg_temporal": "#1b9e77",
    "gat_ppo": "#e7298a",
    "median_gnn": "#7570b3",
    "trimmed_mean_gnn": "#d95f02",
    "gib_ppo": "#66a61e",
    "independent_ppo": "#a6761d",
    "gossip_ppo": "#17becf",
}

ALGO_LABELS = {
    "ippo": "IPPO (0-Hop Shared)",
    "networked_ppo": "Networked-PPO (Static GNN)",
    "bayesg": "BayesG (Legacy)",
    "bayesg_legacy": "BayesG (Legacy)",
    "bayesg_heuristic": "BayesG (Heuristic-Only)",
    "bayesg_pure_elbo": "BayesG (Pure ELBO)",
    "bayesg_temporal": "BayesG-Temporal",
    "bayesg_adaptive": "BayesG-Adaptive (experimental)",
    "gat_ppo": "GAT-PPO (Attention)",
    "median_gnn": "Median-GNN (Byzantine)",
    "trimmed_mean_gnn": "Trimmed-Mean GNN",
    "gib_ppo": "GIB-PPO (Bottleneck)",
    "independent_ppo": "Independent PPO (Non-Shared)",
    "gossip_ppo": "Gossip-PPO (DER-AC Style)",
}


def _smooth(arr: np.ndarray, window: int = 8) -> np.ndarray:
    if len(arr) < window or window <= 1:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def plot_learning_curve(
    returns: List[float],
    title: str = "Decentralized MARL Training Curve",
    shock_step: Optional[int] = None,
    save_path: Optional[str] = None,
    window: int = 10,
):
    """Plot episodic returns with moving average and optional shock vertical line."""
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)

    episodes = np.arange(1, len(returns) + 1)
    ax.plot(episodes, returns, color="royalblue", alpha=0.25, label="Raw Return")

    if len(returns) >= window:
        smoothed = _smooth(np.array(returns, dtype=np.float64), window)
        smooth_episodes = np.arange(window, len(returns) + 1)
        ax.plot(
            smooth_episodes,
            smoothed,
            color="royalblue",
            linewidth=2.2,
            label=f"Moving Avg ({window} eps)",
        )

    if shock_step is not None and shock_step > 0:
        ax.axvline(
            x=shock_step,
            color="crimson",
            linestyle="--",
            linewidth=2,
            label=f"Non-Stationarity Shock (t_c = {shock_step})",
        )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Training Episode", fontsize=11)
    ax.set_ylabel("Mean Episode Return", fontsize=11)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_multi_algorithm_curves(
    results_by_algo: Dict[str, Dict[str, Any]],
    title: str = "Algorithm Comparison",
    shock_step: Optional[int] = None,
    save_path: Optional[str] = None,
    window: int = 8,
):
    """Plot comparative single-run learning curves for multiple algorithms."""
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=180)

    for algo, data in results_by_algo.items():
        returns = np.array(data["returns"], dtype=np.float64)
        color = ALGO_COLORS.get(algo.lower(), None)
        label = ALGO_LABELS.get(algo.lower(), algo.upper())

        episodes = np.arange(1, len(returns) + 1)
        ax.plot(episodes, returns, color=color, alpha=0.18, linewidth=1.0)

        if len(returns) >= window:
            smoothed = _smooth(returns, window)
            smooth_ep = np.arange(window, len(returns) + 1)
            ax.plot(smooth_ep, smoothed, color=color, linewidth=2.6, label=label)
        else:
            ax.plot(episodes, returns, color=color, linewidth=2.6, label=label)

    if shock_step is not None and shock_step > 0:
        ax.axvline(
            x=shock_step,
            color="crimson",
            linestyle="--",
            linewidth=2.2,
            label=f"Non-Stationarity Shock (t_c = {shock_step})",
        )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Training Episode", fontsize=11)
    ax.set_ylabel("Cooperative Episode Return", fontsize=11)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_multi_seed_comparison(
    agg_results_by_algo: Dict[str, Dict[str, Any]],
    title: str = "Multi-Seed Comparison (Mean ± 95% Bootstrap CI)",
    shock_step: Optional[int] = None,
    shock_end_step: Optional[int] = None,
    save_path: Optional[str] = None,
    window: int = 6,
    use_iqm: bool = False,
):
    """Plot multi-seed learning curves with shaded 95% bootstrapped confidence bands."""
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=180)

    for algo, agg in agg_results_by_algo.items():
        curves = agg.get("curves", {})
        if not curves or "mean" not in curves:
            continue
        center = np.array(curves["iqm" if use_iqm else "mean"], dtype=np.float64)
        lo = np.array(curves["ci_low"], dtype=np.float64)
        hi = np.array(curves["ci_high"], dtype=np.float64)
        color = ALGO_COLORS.get(algo.lower(), None)
        label = ALGO_LABELS.get(algo.lower(), algo.upper())

        if len(center) >= window and window > 1:
            center_s = _smooth(center, window)
            lo_s = _smooth(lo, window)
            hi_s = _smooth(hi, window)
            ep_x = np.arange(window, len(center) + 1)
        else:
            center_s, lo_s, hi_s = center, lo, hi
            ep_x = np.arange(1, len(center) + 1)

        line = ax.plot(ep_x, center_s, color=color, linewidth=2.4, label=label)[0]
        ax.fill_between(ep_x, lo_s, hi_s, color=line.get_color(), alpha=0.16)

    if shock_step is not None and shock_step > 0:
        if shock_end_step is not None and shock_end_step > shock_step:
            ax.axvspan(
                shock_step,
                shock_end_step,
                color="crimson",
                alpha=0.10,
                label=f"Transient Shock Window ({shock_step}–{shock_end_step})",
            )
            ax.axvline(x=shock_step, color="crimson", linestyle="--", linewidth=1.8)
            ax.axvline(x=shock_end_step, color="seagreen", linestyle=":", linewidth=1.8, label=f"Shock Cleared (t={shock_end_step})")
        else:
            ax.axvline(
                x=shock_step,
                color="crimson",
                linestyle="--",
                linewidth=2.0,
                label=f"Shock Onset (t_c = {shock_step})",
            )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Training Episode", fontsize=11)
    ax.set_ylabel("Cooperative Return (95% CI)", fontsize=11)
    ax.legend(loc="lower left", frameon=True, fontsize=8.5, ncol=2)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_grouped_bars(
    agg_by_regime: Dict[str, Dict[str, Dict[str, Any]]],
    metric_key: str = "post_shock_mean",
    title: str = "BayesG Ablation: Sensor Spoofing vs. Stealthy Action Shock",
    ylabel: str = "Post-Shock Return (Mean ± 95% CI)",
    save_path: Optional[str] = None,
):
    """Plot grouped bars with 95% CI error bars across shock regimes and algorithms."""
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    regimes = list(agg_by_regime.keys())
    algos = list(next(iter(agg_by_regime.values())).keys())

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=180)
    x = np.arange(len(algos))
    width = 0.72 / max(1, len(regimes))
    regime_colors = ["#2b5c8f", "#d62728", "#2ca02c", "#ff7f0e"]

    for r_idx, reg in enumerate(regimes):
        means = []
        yerr_lo = []
        yerr_hi = []
        for algo in algos:
            sc = agg_by_regime[reg].get(algo, {}).get("scalars", {}).get(metric_key, {})
            m = float(sc.get("mean", 0.0))
            lo = max(0.0, m - float(sc.get("ci_low", m)))
            hi = max(0.0, float(sc.get("ci_high", m)) - m)
            means.append(m)
            yerr_lo.append(lo)
            yerr_hi.append(hi)

        offset = (r_idx - (len(regimes) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=[yerr_lo, yerr_hi],
            capsize=4,
            color=regime_colors[r_idx % len(regime_colors)],
            edgecolor="black",
            alpha=0.88,
            label=reg.replace("_", " ").title(),
        )

    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [ALGO_LABELS.get(a, a).replace(" (", "\n(") for a in algos],
        fontsize=9,
        fontweight="bold",
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.legend(frameon=True, fontsize=9.5)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_regime_heatmap(
    agg_matrix: Dict[str, Dict[str, Dict[str, Any]]],
    metric_key: str = "post_shock_mean",
    title: str = "Algorithm Resilience Across Non-Stationarity Regimes",
    save_path: Optional[str] = None,
):
    """Plot Algorithm x Shock Regime heatmap using multi-seed IQM values."""
    plt.style.use("default")
    regimes = list(agg_matrix.keys())
    algos = list(next(iter(agg_matrix.values())).keys())

    mat = np.zeros((len(algos), len(regimes)), dtype=np.float64)
    for c, reg in enumerate(regimes):
        for r, algo in enumerate(algos):
            sc = agg_matrix[reg].get(algo, {}).get("scalars", {}).get(metric_key, {})
            mat[r, c] = float(sc.get("iqm", sc.get("mean", 0.0)))

    fig, ax = plt.subplots(figsize=(max(7.5, 2.0 * len(regimes) + 2.5), max(5.0, 0.55 * len(algos) + 2.0)), dpi=180)
    im = ax.imshow(mat, cmap="RdYlGn", aspect="auto")

    ax.set_xticks(np.arange(len(regimes)))
    ax.set_xticklabels([r.replace("_", "\n").title() for r in regimes], fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(algos)))
    ax.set_yticklabels([ALGO_LABELS.get(a, a) for a in algos], fontsize=9.5, fontweight="bold")

    vmin, vmax = float(np.min(mat)), float(np.max(mat))
    mid = 0.5 * (vmin + vmax)
    for r in range(len(algos)):
        for c in range(len(regimes)):
            val = mat[r, c]
            txt_color = "white" if abs(val - mid) > 0.35 * max(1e-6, vmax - vmin) else "black"
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_color, fontweight="bold", fontsize=9.5)

    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label=metric_key.replace("_", " ").title())
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_topology_spectral_panel(
    topo_agg_results: Dict[str, Dict[str, Dict[str, Any]]],
    save_path: Optional[str] = None,
):
    """
    Plot Controlled Topology comparison:
      Left: Post-shock return by topology & algorithm (95% CI)
      Right: Post-shock return vs. Post-Quarantine Effective Algebraic Connectivity lambda2(G_eff)
    """
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    topologies = list(topo_agg_results.keys())
    algos = list(next(iter(topo_agg_results.values())).keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), dpi=180)
    x = np.arange(len(topologies))
    width = 0.78 / max(1, len(algos))

    for a_idx, algo in enumerate(algos):
        means, err_lo, err_hi = [], [], []
        for topo in topologies:
            sc = topo_agg_results[topo].get(algo, {}).get("scalars", {}).get("post_shock_mean", {})
            m = float(sc.get("mean", 0.0))
            means.append(m)
            err_lo.append(max(0.0, m - float(sc.get("ci_low", m))))
            err_hi.append(max(0.0, float(sc.get("ci_high", m)) - m))
        offset = (a_idx - (len(algos) - 1) / 2.0) * width
        ax1.bar(
            x + offset,
            means,
            width=width * 0.9,
            yerr=[err_lo, err_hi],
            capsize=3,
            color=ALGO_COLORS.get(algo, None),
            edgecolor="black",
            alpha=0.88,
            label=ALGO_LABELS.get(algo, algo),
        )

    ax1.axhline(0.0, color="#444444", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([t.replace("_", "\n").title() for t in topologies], fontsize=9, fontweight="bold")
    ax1.set_title("Post-Shock Return Across 7 Graph Topologies", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Post-Shock Return (Mean ± 95% CI)")
    ax1.legend(frameon=True, fontsize=8.5)

    # Panel 2: Spectral connectivity vs post-shock return for mask/attention algorithms
    for algo in algos:
        xs, ys, labels_pt = [], [], []
        for topo in topologies:
            agg = topo_agg_results[topo].get(algo, {})
            spec = agg.get("spectral_summary", {})
            sc = agg.get("scalars", {}).get("post_shock_mean", {})
            if "healthy_subgraph_lambda2" in spec and sc:
                xs.append(float(spec["healthy_subgraph_lambda2"]["mean"]))
                ys.append(float(sc["mean"]))
                labels_pt.append(topo)
        if xs:
            ax2.scatter(
                xs,
                ys,
                s=95,
                color=ALGO_COLORS.get(algo, "#2b5c8f"),
                edgecolors="black",
                label=ALGO_LABELS.get(algo, algo),
                zorder=3,
            )
            for xv, yv, lbl in zip(xs, ys, labels_pt):
                ax2.annotate(lbl.replace("_", " "), (xv, yv), xytext=(5, 4), textcoords="offset points", fontsize=8)

    ax2.set_title("Post-Quarantine Connectivity λ₂ vs. Post-Shock Return", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Healthy Subgraph Algebraic Connectivity λ₂(G_eff[V\\S])")
    ax2.set_ylabel("Post-Shock Mean Return")
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_hub_vs_periphery_comparison(
    comparison_data: Dict[str, Dict[str, Any]],
    shock_step: int,
    save_path: Optional[str] = None,
    window: int = 8,
):
    """Plot Scale-Free Hub vs. Periphery shock curves and adaptation metrics side-by-side."""
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=180)

    style_map = {
        "NetPPO (Hub Shock)": ("#d62728", "-", "Networked-PPO (Hub Shock)"),
        "NetPPO (Boundary Shock)": ("#1f77b4", "--", "Networked-PPO (Periphery Shock)"),
        "BayesG (Hub Shock)": ("#2ca02c", "-", "BayesG (Hub Shock - Quarantined)"),
        "BayesG (Boundary Shock)": ("#98df8a", "--", "BayesG (Periphery Shock)"),
    }

    labels, instabilities, drops = [], [], []

    for key, data in comparison_data.items():
        returns = np.array(data["returns"], dtype=np.float64)
        color, ls, label = style_map.get(key, (None, "-", key))
        if len(returns) >= window:
            smoothed = _smooth(returns, window)
            smooth_ep = np.arange(window, len(returns) + 1)
            ax1.plot(smooth_ep, smoothed, color=color, linestyle=ls, linewidth=2.5, label=label)
        else:
            ax1.plot(np.arange(1, len(returns) + 1), returns, color=color, linestyle=ls, linewidth=2.5, label=label)

        labels.append(key.replace(" ", "\n"))
        instabilities.append(data.get("instability_index", 0.0))
        drops.append(max(0.0, data.get("shock_drop", 0.0)))

    ax1.axvline(x=shock_step, color="crimson", linestyle=":", linewidth=2.0, label=f"Shock (t_c={shock_step})")
    ax1.set_title("Scale-Free Graph: Hub vs. Periphery Shock", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Training Episode")
    ax1.set_ylabel("Cooperative Episode Return")
    ax1.legend(loc="lower right", frameon=True, fontsize=9)

    x = np.arange(len(labels))
    width = 0.36
    ax2.bar(x - width / 2, instabilities, width=width, color="#C44E52", alpha=0.85, edgecolor="black", label="Instability Index (Std)")
    ax2.bar(x + width / 2, drops, width=width, color="#4C72B0", alpha=0.85, edgecolor="black", label="Immediate Shock Drop")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9, fontweight="bold")
    ax2.set_title("Vulnerability by Node Role & Algorithm", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Magnitude (Lower = More Resilient)")
    ax2.legend(loc="upper right", frameon=True, fontsize=9)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_bayesg_edge_pruning(
    adj_matrix: np.ndarray,
    pre_mask: np.ndarray,
    post_mask: np.ndarray,
    shocked_nodes: List[int],
    save_path: Optional[str] = None,
):
    """Visualize BayesG latent ego-graph edge weights Z_ij before and after shock t_c."""
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    N = adj_matrix.shape[0]
    eye = np.eye(N)
    phys_off_diag = (adj_matrix > 0).astype(float) * (1.0 - eye)

    pre_clean = pre_mask * phys_off_diag
    post_clean = post_mask * phys_off_diag

    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), dpi=180)

    im1 = axes[0, 0].imshow(pre_clean, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    axes[0, 0].set_title("Pre-Shock Inferred Edge Mask Z_ij (t < t_c)", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Sender Node j")
    axes[0, 0].set_ylabel("Receiver Node i")
    plt.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im2 = axes[0, 1].imshow(post_clean, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    axes[0, 1].set_title(
        f"Post-Shock Inferred Edge Mask Z_ij (t >= t_c)\nShocked Nodes: {shocked_nodes} (Quarantined)",
        fontsize=12,
        fontweight="bold",
    )
    axes[0, 1].set_xlabel("Sender Node j")
    axes[0, 1].set_ylabel("Receiver Node i")
    for s_node in shocked_nodes:
        axes[0, 1].axvline(x=s_node, color="crimson", linestyle="--", alpha=0.7, linewidth=1.5)
        axes[0, 1].axhline(y=s_node, color="crimson", linestyle="--", alpha=0.7, linewidth=1.5)
    plt.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)

    G = nx.from_numpy_array(phys_off_diag)
    pos = nx.spring_layout(G, seed=42)
    node_colors = ["#d62728" if i in shocked_nodes else "#2b5c8f" for i in range(N)]

    for ax_idx, (mat, subtitle) in enumerate([
        (pre_clean, "Pre-Shock Active Communication Graph (All Links Healthy)"),
        (post_clean, "Post-Shock Quarantined Graph (Links to Red Shocked Nodes Pruned)"),
    ]):
        ax = axes[1, ax_idx]
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=420, edgecolors="black")
        nx.draw_networkx_labels(G, pos, ax=ax, font_color="white", font_size=9, font_weight="bold")

        edges = list(G.edges())
        weights = [0.5 * (mat[u, v] + mat[v, u]) for u, v in edges]
        for (u, v), w in zip(edges, weights):
            is_shock_edge = (u in shocked_nodes) or (v in shocked_nodes)
            color = "#d62728" if (is_shock_edge and ax_idx == 1) else "#2ca02c"
            style = "dotted" if w < 0.35 else "solid"
            nx.draw_networkx_edges(
                G,
                pos,
                edgelist=[(u, v)],
                ax=ax,
                width=max(0.4, w * 4.0),
                alpha=max(0.18, float(w)),
                edge_color=color,
                style=style,
            )
        ax.set_title(subtitle, fontsize=11, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_topology_comparison(
    topo_metrics: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
):
    """Generate grouped bar charts comparing topologies."""
    topologies = list(topo_metrics.keys())
    returns = [topo_metrics[t].get("mean_return", 0.0) for t in topologies]
    latencies = [topo_metrics[t].get("adaptation_latency", 0.0) for t in topologies]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    x = np.arange(len(topologies))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974", "#64B5CD", "#8C564B"]

    ax1.bar(x, returns, color=colors[: len(x)], width=0.5, edgecolor="black", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(topologies, fontweight="bold")
    ax1.set_title("Mean Episodic Return by Topology", fontsize=12)
    ax1.set_ylabel("Return")

    ax2.bar(x, latencies, color=colors[: len(x)], width=0.5, edgecolor="black", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(topologies, fontweight="bold")
    ax2.set_title("Adaptation Latency (Episodes Post-Shock)", fontsize=12)
    ax2.set_ylabel("Episodes Post-Shock")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_file", type=str, default="results/metrics.json")
    parser.add_argument("--output_dir", type=str, default="results/plots")
    args = parser.parse_args()

    if os.path.exists(args.metrics_file):
        with open(args.metrics_file, "r") as f:
            data = json.load(f)
        if "returns" in data:
            plot_learning_curve(
                data["returns"],
                shock_step=data.get("shock_step"),
                save_path=os.path.join(args.output_dir, "learning_curve.png"),
            )
