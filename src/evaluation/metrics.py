"""
Core MARL Evaluation Metrics & Statistical Aggregation (Track 1 / Track 3)
Calculates convergence, shock alignment (1-based episodes), sustained adaptation latency,
communication overhead, bootstrapped 95% CIs, IQM, and hypothesis tests.
"""
from typing import List, Dict, Any, Optional, Callable, Sequence
import numpy as np
from scipy import stats


def interquartile_mean(values: Sequence[float]) -> float:
    """Compute Interquartile Mean (IQM): mean of the middle 50% of sorted values."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0:
        return 0.0
    if n < 4:
        return float(np.mean(arr))
    low = int(np.floor(0.25 * n))
    high = int(np.ceil(0.75 * n))
    mid = arr[low:high]
    return float(np.mean(mid)) if len(mid) > 0 else float(np.mean(arr))


def bootstrap_ci(
    values: Sequence[float],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute point estimate and percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    est = float(stat_fn(arr))
    if n == 1 or np.allclose(arr, arr[0]):
        return {"estimate": est, "ci_low": est, "ci_high": est}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    samples = arr[idx]
    if stat_fn is np.mean:
        boot_stats = np.mean(samples, axis=1)
    else:
        boot_stats = np.array([stat_fn(row) for row in samples], dtype=np.float64)

    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(boot_stats, alpha))
    hi = float(np.quantile(boot_stats, 1.0 - alpha))
    return {"estimate": est, "ci_low": lo, "ci_high": hi}


def statistical_comparison(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> Dict[str, float]:
    """
    Compare two independent seed distributions via Welch's t-test, Mann-Whitney U, and Cohen's d.
    Positive Cohen's d indicates values_a > values_b.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) < 2 or len(b) < 2:
        return {
            "mean_diff": float(np.mean(a) - np.mean(b)) if len(a) and len(b) else 0.0,
            "welch_p": 1.0,
            "mann_whitney_p": 1.0,
            "cohens_d": 0.0,
        }

    if np.allclose(a, b):
        return {"mean_diff": 0.0, "welch_p": 1.0, "mann_whitney_p": 1.0, "cohens_d": 0.0}

    _, welch_p = stats.ttest_ind(a, b, equal_var=False)
    try:
        _, mw_p = stats.mannwhitneyu(a, b, alternative="two-sided")
    except ValueError:
        mw_p = 1.0

    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)
    pooled_std = np.sqrt(((len(a) - 1) * var_a + (len(b) - 1) * var_b) / max(1, len(a) + len(b) - 2))
    cohens_d = float((np.mean(a) - np.mean(b)) / pooled_std) if pooled_std > 1e-12 else 0.0

    return {
        "mean_diff": float(np.mean(a) - np.mean(b)),
        "welch_p": float(1.0 if np.isnan(welch_p) else welch_p),
        "mann_whitney_p": float(1.0 if np.isnan(mw_p) else mw_p),
        "cohens_d": cohens_d,
    }


def compute_experiment_metrics(
    returns: List[float],
    shock_step: Optional[int] = None,
    comm_costs: Optional[List[float]] = None,
    window_size: int = 10,
    successes: Optional[List[float]] = None,
    episode_lengths: Optional[List[int]] = None,
    discrete_messages: Optional[List[float]] = None,
    sustained_k: int = 2,
) -> Dict[str, Any]:
    """
    Compute rigorous metrics from an experiment run.

    Args:
        returns: list of episodic returns over training (1-based episodes 1..N mapped to indices 0..N-1)
        shock_step: 1-based episode index where shock begins (ep >= shock_step is shocked -> index shock_step - 1)
        comm_costs: list of average active communication ratios per episode
        window_size: smoothing window for convergence calculation
        successes: optional per-episode binary/float success indicator
        episode_lengths: optional per-episode step count
        discrete_messages: optional per-episode average discrete neighbor messages per step
        sustained_k: consecutive rolling windows required above target for sustained recovery
    """
    returns_arr = np.array(returns, dtype=np.float64)
    N = len(returns_arr)

    if N == 0:
        return {}

    kernel = np.ones(min(window_size, N)) / min(window_size, N)
    smoothed = np.convolve(returns_arr, kernel, mode="valid")

    max_return = float(np.max(smoothed)) if len(smoothed) > 0 else float(np.max(returns_arr))
    min_return = float(np.min(returns_arr))
    mean_return = float(np.mean(returns_arr))
    final_window = min(20, N)
    final_mean_return = float(np.mean(returns_arr[-final_window:]))

    # 1. Convergence speed: first smoothed episode (1-based endpoint) reaching 90% of max return
    threshold_90 = 0.9 * max_return if max_return > 0 else max_return - 0.1 * abs(max_return)
    conv_indices = np.where(smoothed >= threshold_90)[0]
    convergence_episode = int(conv_indices[0] + min(window_size, N)) if len(conv_indices) > 0 else N

    # 2. Non-stationarity shock metrics (strict 1-based shock_step -> 0-based shock_idx alignment)
    instability_index = 0.0
    instability_variance = 0.0
    detrended_instability = 0.0
    adaptation_latency = 0 if (shock_step is None or shock_step <= 1) else N
    shock_drop = 0.0
    pre_shock_mean = mean_return
    post_shock_mean = mean_return

    if shock_step is not None and 1 < shock_step <= N:
        shock_idx = shock_step - 1
        pre_start = max(0, shock_idx - 20)
        pre_slice = returns_arr[pre_start:shock_idx]
        pre_shock_mean = float(np.mean(pre_slice))

        post_shock_slice = returns_arr[shock_idx:]
        post_shock_mean = float(np.mean(post_shock_slice))

        if len(post_shock_slice) > 0:
            post_min = float(np.min(post_shock_slice[: min(15, len(post_shock_slice))]))
            shock_drop = float(pre_shock_mean - post_min)

            window_slice = returns_arr[max(0, shock_idx - 15) : min(N, shock_idx + 15)]
            instability_index = float(np.std(window_slice))
            instability_variance = float(np.var(window_slice))
            if len(window_slice) > 1:
                detrended_instability = float(np.std(np.diff(window_slice)))

            recovery_target = (
                0.85 * pre_shock_mean if pre_shock_mean > 0 else pre_shock_mean - 1.5
            )
            w_rec = min(4, len(post_shock_slice))
            post_smoothed = np.convolve(post_shock_slice, np.ones(w_rec) / w_rec, mode="valid")
            above = post_smoothed >= recovery_target

            eff_k = min(max(1, sustained_k), len(above))
            recovered_idx = None
            for i in range(len(above) - eff_k + 1):
                if bool(np.all(above[i : i + eff_k])):
                    recovered_idx = i
                    break

            adaptation_latency = int(recovered_idx) if recovered_idx is not None else len(post_shock_slice)

    # 3. Communication cost
    avg_comm_cost = float(np.mean(comm_costs)) if comm_costs is not None and len(comm_costs) > 0 else 0.0

    result: Dict[str, Any] = {
        "mean_return": mean_return,
        "final_mean_return": final_mean_return,
        "max_return": max_return,
        "min_return": min_return,
        "pre_shock_mean": pre_shock_mean,
        "post_shock_mean": post_shock_mean,
        "convergence_episode": convergence_episode,
        "instability_index": instability_index,
        "instability_variance": instability_variance,
        "detrended_instability": detrended_instability,
        "adaptation_latency": adaptation_latency,
        "shock_drop": shock_drop,
        "avg_communication_cost": avg_comm_cost,
    }

    if successes is not None and len(successes) == N:
        succ_arr = np.asarray(successes, dtype=np.float64)
        result["mean_success_rate"] = float(np.mean(succ_arr))
        if shock_step is not None and 1 < shock_step <= N:
            shock_idx = shock_step - 1
            result["pre_shock_success_rate"] = float(np.mean(succ_arr[max(0, shock_idx - 20) : shock_idx]))
            result["post_shock_success_rate"] = float(np.mean(succ_arr[shock_idx:]))
        else:
            result["pre_shock_success_rate"] = float(np.mean(succ_arr))
            result["post_shock_success_rate"] = float(np.mean(succ_arr))

    if episode_lengths is not None and len(episode_lengths) > 0:
        result["mean_episode_length"] = float(np.mean(episode_lengths))

    if discrete_messages is not None and len(discrete_messages) > 0:
        result["avg_discrete_messages"] = float(np.mean(discrete_messages))

    return result


def aggregate_multi_seed_metrics(
    runs: List[Dict[str, Any]],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Aggregate a list of single-seed metric dicts into IQM, mean, std, and bootstrapped 95% CIs.
    """
    if not runs:
        return {}

    scalar_keys = [
        "mean_return",
        "final_mean_return",
        "max_return",
        "pre_shock_mean",
        "post_shock_mean",
        "convergence_episode",
        "instability_index",
        "detrended_instability",
        "adaptation_latency",
        "shock_drop",
        "avg_communication_cost",
        "mean_success_rate",
        "pre_shock_success_rate",
        "post_shock_success_rate",
        "mean_episode_length",
        "avg_discrete_messages",
        "wall_time_sec",
        "peak_vram_mb",
        "param_count",
        "eval_final_return",
        "eval_post_shock_return",
    ]

    scalars: Dict[str, Dict[str, float]] = {}
    raw_vectors: Dict[str, List[float]] = {}

    for key in scalar_keys:
        vals = [
            float(r[key])
            for r in runs
            if key in r and r[key] is not None and not np.isnan(float(r[key]))
        ]
        if len(vals) == 0:
            continue
        raw_vectors[key] = vals
        mean_ci = bootstrap_ci(vals, stat_fn=np.mean, n_bootstrap=n_bootstrap, seed=seed)
        iqm_ci = bootstrap_ci(vals, stat_fn=interquartile_mean, n_bootstrap=n_bootstrap, seed=seed)
        scalars[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "median": float(np.median(vals)),
            "iqm": float(iqm_ci["estimate"]),
            "ci_low": float(mean_ci["ci_low"]),
            "ci_high": float(mean_ci["ci_high"]),
            "iqm_ci_low": float(iqm_ci["ci_low"]),
            "iqm_ci_high": float(iqm_ci["ci_high"]),
            "n_seeds": len(vals),
        }

    # Aggregate quarantine spectral metrics if present
    spectral_keys = [
        "effective_algebraic_connectivity",
        "healthy_subgraph_lambda2",
        "giant_healthy_component_ratio",
        "shocked_edge_suppression_ratio",
        "incoming_shocked_suppression_ratio",
        "healthy_edge_retention_ratio",
    ]
    spectral_summary: Dict[str, Dict[str, float]] = {}
    for sk in spectral_keys:
        vals = [
            float(r["quarantine_spectral_stats"][sk])
            for r in runs
            if "quarantine_spectral_stats" in r
            and isinstance(r["quarantine_spectral_stats"], dict)
            and sk in r["quarantine_spectral_stats"]
        ]
        if vals:
            mean_ci = bootstrap_ci(vals, stat_fn=np.mean, n_bootstrap=n_bootstrap, seed=seed)
            spectral_summary[sk] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "iqm": interquartile_mean(vals),
                "ci_low": mean_ci["ci_low"],
                "ci_high": mean_ci["ci_high"],
            }

    # Aggregate per-episode learning curves
    returns_mat = np.array([r["returns"] for r in runs if "returns" in r], dtype=np.float64)
    curves: Dict[str, Any] = {}
    if returns_mat.ndim == 2 and returns_mat.shape[0] > 0:
        n_seeds_c, n_eps = returns_mat.shape
        ci_low = np.zeros(n_eps, dtype=np.float64)
        ci_high = np.zeros(n_eps, dtype=np.float64)
        iqm_curve = np.zeros(n_eps, dtype=np.float64)
        for ep in range(n_eps):
            col = returns_mat[:, ep]
            b = bootstrap_ci(col, stat_fn=np.mean, n_bootstrap=500, seed=seed + ep)
            ci_low[ep] = b["ci_low"]
            ci_high[ep] = b["ci_high"]
            iqm_curve[ep] = interquartile_mean(col)

        curves["mean"] = np.mean(returns_mat, axis=0).tolist()
        curves["std"] = (
            np.std(returns_mat, axis=0, ddof=1).tolist()
            if n_seeds_c > 1
            else np.zeros(n_eps).tolist()
        )
        curves["iqm"] = iqm_curve.tolist()
        curves["ci_low"] = ci_low.tolist()
        curves["ci_high"] = ci_high.tolist()

    eval_curves: Dict[str, Any] = {}
    eval_runs = [r["eval_returns"] for r in runs if r.get("eval_returns")]
    if eval_runs and all(len(x) == len(eval_runs[0]) for x in eval_runs):
        ev_mat = np.array(eval_runs, dtype=np.float64)
        eval_curves["episodes"] = runs[0].get("eval_episodes_x", [])
        eval_curves["mean"] = np.mean(ev_mat, axis=0).tolist()
        eval_curves["std"] = (
            np.std(ev_mat, axis=0, ddof=1).tolist()
            if ev_mat.shape[0] > 1
            else np.zeros(ev_mat.shape[1]).tolist()
        )

    return {
        "algorithm": runs[0].get("algorithm"),
        "topology": runs[0].get("topology"),
        "env_name": runs[0].get("env_name", "consensus"),
        "shock_regime": runs[0].get("shock_regime"),
        "num_agents": runs[0].get("num_agents"),
        "shock_step": runs[0].get("shock_step"),
        "n_seeds": len(runs),
        "seeds": [r.get("seed") for r in runs],
        "scalars": scalars,
        "raw_vectors": raw_vectors,
        "spectral_summary": spectral_summary,
        "curves": curves,
        "eval_curves": eval_curves,
    }
