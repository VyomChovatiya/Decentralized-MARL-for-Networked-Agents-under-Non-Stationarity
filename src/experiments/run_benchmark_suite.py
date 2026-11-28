"""
Multi-Seed Statistical Benchmark Suite & Demo Generator (Tracks 1–4)
Runs:
  - Study 1 (ablation): BayesG ablation ladder on sensor_spoofing vs stealthy_action
  - Study 2 (baselines): 9 algorithms x 4 non-stationarity shock regimes
  - Study 3 (topologies): 7 controlled topologies + post-quarantine spectral lambda_2 analysis
  - Study 4 (cognac): Official COGNAC SysAdmin, BinaryConsensus, Firefighting, and Flow
  - Demo (demo): Animated shockwave GIFs + self-contained offline HTML explorer
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

from src.experiments.run_experiment import run_single_experiment, get_device
from src.evaluation.metrics import (
    aggregate_multi_seed_metrics,
    statistical_comparison,
)
from src.evaluation.plot_results import (
    plot_multi_seed_comparison,
    plot_ablation_grouped_bars,
    plot_regime_heatmap,
    plot_topology_spectral_panel,
)
from src.evaluation.visualize_demo import (
    generate_shockwave_gif,
    generate_interactive_html,
)


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _run_job(payload: Tuple[str, int, Dict[str, Any]]) -> Tuple[str, int, Dict[str, Any]]:
    key, seed, kwargs = payload
    metrics = run_single_experiment(seed=seed, verbose=False, **kwargs)
    return key, seed, metrics


def _execute_batch(
    jobs: List[Tuple[str, int, Dict[str, Any]]],
    keys_order: List[str],
    seeds: List[int],
    workers: int,
    device: str,
) -> Dict[str, Dict[str, Any]]:
    """Run (key, seed, kwargs) jobs in parallel on CPU or serially on CUDA, then aggregate."""
    grouped: Dict[str, Dict[int, Dict[str, Any]]] = {k: {} for k in keys_order}
    eff_workers = 1 if device.startswith("cuda") else max(1, int(workers))

    if eff_workers == 1:
        for job in jobs:
            k, s, m = _run_job(job)
            grouped[k][s] = m
    else:
        with ProcessPoolExecutor(max_workers=eff_workers, initializer=_worker_init) as ex:
            for k, s, m in ex.map(_run_job, jobs):
                grouped[k][s] = m

    aggregated: Dict[str, Dict[str, Any]] = {}
    for k in keys_order:
        runs = [grouped[k][s] for s in seeds]
        aggregated[k] = aggregate_multi_seed_metrics(runs)
    return aggregated


def _format_summary_row(name: str, agg: Dict[str, Any]) -> str:
    sc = agg.get("scalars", {})
    mr = sc.get("mean_return", {})
    pr = sc.get("post_shock_mean", {})
    inst = sc.get("instability_index", {})
    lat = sc.get("adaptation_latency", {})
    comm = sc.get("avg_communication_cost", {})
    return (
        f"   {name:22s} | "
        f"Mean={mr.get('mean', 0):6.2f} [{mr.get('ci_low', 0):6.2f},{mr.get('ci_high', 0):6.2f}] | "
        f"Post={pr.get('mean', 0):6.2f} | "
        f"Inst={inst.get('mean', 0):5.2f} | "
        f"Lat={lat.get('mean', 0):5.1f} | "
        f"Comm={comm.get('mean', 0):4.2f}"
    )


def run_study1_ablation(
    seeds: List[int], device: str, out_root: str, workers: int
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print(">>> [Study 1] BayesG Clean Ablation Ladder (Sensor Spoofing vs Stealthy Action)")
    print("=" * 78)
    out_dir = os.path.join(out_root, "study1_bayesg_ablation")
    os.makedirs(out_dir, exist_ok=True)

    algos = [
        "ippo",
        "networked_ppo",
        "bayesg_heuristic",
        "bayesg_pure_elbo",
        "bayesg_temporal",
    ]
    regimes = ["sensor_spoofing", "stealthy_action"]
    results_by_regime: Dict[str, Dict[str, Any]] = {}

    for reg in regimes:
        print(f"\n--- Regime: {reg} ---")
        jobs = [
            (
                algo,
                s,
                dict(
                    env_name="consensus",
                    topology="ring",
                    num_agents=10,
                    algorithm=algo,
                    k_hops=2,
                    hidden_dim=64,
                    max_steps=30,
                    total_episodes=100,
                    lr=8e-4,
                    shock_step=50,
                    shock_fraction=0.3,
                    selection_mode="random",
                    shock_regime=reg,
                    shock_behavior="adversarial",
                    eval_interval=25,
                    eval_episodes=4,
                    device=device,
                ),
            )
            for algo in algos
            for s in seeds
        ]
        results_by_regime[reg] = _execute_batch(jobs, algos, seeds, workers, device)
        for algo in algos:
            print(_format_summary_row(algo, results_by_regime[reg][algo]))

        plot_multi_seed_comparison(
            results_by_regime[reg],
            title=f"Study 1 Ablation ({reg.replace('_', ' ').title()}, Ring N=10, {len(seeds)} Seeds)",
            shock_step=50,
            save_path=os.path.join(out_dir, f"ablation_{reg}.png"),
        )

    plot_ablation_grouped_bars(
        results_by_regime,
        metric_key="post_shock_mean",
        title="Study 1: Sensor Spoofing vs. Stealthy Action-Only Shock (Mean ± 95% CI)",
        save_path=os.path.join(out_dir, "ablation_grouped_bars.png"),
    )

    stat_tests: Dict[str, Any] = {}
    for reg in regimes:
        stat_tests[reg] = {}
        ref_vals = results_by_regime[reg]["bayesg_temporal"]["raw_vectors"].get(
            "post_shock_mean", []
        )
        for algo in algos:
            if algo == "bayesg_temporal":
                continue
            cand_vals = results_by_regime[reg][algo]["raw_vectors"].get(
                "post_shock_mean", []
            )
            stat_tests[reg][f"bayesg_temporal_vs_{algo}"] = statistical_comparison(
                ref_vals, cand_vals
            )

    payload = {"results_by_regime": results_by_regime, "statistical_tests": stat_tests}
    with open(os.path.join(out_dir, "aggregated_summary.json"), "w") as f:
        json.dump(payload, f, indent=2)
    return payload


def run_study2_baselines(
    seeds: List[int], device: str, out_root: str, workers: int
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print(">>> [Study 2] Literature Baselines Across 4 Non-Stationarity Shock Regimes")
    print("=" * 78)
    out_dir = os.path.join(out_root, "study2_robust_baselines")
    os.makedirs(out_dir, exist_ok=True)

    algos = [
        "ippo",
        "networked_ppo",
        "gat_ppo",
        "median_gnn",
        "trimmed_mean_gnn",
        "gib_ppo",
        "bayesg_temporal",
        "independent_ppo",
        "gossip_ppo",
    ]
    regimes = ["sensor_spoofing", "stealthy_action", "transient", "contagious"]
    results_by_regime: Dict[str, Dict[str, Any]] = {}

    for reg in regimes:
        print(f"\n--- Regime: {reg} (Scale-Free N=12, Hubs) ---")
        jobs = [
            (
                algo,
                s,
                dict(
                    env_name="consensus",
                    topology="scale_free",
                    num_agents=12,
                    algorithm=algo,
                    k_hops=2,
                    hidden_dim=64,
                    max_steps=30,
                    total_episodes=110,
                    lr=8e-4,
                    shock_step=50,
                    shock_end_step=80 if reg == "transient" else None,
                    shock_fraction=0.25,
                    selection_mode="hubs",
                    shock_regime=reg,
                    shock_behavior="adversarial",
                    device=device,
                ),
            )
            for algo in algos
            for s in seeds
        ]
        results_by_regime[reg] = _execute_batch(jobs, algos, seeds, workers, device)
        for algo in algos:
            print(_format_summary_row(algo, results_by_regime[reg][algo]))

        plot_multi_seed_comparison(
            {
                k: results_by_regime[reg][k]
                for k in [
                    "ippo",
                    "networked_ppo",
                    "gat_ppo",
                    "median_gnn",
                    "gib_ppo",
                    "bayesg_temporal",
                ]
            },
            title=f"Study 2 Baselines ({reg.replace('_', ' ').title()}, BA N=12, {len(seeds)} Seeds)",
            shock_step=50,
            shock_end_step=80 if reg == "transient" else None,
            save_path=os.path.join(out_dir, f"baselines_{reg}.png"),
        )

    plot_regime_heatmap(
        results_by_regime,
        metric_key="post_shock_mean",
        title="Study 2: Post-Shock IQM Return (Algorithm × Shock Regime, BA N=12)",
        save_path=os.path.join(out_dir, "regime_resilience_heatmap.png"),
    )

    with open(os.path.join(out_dir, "aggregated_summary.json"), "w") as f:
        json.dump(results_by_regime, f, indent=2)
    return results_by_regime


def run_study3_topologies(
    seeds: List[int], device: str, out_root: str, workers: int
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print(">>> [Study 3] Controlled 7-Topology & Spectral Quarantine Analysis (N=12)")
    print("=" * 78)
    out_dir = os.path.join(out_root, "study3_controlled_topologies")
    os.makedirs(out_dir, exist_ok=True)

    topologies = [
        "ring",
        "grid",
        "regular",
        "watts_strogatz",
        "sbm",
        "erdos_renyi",
        "scale_free",
    ]
    algos = ["ippo", "networked_ppo", "gat_ppo", "median_gnn", "bayesg_temporal"]
    results_by_topo: Dict[str, Dict[str, Any]] = {}

    for topo in topologies:
        print(f"\n--- Topology: {topo} ---")
        jobs = [
            (
                algo,
                s,
                dict(
                    env_name="consensus",
                    topology=topo,
                    num_agents=12,
                    algorithm=algo,
                    k_hops=2,
                    hidden_dim=64,
                    max_steps=30,
                    total_episodes=100,
                    lr=8e-4,
                    shock_step=50,
                    shock_fraction=0.25,
                    selection_mode="hubs",
                    shock_regime="stealthy_action",
                    shock_behavior="adversarial",
                    device=device,
                ),
            )
            for algo in algos
            for s in seeds
        ]
        results_by_topo[topo] = _execute_batch(jobs, algos, seeds, workers, device)
        for algo in algos:
            agg = results_by_topo[topo][algo]
            spec = agg.get("spectral_summary", {})
            l2 = spec.get("healthy_subgraph_lambda2", {}).get("mean", -1.0)
            gcc = spec.get("giant_healthy_component_ratio", {}).get("mean", -1.0)
            print(
                _format_summary_row(algo, agg)
                + (f" | λ2(H)={l2:.2f} GCC={gcc:.2f}" if l2 >= 0 else "")
            )

    plot_topology_spectral_panel(
        results_by_topo,
        save_path=os.path.join(out_dir, "topology_spectral_panel.png"),
    )
    with open(os.path.join(out_dir, "aggregated_summary.json"), "w") as f:
        json.dump(results_by_topo, f, indent=2)
    return results_by_topo


def run_study4_cognac(
    seeds: List[int], device: str, out_root: str, workers: int
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print(">>> [Study 4] Official COGNAC Benchmarks (SysAdmin, Consensus, Firefighting, Flow)")
    print("=" * 78)
    out_dir = os.path.join(out_root, "study4_cognac_benchmarks")
    os.makedirs(out_dir, exist_ok=True)

    cognac_tasks = {
        "cognac_sysadmin": {
            "topology": "scale_free",
            "num_agents": 10,
            "max_steps": 35,
            "shock_step": 50,
            "selection_mode": "hubs",
            "behavior": "stubborn_0",
        },
        "cognac_consensus": {
            "topology": "watts_strogatz",
            "num_agents": 10,
            "max_steps": 30,
            "shock_step": 50,
            "selection_mode": "random",
            "behavior": "adversarial",
        },
        "cognac_firefighting": {
            "topology": "ring",
            "num_agents": 8,
            "max_steps": 30,
            "shock_step": 50,
            "selection_mode": "random",
            "behavior": "stubborn_0",
        },
        "cognac_flow": {
            "topology": "sbm",
            "num_agents": 10,
            "max_steps": 25,
            "shock_step": 50,
            "selection_mode": "hubs",
            "behavior": "random",
        },
    }
    algos = ["ippo", "networked_ppo", "gat_ppo", "median_gnn", "bayesg_temporal"]
    results_by_env: Dict[str, Dict[str, Any]] = {}

    for ename, cfg in cognac_tasks.items():
        print(f"\n--- Official COGNAC: {ename} ({cfg['topology']}, N={cfg['num_agents']}) ---")
        jobs = [
            (
                algo,
                s,
                dict(
                    env_name=ename,
                    topology=cfg["topology"],
                    num_agents=cfg["num_agents"],
                    algorithm=algo,
                    k_hops=2,
                    hidden_dim=64,
                    max_steps=cfg["max_steps"],
                    total_episodes=100,
                    lr=8e-4,
                    shock_step=cfg["shock_step"],
                    shock_fraction=0.20,
                    selection_mode=cfg["selection_mode"],
                    shock_regime="stealthy_action",
                    shock_behavior=cfg["behavior"],
                    device=device,
                ),
            )
            for algo in algos
            for s in seeds
        ]
        results_by_env[ename] = _execute_batch(jobs, algos, seeds, workers, device)
        for algo in algos:
            print(_format_summary_row(algo, results_by_env[ename][algo]))

        plot_multi_seed_comparison(
            results_by_env[ename],
            title=f"Study 4 Official COGNAC: {ename} ({cfg['topology']}, {len(seeds)} Seeds)",
            shock_step=cfg["shock_step"],
            save_path=os.path.join(out_dir, f"{ename}_comparison.png"),
        )

    with open(os.path.join(out_dir, "aggregated_summary.json"), "w") as f:
        json.dump(results_by_env, f, indent=2)
    return results_by_env


def run_demo_generation(device: str, demo_dir: str = "results/demo") -> None:
    print("\n" + "=" * 78)
    print(">>> [Demo] Generating Animated Shockwave GIFs & Offline Interactive HTML Explorer")
    print("=" * 78)
    os.makedirs(demo_dir, exist_ok=True)

    demo_specs = {
        "ba_hub_spoof": {
            "label": "Scale-Free BA Hub Shock (Sensor Spoofing, N=12)",
            "env_name": "consensus",
            "topology": "scale_free",
            "num_agents": 12,
            "max_steps": 30,
            "total_episodes": 100,
            "shock_step": 50,
            "shock_end_step": None,
            "shock_regime": "sensor_spoofing",
            "selection_mode": "hubs",
            "shock_behavior": "adversarial",
            "gif_name": "shockwave_quarantine_ba.gif",
        },
        "sbm_transient": {
            "label": "Modular SBM Transient Shock (Quarantine & Recovery, N=12)",
            "env_name": "consensus",
            "topology": "sbm",
            "num_agents": 12,
            "max_steps": 30,
            "total_episodes": 110,
            "shock_step": 45,
            "shock_end_step": 75,
            "shock_regime": "transient",
            "selection_mode": "hubs",
            "shock_behavior": "adversarial",
            "gif_name": "transient_recovery_sbm.gif",
        },
        "ring_stealthy": {
            "label": "Ring Stealthy Action-Only Shock (Zero Obs Anomaly, N=10)",
            "env_name": "consensus",
            "topology": "ring",
            "num_agents": 10,
            "max_steps": 30,
            "total_episodes": 100,
            "shock_step": 50,
            "shock_end_step": None,
            "shock_regime": "stealthy_action",
            "selection_mode": "random",
            "shock_behavior": "adversarial",
            "gif_name": None,
        },
        "cognac_sysadmin": {
            "label": "Official COGNAC SysAdmin Cascading Faults (Scale-Free N=10)",
            "env_name": "cognac_sysadmin",
            "topology": "scale_free",
            "num_agents": 10,
            "max_steps": 35,
            "total_episodes": 100,
            "shock_step": 50,
            "shock_end_step": None,
            "shock_regime": "stealthy_action",
            "selection_mode": "hubs",
            "shock_behavior": "stubborn_0",
            "gif_name": "cognac_sysadmin_cascade.gif",
        },
    }

    html_scenarios: Dict[str, Dict[str, Any]] = {}
    for skey, spec in demo_specs.items():
        algo_runs: Dict[str, Any] = {}
        for algo in ["networked_ppo", "gat_ppo", "bayesg_temporal"]:
            m = run_single_experiment(
                env_name=spec["env_name"],
                topology=spec["topology"],
                num_agents=spec["num_agents"],
                algorithm=algo,
                k_hops=2,
                hidden_dim=64,
                max_steps=spec["max_steps"],
                total_episodes=spec["total_episodes"],
                lr=8e-4,
                shock_step=spec["shock_step"],
                shock_end_step=spec["shock_end_step"],
                shock_fraction=0.25,
                selection_mode=spec["selection_mode"],
                shock_regime=spec["shock_regime"],
                shock_behavior=spec["shock_behavior"],
                seed=42,
                device=device,
                verbose=False,
                record_trajectory=True,
            )
            algo_runs[algo] = m

        if spec["gif_name"]:
            gif_path = os.path.join(demo_dir, spec["gif_name"])
            generate_shockwave_gif(
                algo_runs["bayesg_temporal"],
                gif_path,
                max_frames=40,
                fps=4,
                title=spec["label"],
            )
            print(f"   Saved animated GIF: {gif_path}")

        html_scenarios[skey] = {
            "label": spec["label"],
            "algorithms": algo_runs,
        }

    html_path = os.path.join(demo_dir, "interactive_shock_explorer.html")
    generate_interactive_html(html_scenarios, html_path)
    print(f"   Saved Interactive Explorer HTML: {html_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Expanded Multi-Seed MARL Benchmark Suite")
    parser.add_argument(
        "--study",
        type=str,
        default="all",
        choices=["all", "ablation", "baselines", "topologies", "cognac", "demo"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output_root", type=str, default="results/expanded_suite")
    args = parser.parse_args()

    device = get_device() if args.device == "auto" else args.device
    t0 = time.perf_counter()
    print("=" * 78)
    print(
        f"[BENCHMARK SUITE] Study={args.study} | Seeds={args.seeds} | "
        f"Device={device} | Workers={args.workers}"
    )
    print("=" * 78)

    if args.study in {"all", "ablation"}:
        run_study1_ablation(args.seeds, device, args.output_root, args.workers)
    if args.study in {"all", "baselines"}:
        run_study2_baselines(args.seeds, device, args.output_root, args.workers)
    if args.study in {"all", "topologies"}:
        run_study3_topologies(args.seeds, device, args.output_root, args.workers)
    if args.study in {"all", "cognac"}:
        run_study4_cognac(args.seeds, device, args.output_root, args.workers)
    if args.study in {"all", "demo"}:
        run_demo_generation(device, demo_dir="results/demo")

    print(f"\n[SUITE COMPLETE] Total wall time: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
