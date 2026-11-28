"""Matched-seed evaluation and ablations for the experimental adaptive objective."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path
import numpy as np
import torch
from src.experiments.run_experiment import run_single_experiment
from src.environments.cognac_wrapper import COGNAC_AVAILABLE

VARIANTS = {
    "ippo": ("ippo", {}),
    "networked_ppo": ("networked_ppo", {}),
    "temporal": ("bayesg_temporal", {}),
    "adaptive": ("bayesg_adaptive", {}),
    "no_reward_prediction": ("bayesg_adaptive", {"reward_coef": 0.0}),
    "fixed_temporal_weight": ("bayesg_adaptive", {"adaptive_weighting": False}),
    "no_temporal_regularization": ("bayesg_adaptive", {"temporal_coef": 0.0}),
}


def execute(job):
    path, config, label = job
    torch.set_num_threads(1)
    path = Path(path)
    if (path / "metrics.json").exists():
        try:
            saved = json.loads((path / "metrics.json").read_text())
        except json.JSONDecodeError:
            saved = None  # interrupted write: rerun this job
        if saved is not None:
            previous = saved["provenance"]["resolved_config"]
            if any(previous.get(k) != v for k, v in config.items()):
                raise ValueError(
                    f"Configuration changed at {path}; use a fresh output directory"
                )
            return str(path)
    m = run_single_experiment(**config, output_dir=str(path))
    m["variant"] = label
    (path / "metrics.json").write_text(json.dumps(m, indent=2))
    return str(path)


def paired_ci(values):
    a = np.array(values, dtype=float)
    rng = np.random.default_rng(2718)
    boot = rng.choice(a, (10000, len(a)), replace=True).mean(1)
    return dict(
        mean=float(a.mean()),
        low=float(np.quantile(boot, 0.025)),
        high=float(np.quantile(boot, 0.975)),
        n=len(a),
    )


def summarize(root):
    grouped = {}
    for p in Path(root).glob("*/*/*/*/*/metrics.json"):
        m = json.loads(p.read_text())
        c = m["provenance"]["resolved_config"]
        env, topology, regime, variant, seed = p.relative_to(root).parts[:-1]
        # Held-out native reward averaged over post-shock checkpoints; fixed horizon across variants.
        start = c["shock_step"] or 1
        samples = [
            r for ep, r in zip(m["eval_episodes_x"], m["eval_returns"]) if ep >= start
        ]
        checkpoints = [ep for ep in m["eval_episodes_x"] if ep >= start]
        area = sum(
            (samples[i] + samples[i - 1]) * 0.5 * (checkpoints[i] - checkpoints[i - 1])
            for i in range(1, len(samples))
        )
        scores = dict(
            heldout_post_return=float(np.mean(samples)),
            heldout_post_area=float(area),
            recovery_latency=float(m["adaptation_latency"]),
            communication_cost=float(m["avg_communication_cost"]),
        )
        grouped.setdefault((env, topology, regime), {}).setdefault(variant, {})[
            int(seed)
        ] = scores
    summary = []
    for key, variants in sorted(grouped.items()):
        if "adaptive" not in variants:
            continue
        for baseline, values in variants.items():
            if baseline == "adaptive":
                continue
            seeds = sorted(set(values) & set(variants["adaptive"]))
            comparisons = {
                metric
                + "_difference": paired_ci(
                    [variants["adaptive"][s][metric] - values[s][metric] for s in seeds]
                )
                for metric in (
                    "heldout_post_return",
                    "heldout_post_area",
                    "recovery_latency",
                    "communication_cost",
                )
            }
            summary.append(
                dict(
                    environment=key[0],
                    topology=key[1],
                    regime=key[2],
                    comparison="adaptive - " + baseline,
                    **comparisons,
                )
            )
    (Path(root) / "paired_summary.json").write_text(json.dumps(summary, indent=2))
    lines = [
        "# Adaptive BayesG: matched-seed results",
        "",
        "Score: mean held-out native task return at post-shock evaluation checkpoints. Positive paired differences favor adaptive. Bootstrap intervals use paired seeds; five seeds remain limited evidence.",
        "",
        "| Environment | Topology | Regime | Comparison | Mean difference [95% CI] |",
        "|---|---|---|---|---|",
    ]
    for r in summary:
        v = r["heldout_post_return_difference"]
        lines.append(
            f"| {r['environment']} | {r['topology']} | {r['regime']} | {r['comparison']} | {v['mean']:.3f} [{v['low']:.3f}, {v['high']:.3f}] |"
        )
    lines += [
        "",
        "These are experimental results, not a guarantee of improvement. No default algorithm is promoted automatically. Full native/learning returns, recovery metrics, communication costs and provenance are in each run directory.",
    ]
    (Path(root) / "REPORT.md").write_text("\n".join(lines) + "\n")
    if summary:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        environments = sorted({r["environment"] for r in summary})
        fig, axes = plt.subplots(
            1, len(environments), figsize=(7 * len(environments), 6), squeeze=False
        )
        for ax, env in zip(axes[0], environments):
            rows = [
                r
                for r in summary
                if r["environment"] == env and r["comparison"] == "adaptive - temporal"
            ]
            values = [r["heldout_post_return_difference"] for r in rows]
            means = np.array([v["mean"] for v in values])
            ax.errorbar(
                means,
                np.arange(len(rows)),
                xerr=[
                    means - np.array([v["low"] for v in values]),
                    np.array([v["high"] for v in values]) - means,
                ],
                fmt="o",
                capsize=4,
                color="#287c78",
            )
            ax.axvline(0, color="gray", linestyle="--")
            ax.set_yticks(
                np.arange(len(rows)),
                [r["topology"] + " / " + r["regime"] for r in rows],
            )
            ax.set_title(env)
            ax.set_xlabel("Adaptive minus corrected Temporal BayesG")
            ax.grid(axis="x", alpha=0.2)
        fig.suptitle(
            "Held-out native return · paired seed differences with 95% bootstrap intervals"
        )
        fig.tight_layout()
        fig.savefig(Path(root) / "comparison_summary.png", dpi=160)
        plt.close(fig)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/adaptive_suite")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(root)
        return
    environments = ["consensus"] + (["cognac_sysadmin"] if COGNAC_AVAILABLE else [])
    jobs = []
    for env, topology, regime, variant, seed in product(
        environments,
        ["ring", "scale_free"],
        ["none", "reward", "transient_reward", "action"],
        VARIANTS,
        args.seeds,
    ):
        algorithm, opts = VARIANTS[variant]
        config = dict(
            env_name=env,
            topology=topology,
            algorithm=algorithm,
            adaptive_options=opts,
            seed=seed,
            num_agents=10,
            total_episodes=args.episodes,
            max_steps=args.max_steps,
            hidden_dim=64,
            k_hops=1,
            epochs=4,
            device="cpu",
            verbose=False,
            shock_fraction=0.3,
            shock_step=None if regime == "none" else max(2, args.episodes // 2),
            shock_end_step=(
                max(3, args.episodes * 3 // 4) if regime == "transient_reward" else None
            ),
            shock_regime=(
                "stealthy_action" if regime == "action" else "reward_redistribution"
            ),
            eval_interval=max(1, args.episodes // 10),
            eval_episodes=4,
        )
        jobs.append(
            (str(root / env / topology / regime / variant / str(seed)), config, variant)
        )
    (root / "manifest.json").write_text(
        json.dumps(
            dict(
                jobs=len(jobs),
                seeds=args.seeds,
                episodes=args.episodes,
                max_steps=args.max_steps,
                environments=environments,
                skipped=(
                    []
                    if COGNAC_AVAILABLE
                    else ["cognac_sysadmin: missing optional dependency"]
                ),
            ),
            indent=2,
        )
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            f.result()
            if i % 10 == 0:
                print(f"{i}/{len(jobs)} runs complete", flush=True)
    summarize(root)


if __name__ == "__main__":
    main()
