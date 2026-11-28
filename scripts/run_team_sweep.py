"""Run one CPU-only team assignment with its assigned worker limit."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

RANGES = {"mine": (1, 37000), "teammate1": (37001, 52000), "teammate2": (52001, 63700)}
WORKERS = {"mine": 15, "teammate1": 6, "teammate2": 6}


def available_cpus():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assignment", choices=RANGES)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    workers = min(WORKERS[args.assignment], available_cpus()) if args.workers is None else args.workers
    if workers < 1:
        parser.error("workers must be positive")
    first, last = RANGES[args.assignment]
    root = Path(__file__).resolve().parents[1]
    output = args.output or f"results/team_consensus/{args.assignment}"
    original = "results/full_consensus_sweep_2026_11_28"
    continue_original = (args.assignment == "mine" and not args.output
                         and (root / original / "manifest.json").is_file())
    if continue_original:
        output = original
    command = [sys.executable, "-m", "src.experiments.run_full_sweep",
               "--case-range", str(first), str(last), "--workers", str(workers),
               "--output", output]
    if continue_original:
        command.append("--continue-original")
    for flag in ("detach", "status", "dry_run"):
        if getattr(args, flag):
            command.append("--" + flag.replace("_", "-"))
    print(f"{args.assignment}: cases {first}–{last}, {last-first+1} runs, "
          f"{workers} CPU workers", flush=True)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run(command, cwd=root, env=environment, check=True)


if __name__ == "__main__":
    main()
