"""Resumable, source-snapshotted consensus factorial sweep. See --help."""

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import redirect_stdout, redirect_stderr
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import distributions
from itertools import islice, product
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback

TOPOLOGIES = ["ring", "grid", "erdos_renyi", "scale_free", "watts_strogatz", "sbm", "regular"]
ALGORITHMS = ["ippo", "networked_ppo", "bayesg_temporal", "bayesg_adaptive",
              "bayesg_pure_elbo", "bayesg_heuristic", "bayesg_legacy", "gat_ppo",
              "median_gnn", "trimmed_mean_gnn", "gib_ppo", "independent_ppo", "gossip_ppo"]
REGIMES = ["reward_redistribution", "sensor_spoofing", "stealthy_action", "transient",
           "migrating", "contagious", "topology_churn"]
SELECTIONS = ["random", "hubs", "boundary", "none"]
DEFAULT_OUTPUT = "results/full_consensus_sweep_2026_11_28"


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_hash(directory):
    h = hashlib.sha256()
    for path in sorted((directory / "src").rglob("*.py")):
        h.update(str(path.relative_to(directory)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def build_jobs(spec):
    start, end = spec.get("case_range", [1, None])
    yield from islice(build_all_jobs(spec), start - 1, end)


def build_all_jobs(spec):
    # Interleave algorithms to expose failures across implementations early.
    for topology, n, seed, regime, selection, algorithm in product(
        spec["topologies"], spec["agents"], spec["seeds"], spec["regimes"],
        spec["selections"], spec["algorithms"]
    ):
        config = dict(env_name="consensus", topology=topology, num_agents=n,
                      seed=seed, algorithm=algorithm, shock_regime=regime,
                      selection_mode=selection, total_episodes=spec["episodes"],
                      max_steps=spec["max_steps"], shock_step=spec["shock_step"],
                      shock_end_step=spec["transient_end"] if regime == "transient" else None,
                      shock_fraction=0.3, reward_strength=1.0, shock_behavior="adversarial",
                      device="cpu", hidden_dim=64, k_hops=1, epochs=4,
                      lr=0.001, gamma=0.98, gae_lambda=0.95, clip_ratio=0.2,
                      eval_interval=spec["eval_interval"], eval_episodes=4,
                      verbose=False, record_trajectory=False)
        key = f"consensus/{topology}/agents_{n}/{algorithm}/{regime}/{selection}/seed_{seed}"
        yield dict(key=key, config=config, config_hash=digest(config))


def initialize_worker():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def execute(root, job, code_hash):
    from src.experiments.run_experiment import run_single_experiment
    directory = Path(root) / "runs" / job["key"]
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    status = dict(key=job["key"], config_hash=job["config_hash"], source_hash=code_hash,
                  started_at=now(), pid=os.getpid(), state="running")
    atomic_json(directory / "job.json", status)
    with (directory / "worker.log").open("a", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                random.seed(job["config"]["seed"])
                metrics = run_single_experiment(**job["config"], output_dir=str(directory))
                if len(metrics["returns"]) != job["config"]["total_episodes"]:
                    raise RuntimeError("Incomplete episode history")
                status.update(state="completed", mean_return=metrics["mean_return"],
                              final_mean_return=metrics["final_mean_return"],
                              eval_final_return=metrics.get("eval_final_return"),
                              adaptation_latency=metrics.get("adaptation_latency"),
                              avg_communication_cost=metrics.get("avg_communication_cost"))
            except Exception:
                error = traceback.format_exc()
                print(error, flush=True)
                status.update(state="failed", error=error)
    status.update(finished_at=now(), seconds=time.monotonic() - started)
    atomic_json(directory / "job.json", status)
    return status


def completed(root, job, code_hash):
    directory = root / "runs" / job["key"]
    try:
        record = json.loads((directory / "job.json").read_text())
        if record["config_hash"] != job["config_hash"] or record["source_hash"] != code_hash:
            raise ValueError(f"Provenance mismatch: {directory}")
        if record["state"] == "completed":
            metrics = json.loads((directory / "metrics.json").read_text())
            return (len(metrics["returns"]) == job["config"]["total_episodes"]
                    and (directory / "model.pt").is_file())
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        pass
    return False


def prepare(root, spec):
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["spec"] != spec:
            raise ValueError("Sweep settings differ from manifest; choose a new output directory")
        if source_hash(root / "source") != manifest["source_hash"]:
            raise ValueError("Saved source snapshot changed; refusing to mix implementations")
        return manifest
    source = root / "source"
    project = Path(__file__).resolve().parents[2]
    shutil.copytree(project / "src", source / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    for name in ("pyproject.toml", "requirements.txt"):
        shutil.copy2(project / name, source / name)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=project, text=True)
    (source / "git_status.txt").write_text(dirty)
    (source / "tracked_changes.patch").write_bytes(
        subprocess.check_output(["git", "diff", "HEAD"], cwd=project))
    (source / "packages.txt").write_text("\n".join(sorted(
        f"{d.metadata['Name']}=={d.version}" for d in distributions()
    )) + "\n")
    jobs = list(build_jobs(spec))
    manifest = dict(created_at=now(), spec=spec, total_jobs=len(jobs),
                    source_hash=source_hash(source), git_revision=revision,
                    git_dirty=bool(dirty), python=sys.version,
                    notes=["50 is an episode step limit; native early termination is retained.",
                           "none disables agent shocks but not topology churn.",
                           "boundary includes the aliases periphery/peripheral; aliases are not duplicated.",
                           "Graph and algorithm aliases are not duplicated.",
                           "Each completed job includes model weights; step replay is disabled to limit disk use."])
    with (root / "jobs.jsonl").open("w") as f:
        for job in jobs:
            f.write(json.dumps(job) + "\n")
    atomic_json(manifest_path, manifest)
    return manifest


def focused_case(job):
    c = job["config"]
    if c["algorithm"] not in {"ippo", "independent_ppo", "networked_ppo", "bayesg_temporal", "bayesg_adaptive"}:
        return False
    regime, selection = c["shock_regime"], c["selection_mode"]
    if regime == "topology_churn":
        return selection == "none" and c["algorithm"] not in {"ippo", "independent_ppo"}
    if selection == "none":
        return regime == "reward_redistribution"
    if selection == "random":
        return True
    return (c["topology"] in {"scale_free", "sbm"}
            and regime in {"reward_redistribution", "stealthy_action"})


def run(root, manifest, workers, case_range=None, focused=False):
    lock = (root / "sweep.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another coordinator already owns this sweep")
    (root / "sweep.pid").write_text(str(os.getpid()))
    spec = manifest["spec"]
    if case_range is not None:
        spec = dict(spec, case_range=case_range)
    jobs = list(build_jobs(spec))
    if focused:
        jobs = [job for job in jobs if focused_case(job)]
        atomic_json(root / "focused_manifest.json", dict(
            total_jobs=len(jobs), source_hash=manifest["source_hash"], spec=spec,
            selection="focused_case in scheduler source", keys=[j["key"] for j in jobs]))
        with (root / "focused_jobs.jsonl").open("w") as file:
            for job in jobs:
                file.write(json.dumps(job) + "\n")
    code_hash = manifest["source_hash"]
    pending_jobs = [j for j in jobs if not completed(root, j, code_hash)]
    progress = dict(state="running", started_at=now(), updated_at=now(), pid=os.getpid(),
                    total=len(jobs), completed=len(jobs)-len(pending_jobs), failed=0,
                    remaining=len(pending_jobs), active=[], workers=workers)
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True
        print("Stop requested: finishing active jobs, then exiting.", flush=True)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    atomic_json(root / "progress.json", progress)
    print(f"{now()} total={len(jobs)} already_complete={progress['completed']} workers={workers}", flush=True)
    iterator = iter(pending_jobs)
    fields = ["key", "state", "mean_return", "final_mean_return", "eval_final_return",
              "adaptation_latency", "avg_communication_cost", "seconds", "finished_at"]
    csv_path = root / ("focused_summary.csv" if focused else "summary.csv")
    if focused:
        # Rebuild from verified completion markers, including reused original runs.
        with csv_path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for job in jobs:
                if completed(root, job, code_hash):
                    writer.writerow(json.loads((root / "runs" / job["key"] / "job.json").read_text()))
    needs_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {}
        with (root / "progress.jsonl").open("a", buffering=1) as events, csv_path.open("a", newline="", buffering=1) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fields, extrasaction="ignore")
            if needs_header:
                writer.writeheader()
            while True:
                if shutil.disk_usage(root).free < 5 * 1024**3:
                    stop = True
                    progress["pause_reason"] = "Less than 5 GiB free disk space"
                while not stop and len(futures) < workers:
                    job = next(iterator, None)
                    if job is None:
                        break
                    future = pool.submit(execute, str(root), job, code_hash)
                    futures[future] = job
                progress.update(updated_at=now(), active=[j["key"] for j in futures.values()],
                                state="stopping" if stop else "running")
                atomic_json(root / "progress.json", progress)
                if not futures:
                    break
                ready, _ = wait(futures, timeout=10, return_when=FIRST_COMPLETED)
                for future in ready:
                    job = futures.pop(future)
                    try:
                        result = future.result()
                    except Exception:
                        result = dict(key=job["key"], state="failed", error=traceback.format_exc())
                    progress[result["state"]] += 1
                    progress["remaining"] = progress["total"]-progress["completed"]-progress["failed"]
                    events.write(json.dumps(result) + "\n")
                    writer.writerow(result)
                    print(f"{now()} {result['state']} {job['key']} completed={progress['completed']}/{progress['total']} failed={progress['failed']}", flush=True)
                # Avoid thousands of repeated failures from a systemic problem.
                if progress["failed"] >= 20:
                    stop = True
    progress.update(state="paused" if stop else ("completed_with_failures" if progress["failed"] else "completed"),
                    updated_at=now(), active=[])
    atomic_json(root / "progress.json", progress)
    lock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default=DEFAULT_OUTPUT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--detach", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--snapshot-worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--continue-original", action="store_true",
                   help="Run a case range against an existing full manifest and its artifacts")
    p.add_argument("--focused", action="store_true", help="Run the 7,650-case single-laptop selection")
    p.add_argument("--topologies", nargs="+", choices=TOPOLOGIES, default=TOPOLOGIES)
    p.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=ALGORITHMS)
    p.add_argument("--regimes", nargs="+", choices=REGIMES, default=REGIMES)
    p.add_argument("--selections", nargs="+", choices=SELECTIONS, default=SELECTIONS)
    p.add_argument("--agents", nargs="+", type=int, default=[10, 20, 30, 40, 50])
    p.add_argument("--seeds", nargs="+", type=int, default=[69, 67, 420, 42, 50])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--shock-step", type=int, default=50)
    p.add_argument("--transient-end", type=int, default=85)
    p.add_argument("--eval-interval", type=int, default=10)
    p.add_argument("--case-range", nargs=2, type=int, metavar=("FIRST", "LAST"),
                   help="Inclusive 1-based range in the deterministic case order")
    args = p.parse_args()
    root = Path(args.output).resolve()
    if args.status:
        print((root / "progress.json").read_text())
        return
    if args.workers < 1 or args.episodes < 1 or args.max_steps < 1 or min(args.agents) < 5:
        p.error("workers/episodes/max-steps must be positive; agents must be >=5")
    spec = {key: getattr(args, key) for key in ("topologies", "algorithms", "regimes", "selections",
             "agents", "seeds", "episodes", "max_steps", "shock_step", "transient_end", "eval_interval")}
    for key in ("topologies", "algorithms", "regimes", "selections", "agents", "seeds"):
        if len(spec[key]) != len(set(spec[key])):
            p.error(f"Duplicate entries in {key}")
    if args.case_range:
        total = 1
        for key in ("topologies", "algorithms", "regimes", "selections", "agents", "seeds"):
            total *= len(spec[key])
        first, last = args.case_range
        if not 1 <= first <= last <= total:
            p.error(f"case-range must satisfy 1 <= FIRST <= LAST <= {total}")
        spec["case_range"] = args.case_range
    if args.snapshot_worker:
        manifest = json.loads((root / "manifest.json").read_text())
        if source_hash(root / "source") != manifest["source_hash"]:
            raise SystemExit("Snapshot hash mismatch")
        run(root, manifest, args.workers, args.case_range if args.continue_original else None, args.focused)
        return
    if args.continue_original:
        if not args.case_range:
            p.error("--continue-original requires --case-range")
        if not (root / "manifest.json").is_file():
            p.error("--continue-original requires an existing full manifest")
        manifest = prepare(root, {key: value for key, value in spec.items() if key != "case_range"})
        count = args.case_range[1] - args.case_range[0] + 1
    else:
        manifest = prepare(root, spec)
        count = manifest["total_jobs"]
    if args.focused:
        count_spec = dict(manifest["spec"])
        if args.continue_original:
            count_spec["case_range"] = args.case_range
        count = sum(focused_case(job) for job in build_jobs(count_spec))
    print(f"{count} jobs; results: {root}", flush=True)
    if args.dry_run:
        return
    command = [sys.executable, "-m", "src.experiments.run_full_sweep", "--snapshot-worker",
               "--output", str(root), "--workers", str(args.workers)]
    if args.continue_original:
        # Use the new scheduler with the original frozen training implementation.
        command = [sys.executable, str(Path(__file__).resolve()), *command[3:],
                   "--continue-original", "--case-range", *map(str, args.case_range)]
    if args.focused:
        command.append("--focused")
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1",
                       MPLCONFIGDIR=str(root / "matplotlib_cache"))
    if args.continue_original:
        environment["PYTHONPATH"] = str(root / "source")
    if args.detach:
        with (root / "sweep.log").open("a") as log:
            process = subprocess.Popen(command, cwd=root / "source", env=environment,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        print(f"Launched coordinator PID {process.pid}; log: {root / 'sweep.log'}", flush=True)
    else:
        subprocess.run(command, cwd=root / "source", env=environment, check=True)


if __name__ == "__main__":
    main()
