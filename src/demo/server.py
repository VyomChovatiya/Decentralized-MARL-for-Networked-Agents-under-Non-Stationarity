"""Run with python -m src.demo.server; serves only on loopback."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from src.environments.registry import environment_metadata, validate_environment
from src.experiments.shock_protocol import (
    NonStationarityShockController,
    VALID_SHOCK_REGIMES,
)

ROOT = Path(__file__).resolve().parents[2]
ALGORITHMS = [
    "ippo",
    "networked_ppo",
    "bayesg_temporal",
    "bayesg_adaptive",
    "bayesg_pure_elbo",
    "bayesg_heuristic",
    "bayesg_legacy",
    "gat_ppo",
    "median_gnn",
    "trimmed_mean_gnn",
    "gib_ppo",
    "independent_ppo",
    "gossip_ppo",
]
DEFAULTS = dict(
    env_name="consensus",
    topology="ring",
    num_agents=10,
    algorithm="bayesg_adaptive",
    seed=42,
    total_episodes=100,
    max_steps=30,
    shock_step=50,
    shock_end_step=None,
    shock_fraction=0.3,
    reward_strength=1.0,
    shock_regime="reward_redistribution",
    selection_mode="random",
    record_trajectory=True,
    eval_interval=25,
    eval_episodes=4,
    hidden_dim=64,
    k_hops=1,
    epochs=4,
    device="cpu",
    verbose=False,
)


def validate_config(payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected a configuration object")
    allowed = set(DEFAULTS) | {
        "env_options",
        "adaptive_options",
        "redistribute_rewards",
        "lr",
        "gamma",
        "gae_lambda",
        "clip_ratio",
    }
    if set(payload) - allowed:
        raise ValueError("Unknown configuration fields")
    config = {**DEFAULTS, **payload}
    validate_environment(
        config["env_name"],
        config["topology"],
        config["num_agents"],
        config.get("env_options"),
    )
    if config["algorithm"] not in ALGORITHMS:
        raise ValueError("Unknown algorithm")
    if config["device"] not in ("cpu", "cuda", "auto"):
        raise ValueError("Unsupported device")
    for key, lo, hi in [
        ("total_episodes", 1, 100000),
        ("max_steps", 1, 10000),
        ("seed", 0, 2**31 - 1),
        ("hidden_dim", 8, 512),
        ("k_hops", 1, 5),
        ("epochs", 1, 20),
        ("eval_interval", 0, 100000),
        ("eval_episodes", 1, 100),
    ]:
        if type(config[key]) is not int or not lo <= config[key] <= hi:
            raise ValueError(f"Invalid {key}")
    for key in ("shock_step", "shock_end_step"):
        if config[key] is not None and (
            type(config[key]) is not int or config[key] < 1
        ):
            raise ValueError(f"{key} must be null or a positive episode")
    if (
        config["shock_end_step"] is not None
        and config["shock_step"] is not None
        and config["shock_end_step"] <= config["shock_step"]
    ):
        raise ValueError("Shock end must follow start")
    for key in (
        "shock_fraction",
        "reward_strength",
        "lr",
        "gamma",
        "gae_lambda",
        "clip_ratio",
    ):
        if key in config and (
            not isinstance(config[key], (float, int)) or not math.isfinite(config[key])
        ):
            raise ValueError(f"Invalid {key}")
    if config["selection_mode"] not in ("random", "hubs", "boundary", "none"):
        raise ValueError("Invalid selection mode")
    NonStationarityShockController(
        num_agents=config["num_agents"],
        shock_step=config["shock_step"],
        fraction=config["shock_fraction"],
        shock_regime=config["shock_regime"],
        reward_strength=config["reward_strength"],
        redistribute_rewards=config.get("redistribute_rewards", False),
    )
    for key in ("record_trajectory", "redistribute_rewards", "verbose"):
        if key in config and type(config[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key in ("lr", "clip_ratio"):
        if key in config and config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("gamma", "gae_lambda"):
        if key in config and not 0 <= config[key] <= 1:
            raise ValueError(f"{key} must be in [0,1]")
    opts = config.get("adaptive_options", {})
    if not isinstance(opts, dict) or set(opts) - {
        "reward_coef",
        "temporal_coef",
        "adaptive_weighting",
    }:
        raise ValueError("Invalid adaptive options")
    if "adaptive_weighting" in opts and type(opts["adaptive_weighting"]) is not bool:
        raise ValueError("adaptive_weighting must be boolean")
    for k in ("reward_coef", "temporal_coef"):
        if k in opts and (
            not isinstance(opts[k], (int, float))
            or not math.isfinite(opts[k])
            or opts[k] < 0
        ):
            raise ValueError(f"Invalid {k}")
    return config


class RunManager:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.process = None
        self.active = None
        self.lock = threading.RLock()

    def run_path(self, rid):
        if not rid or any(c not in "0123456789abcdef" for c in rid) or len(rid) != 32:
            raise ValueError("Invalid run ID")
        return self.directory / rid

    def status(self, rid):
        with self.lock:
            path = self.run_path(rid)
            state = json.loads((path / "status.json").read_text())
            if (
                rid == self.active
                and self.process is not None
                and self.process.poll() is not None
                and state["state"] == "running"
            ):
                state["state"] = (
                    "completed" if self.process.returncode == 0 else "failed"
                )
                state["returncode"] = self.process.returncode
                (path / "status.json").write_text(json.dumps(state))
            elif state["state"] == "running" and rid != self.active:
                state["state"] = "interrupted"
            return dict(state, id=rid)

    def start(self, payload):
        config = validate_config(payload)
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                raise ValueError("A training run is already active")
            if self.active is not None:
                self.status(self.active)
            rid = uuid.uuid4().hex
            path = self.run_path(rid)
            path.mkdir()
            (path / "request.json").write_text(json.dumps(config, indent=2))
            (path / "status.json").write_text(json.dumps(dict(state="running")))
            with (path / "worker.log").open("w") as log:
                self.process = subprocess.Popen(
                    [sys.executable, "-m", "src.demo.worker", str(path)],
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                )
            self.active = rid
            return self.status(rid)

    def cancel(self, rid):
        with self.lock:
            if rid != self.active or self.process is None:
                raise ValueError("Run is not active")
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
                (self.run_path(rid) / "status.json").write_text(
                    json.dumps(dict(state="cancelled"))
                )
            return self.status(rid)

    def events(self, rid, name, cursor):
        path = self.run_path(rid) / name
        if not path.exists():
            return dict(cursor=0, items=[])
        lines = path.read_text().splitlines()
        items = []
        end = cursor
        for line in lines[cursor : cursor + 1000]:
            try:
                items.append(json.loads(line))
                end += 1
            except json.JSONDecodeError:
                break
        return dict(cursor=end, items=items)


class Handler(BaseHTTPRequestHandler):
    def reply(self, value, status=200):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            u = urlparse(self.path)
            parts = u.path.strip("/").split("/")
            q = parse_qs(u.query)
            if u.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(Path(__file__).with_name("index.html").read_bytes())
                return
            if u.path == "/api/environments":
                return self.reply(
                    dict(
                        environments=environment_metadata(),
                        algorithms=ALGORITHMS,
                        defaults=DEFAULTS,
                        regimes=sorted(VALID_SHOCK_REGIMES),
                    )
                )
            if u.path == "/api/runs":
                return self.reply(
                    [
                        self.server.manager.status(p.name)
                        for p in sorted(self.server.manager.directory.iterdir())
                        if (p / "status.json").exists()
                    ]
                )
            if len(parts) >= 3 and parts[:2] == ["api", "runs"]:
                rid = parts[2]
                if len(parts) == 3:
                    return self.reply(self.server.manager.status(rid))
                if parts[3] in ("events", "steps"):
                    return self.reply(
                        self.server.manager.events(
                            rid,
                            parts[3] + ".jsonl",
                            max(0, int(q.get("cursor", ["0"])[0])),
                        )
                    )
                if (
                    parts[3] == "artifacts"
                    and len(parts) == 5
                    and parts[4]
                    in (
                        "metrics.json",
                        "model.pt",
                        "config.json",
                        "request.json",
                        "worker.log",
                        "learning_curve.png",
                    )
                ):
                    data = (self.server.manager.run_path(rid) / parts[4]).read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self.reply(dict(error="Not found"), 404)
        except (ValueError, FileNotFoundError) as e:
            self.reply(dict(error=str(e)), 400)

    def do_POST(self):
        try:
            # Block cross-origin browser launches; no remote API is exposed.
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                raise ValueError("Cross-origin request rejected")
            size = int(self.headers.get("Content-Length", "0"))
            if size > 65536:
                raise ValueError("Request too large")
            parts = urlparse(self.path).path.strip("/").split("/")
            payload = json.loads(self.rfile.read(size) or b"{}")
            if parts == ["api", "runs"]:
                return self.reply(self.server.manager.start(payload), 201)
            if (
                len(parts) == 4
                and parts[:2] == ["api", "runs"]
                and parts[3] == "cancel"
            ):
                return self.reply(self.server.manager.cancel(parts[2]))
            self.reply(dict(error="Not found"), 404)
        except (ValueError, TypeError) as e:
            self.reply(dict(error=str(e)), 400)

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--runs", default="results/research_demo")
    p.add_argument(
        "--detach",
        action="store_true",
        help="Run independently of the launching terminal",
    )
    args = p.parse_args()
    if args.detach:
        directory = Path(args.runs).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "server.log").open("a") as log:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "src.demo.server",
                    "--port",
                    str(args.port),
                    "--runs",
                    str(directory),
                ],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        (directory / "server.pid").write_text(str(child.pid))
        print(f"Started demo process {child.pid}; log: {directory / 'server.log'}")
        return
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.manager = RunManager(args.runs)
    print(f"Research demo: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        if server.manager.process is not None and server.manager.process.poll() is None:
            server.manager.cancel(server.manager.active)
        server.server_close()


if __name__ == "__main__":
    main()
