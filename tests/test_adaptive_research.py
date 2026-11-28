import copy
import json
import time
import numpy as np
import pytest
import torch
from src.experiments.shock_protocol import NonStationarityShockController
from src.algorithms.bayesg import BayesGTrainer
from src.algorithms.adaptive_bayesg import AdaptiveBayesGTrainer
from src.experiments.run_experiment import run_single_experiment, _evaluate_greedy
from src.environments.cognac_wrapper import make_networked_env
from src.demo.server import RunManager, validate_config


def test_transfer_conservation_and_timing():
    ctrl = NonStationarityShockController(
        num_agents=6,
        fraction=0.5,
        shock_step=2,
        shock_end_step=4,
        shock_regime="reward_redistribution",
    )
    rewards = {f"agent_{i}": float(i - 3) for i in range(6)}
    for ep in (1, 2, 3, 4):
        learning, delta = ctrl.apply_shock_rewards(ep, rewards)
        assert sum(delta.values()) == pytest.approx(0, abs=1e-12)
        assert sum(learning.values()) == pytest.approx(sum(rewards.values()))
        for a in rewards:
            if a not in ctrl.shocked_agents:
                assert learning[a] == rewards[a]
        if ep in (1, 4):
            assert learning == rewards
    ctrl.on_episode_start(2)
    assert not ctrl.has_compromised_agents
    assert ctrl.apply_shock_actions(2, {a: 0 for a in rewards}) == {
        a: 0 for a in rewards
    }
    assert ctrl.apply_shock_rewards(2, {a: 1.0 for a in rewards})[1] == {
        a: 0.0 for a in rewards
    }
    assert rewards == {f"agent_{i}": float(i - 3) for i in range(6)}


def test_transfer_validation_and_composition():
    for fraction in (-0.1, 1.1, 0.01, 0.1):
        with pytest.raises(ValueError):
            NonStationarityShockController(
                num_agents=10, fraction=fraction, shock_regime="reward_redistribution"
            )
    c = NonStationarityShockController(
        num_agents=10, fraction=0.25, shock_regime="reward_redistribution"
    )
    assert len(c.shocked_nodes) == 3
    c = NonStationarityShockController(
        num_agents=10, fraction=0, shock_regime="reward_redistribution"
    )
    assert not c.check_and_update(999)
    c = NonStationarityShockController(
        num_agents=6,
        fraction=0.5,
        shock_step=1,
        shock_regime="stealthy_action",
        redistribute_rewards=True,
    )
    c.on_episode_start(1)
    assert c.has_compromised_agents
    assert sum(
        c.apply_shock_rewards(1, {f"agent_{i}": float(i) for i in range(6)})[1].values()
    ) == pytest.approx(0)


@pytest.mark.parametrize("kind", ["pure_elbo", "temporal_bayesg", "adaptive"])
def test_rollout_likelihood_replay(kind):
    torch.manual_seed(8)
    torch.set_num_threads(1)
    trainer = (
        AdaptiveBayesGTrainer(3, act_dim=2, gnn_dim=16, epochs=1)
        if kind == "adaptive"
        else BayesGTrainer(3, 2, gnn_dim=16, mode=kind, epochs=1)
    )
    n = 4
    adj = torch.ones(n, n)
    trainer.reset_episode(n)
    previous = None
    for t in range(3):
        obs = torch.randn(n, 3)
        out = trainer.select_action(obs, adj, prev_action=previous)
        trainer.store_transition(
            obs,
            out[0],
            out[1],
            np.arange(n, dtype=float),
            t == 2,
            out[2],
            adj=adj,
            prev_action=previous,
            agent_mask=torch.ones(n),
        )
        previous = out[0]
        if kind == "adaptive":
            trainer.observe_outcome(previous, np.arange(n, dtype=float))
        else:
            trainer.observe_executed_actions(previous)
    obs = torch.stack(trainer.buffer.obs)
    if kind == "pure_elbo":
        _, _, p = trainer.bayes_ego.forward_with_probs(obs, adj)
    else:
        _, _, _, p = trainer.bayes_ego.forward_sequence(
            obs,
            adj,
            prev_actions_seq=torch.stack(trainer.buffer.prev_actions),
            surprise_seq=torch.stack(trainer.buffer.surprise_emas),
        )
    eye = torch.eye(n)
    mask = p * (1 - eye) + eye
    emb = trainer.gnn(obs, adj, edge_mask=mask)
    lp, _ = trainer.actor.evaluate_actions(
        emb.reshape(-1, 16), torch.stack(trainer.buffer.actions).reshape(-1)
    )
    ratio = (lp - torch.stack(trainer.buffer.log_probs).reshape(-1)).exp()
    torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-5, rtol=1e-5)
    result = trainer.update(adj)
    assert all(np.isfinite(v) for v in result.values())


def test_one_step_prediction_and_causal_state():
    torch.set_num_threads(1)
    t = AdaptiveBayesGTrainer(3, act_dim=2, gnn_dim=16, epochs=1)
    t.reset_episode(4)
    obs = torch.randn(4, 3)
    adj = torch.ones(4, 4)
    out = t.select_action(obs, adj)
    assert torch.all(t.change == 0)
    t.store_transition(
        obs, out[0], out[1], np.ones(4), True, out[2], adj=adj, agent_mask=torch.ones(4)
    )
    before = [p.detach().clone() for p in t.bayes_ego.action_pred_head.parameters()]
    t.observe_outcome(out[0], np.ones(4) * 20)
    assert t.change.max() > 0
    result = t.update(adj)
    assert result["pred_loss"] > 0 and result["reward_pred_loss"] > 0
    assert any(
        not torch.equal(a, b)
        for a, b in zip(before, t.bayes_ego.action_pred_head.parameters())
    )
    calibration = copy.deepcopy(t.calibration)
    t.reset_episode(4)
    assert torch.all(t.change == 0)
    np.testing.assert_array_equal(calibration["mean"], t.calibration["mean"])


def test_evaluation_does_not_change_training_state():
    torch.set_num_threads(1)
    env = make_networked_env(num_agents=4, max_steps=2)
    trainer = AdaptiveBayesGTrainer(3, act_dim=2, gnn_dim=16, epochs=1)
    trainer.reset_episode(4)
    c = NonStationarityShockController(
        num_agents=4, fraction=0.5, shock_step=1, behavior="random"
    )
    c.on_episode_start(1)
    state = copy.deepcopy(c.rng.bit_generator.state)
    snap = trainer.get_temporal_state()
    _evaluate_greedy(env, trainer, c, 1, torch.ones(4, 4), 2, 42, "cpu")
    assert c.rng.bit_generator.state == state
    torch.testing.assert_close(snap["reward"], trainer.previous_reward)
    np.testing.assert_array_equal(
        snap["calibration"]["mean"], trainer.calibration["mean"]
    )


def test_runner_reward_accounting(tmp_path):
    torch.set_num_threads(1)
    m = run_single_experiment(
        num_agents=4,
        max_steps=2,
        total_episodes=3,
        hidden_dim=16,
        epochs=1,
        shock_step=2,
        shock_fraction=0.5,
        shock_regime="reward_redistribution",
        algorithm="bayesg_adaptive",
        output_dir=str(tmp_path),
        record_trajectory=True,
        verbose=False,
        device="cpu",
    )
    for ep in m["reward_history"]:
        assert sum(ep["native"]) == pytest.approx(sum(ep["learning"]), abs=1e-5)
        assert ep["conservation_error"] < 1e-10
    assert m["step_frames"] and (tmp_path / "model.pt").exists()
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 3


def test_demo_launch_replay_and_validation(tmp_path):
    with pytest.raises(ValueError):
        validate_config({"env_name": "invalid"})
    with pytest.raises(ValueError):
        validate_config({"output_dir": "/tmp/evil"})
    manager = RunManager(tmp_path)
    r = manager.start(
        dict(
            total_episodes=2,
            max_steps=2,
            hidden_dim=16,
            epochs=1,
            num_agents=4,
            shock_fraction=0.5,
            shock_step=1,
        )
    )
    deadline = time.time() + 45
    while manager.process.poll() is None and time.time() < deadline:
        time.sleep(0.1)
    assert manager.status(r["id"])["state"] == "completed", (
        manager.run_path(r["id"]) / "worker.log"
    ).read_text()
    events = manager.events(r["id"], "events.jsonl", 0)
    assert len(events["items"]) == 2
    assert manager.events(r["id"], "events.jsonl", events["cursor"])["items"] == []
    r = manager.start(dict(total_episodes=10000))
    with pytest.raises(ValueError):
        manager.start({})
    assert manager.cancel(r["id"])["state"] == "cancelled"


def test_http_metadata_and_rejected_input(tmp_path):
    import threading
    from http.server import ThreadingHTTPServer
    from urllib.request import urlopen, Request
    from urllib.error import HTTPError
    from src.demo.server import Handler

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.manager = RunManager(tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/api/environments") as r:
            assert len(json.load(r)["environments"]) == 6
        with urlopen(base) as r:
            assert b"Networked MARL research lab" in r.read()
        request = Request(
            base + "/api/runs",
            data=b'{"env_name":"nope"}',
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(HTTPError) as error:
            urlopen(request)
        assert error.value.code == 400
        request = Request(
            base + "/api/runs",
            data=b"{}",
            headers={"Origin": "https://external.example"},
        )
        with pytest.raises(HTTPError) as error:
            urlopen(request)
        assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize(
    "name",
    [
        "consensus",
        "cognac_sysadmin",
        "cognac_consensus",
        "cognac_firefighting",
        "cognac_firefighting_grid",
        "cognac_flow",
    ],
)
def test_adaptive_all_environment_adapters(name):
    from src.environments.cognac_wrapper import COGNAC_AVAILABLE

    if name.startswith("cognac") and not COGNAC_AVAILABLE:
        pytest.skip("cognac not installed")
    torch.set_num_threads(1)
    result = run_single_experiment(
        env_name=name,
        num_agents=6,
        max_steps=2,
        total_episodes=2,
        algorithm="bayesg_adaptive",
        hidden_dim=16,
        epochs=1,
        shock_step=1,
        shock_fraction=0.5,
        shock_regime="reward_redistribution",
        eval_interval=1,
        eval_episodes=2,
        verbose=False,
        device="cpu",
    )
    assert all(np.isfinite(result["eval_returns"]))


def test_evaluation_cadence_preserves_training_trajectory():
    torch.set_num_threads(1)
    config = dict(
        algorithm="bayesg_adaptive",
        num_agents=4,
        total_episodes=3,
        max_steps=3,
        hidden_dim=16,
        epochs=1,
        shock_step=2,
        shock_fraction=0.5,
        shock_behavior="random",
        device="cpu",
        verbose=False,
        seed=73,
    )
    without = run_single_experiment(**config, eval_interval=0)
    with_eval = run_single_experiment(**config, eval_interval=1, eval_episodes=2)
    np.testing.assert_array_equal(without["returns"], with_eval["returns"])
    assert without["loss_history"] == with_eval["loss_history"]
