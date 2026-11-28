# Test run results

Status: PASS
Started (Asia/Kolkata): 2026-10-23T01:52:15.318514+05:30
Git commit: 8bad81cba0088eae29f3cc3830872248acad4a45
Wall time: 3.35 seconds
Process exit code: 0

Tests: 19; passed: 19; failures: 0; errors: 0; skipped: 0

## Command

```bash
/run/media/goldfinger/DevDrive/Projects/RL/.venv/bin/python -m pytest -vv -rA --durations=10 --color=no --junitxml=/run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/results/test_runs/2026-10-22T20-22-15Z/junit.xml --basetemp=/tmp/marl_pytest_2026-10-22T20-22-15Z
```

## Scope and environment

Working directory: /run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity
Interpreter: /run/media/goldfinger/DevDrive/Projects/RL/.venv/bin/python
Python: 3.11.16
Imported source: /run/media/goldfinger/DevDrive/Projects/RL_Team/Decentralized-MARL-for-Networked-Agents-under-Non-Stationarity/src/__init__.py

The interpreter was reused from the neighboring RL project. Source imports resolve to this checkout. No application source or tests were changed. This run executes the existing tests, including updates for all three trainers; it does not execute the long benchmark experiment suite.

## Saved artifacts

- pytest_output.txt: full combined output, warnings, and per-test results.
- junit.xml: machine-readable pytest report.
- run_summary.json: test outcomes, timestamps, dependency versions, revision, and source hashes.

## Dependency versions

- torch: 2.14.0
- numpy: 2.4.6
- scipy: 1.17.1
- networkx: 3.6.1
- pytest: 9.1.1
- gymnasium: 1.3.0
- pettingzoo: 1.27.0
- pyyaml: 6.0.3
- matplotlib: 3.11.2
- seaborn: 0.13.2
- tensorboard: 2.21.0
- tqdm: 4.70.1

## Per-test results

| Test | Outcome | Seconds |
|---|---|---:|
| tests.test_env::test_env_reset_and_step | passed | 0.0030 |
| tests.test_graphs::test_graph_generation[5-ring] | passed | 0.0010 |
| tests.test_graphs::test_graph_generation[5-grid] | passed | 0.0010 |
| tests.test_graphs::test_graph_generation[5-erdos_renyi] | passed | 0.0000 |
| tests.test_graphs::test_graph_generation[5-scale_free] | passed | 0.0010 |
| tests.test_graphs::test_graph_generation[10-ring] | passed | 0.0000 |
| tests.test_graphs::test_graph_generation[10-grid] | passed | 0.0000 |
| tests.test_graphs::test_graph_generation[10-erdos_renyi] | passed | 0.0000 |
| tests.test_graphs::test_graph_generation[10-scale_free] | passed | 0.0000 |
| tests.test_graphs::test_graph_generation[20-ring] | passed | 0.0000 |
| tests.test_graphs::test_graph_generation[20-grid] | passed | 0.0000 |
| tests.test_graphs::test_graph_generation[20-erdos_renyi] | passed | 0.0000 |
| tests.test_graphs::test_graph_generation[20-scale_free] | passed | 0.0000 |
| tests.test_graphs::test_adjacency_normalization | passed | 0.0010 |
| tests.test_graphs::test_metrics_computation | passed | 0.0040 |
| tests.test_models::test_actor_critic_shapes | passed | 0.0220 |
| tests.test_models::test_gnn_message_passing | passed | 0.0020 |
| tests.test_models::test_bayes_ego_inference | passed | 0.0020 |
| tests.test_models::test_all_three_trainers_update | passed | 0.8630 |
