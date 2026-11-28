# Adaptive BayesG research notes

## Status and reproduction

`bayesg_adaptive` is experimental. It is not a faithful implementation of the original BayesG algorithm, and its inclusion does not establish superior performance. Existing README benchmark tables describe the historical implementation and must not be used as results for the corrected algorithms.

Start the local application from the repository root:

```bash
.venv/bin/python -m src.demo.server
```

Add `--detach` to keep the server running after the launching terminal exits; its PID and log are written to `results/research_demo/server.pid` and `server.log`. The foreground command can be stopped with Ctrl-C.

Open http://127.0.0.1:8765. Select an environment, topology, algorithm, shock and seed, then start training. One worker runs at a time. Cancel preserves partial episode events and step traces. Saved completed runs can be replayed without retraining. A stopped server marks previously running jobs as interrupted on restart. The server binds only to loopback and rejects cross-origin launch requests.

Run the supplied configuration:

```bash
.venv/bin/python -m src.experiments.run_experiment --config configs/adaptive_reward.yaml --record_trajectory --output_dir results/adaptive_example
.venv/bin/python -m src.experiments.run_adaptive_suite --workers 4
```

The suite uses seeds 42–46, two environments (consensus and COGNAC SysAdmin when installed), ring and scale-free topologies, four regimes, four main algorithms and three ablations. Defaults are 100 training episodes, horizon 30, 10 agents, shock at episode 50, transient end at 75, and held-out evaluation every 10 episodes. Each checkpoint evaluates four held-out episodes. Missing COGNAC is explicitly recorded in the manifest, never silently replaced by toy consensus. Completed jobs can be resumed; use a fresh output directory when code/configuration changes.

## 1. Correct PPO computation before changing the objective

**Problem:** learned communication masks were sampled during rollout, but PPO evaluated actions with posterior means during updates. The ratio could differ from one even before parameter updates.

**Change:** corrected pure-ELBO, temporal and adaptive PPO variants use soft posterior weights for action collection, updates and bootstrapping. Tests reconstruct rollout histories and verify unchanged-parameter likelihood ratios equal one. `bayesg_legacy` retains the historical stochastic path.

**Why:** removes a confound from comparisons and provides a coherent deterministic graph-conditioned policy. This is a soft-mask approximation, not the stochastic latent-graph expectation in the [corrected BayesG paper](https://arxiv.org/html/2509.16606v5).

**Other fixes:** executed actions are stored directly, including final transitions. Evaluation clones environment, controller and learner, starts every evaluation episode from the same saved learner state, and preserves training random generators. Thus evaluation frequency does not consume training shock randomness or leak test trajectories into training history.

## 2. Reward-only zero-sum redistribution

For the selected set S:

```
delta_i = alpha * (native_reward_i - mean(native_reward_j for j in S))
learning_reward_i = native_reward_i + delta_i
```

Outside S, delta is zero. Transfers sum to zero up to floating-point precision; the last selected transfer absorbs rounding residual. Strength defaults to 1.0. Selection uses `floor(N*fraction + 0.5)`; a nonzero selection must contain at least two agents. Fraction zero disables the shock. The start is inclusive and the end is exclusive, using one-based episodes.

**Why:** changes relative incentives without changing the sum of the instantaneous reward vector. It is not a zero-sum game: the native environment remains cooperative. Equal rewards produce zero transfers, which is an important control rather than an error. The transfer has no guaranteed effect on an optimal policy, especially when local rewards are identical or aligned.

**Isolation:** reward-only selection does not change observations, actions, termination, success metrics or PPO eligibility. `redistribute_rewards: true` explicitly composes transfers with an existing corruption regime; corruption controls whether overridden actions are excluded from training, independently of reward selection.

**Evidence:** conservation, equal-reward, boundary/timing, composition and runner accounting tests. Native reward, transfer and learning reward are retained per agent. Raw task reward evaluates task performance; transformed rewards train the learner. Total step reward conservation does not imply equal episode returns across different learned trajectories or episode lengths.

## 3. Adaptive objective

The minimized objective is:

```
L = PPO + cv * value_loss - cH * policy_entropy
  + beta * mean(KL(q_t || Bernoulli(p0)))
  + lambda * mean((1 - d_edge,t) * KL(q_t || stopgrad(q_(t-1))))
  + eta_a * action_cross_entropy
  + eta_r * reward_Huber_loss
```

Defaults: p0=0.85, beta=0.08, lambda=0.05, eta_a=eta_r=0.5. Actor/value/entropy defaults follow the existing PPO trainer. Self loops and nonphysical edges are excluded from graph penalties. Temporal comparisons start at the second step and require the edge at both steps. The GRU resets at episode boundaries; calibration persists across training episodes.

The GRU receives local observation, previous normalized received reward, executed-action fingerprint and previous executed action. Predictors use the local history; the reward predictor also receives the executed action. Predictions are made before observing their target outcome. Action loss is cross-entropy; reward loss is Huber on received rewards normalized using lagged per-agent reward statistics.

For each agent and each error channel, lagged exponentially weighted mean/variance give a standardized residual z. The causal change score is:

```
d_i = 1 - exp(-max(0, z_action,i, z_reward,i))
d_edge(i,j) = max(d_i, d_j)
```

Decay is 0.99, the denominator floor is 1e-6, initial mean is zero and variance is one. Statistics are per agent; no population reward statistics enter the learner. Scores are detached, computed after an executed outcome, and first used at the next decision. Sender scores and histories are only used for physical-neighbor inference. Ground-truth shock timing, selection and native-versus-learning reward labels are not model features.

**Why each term exists:** policy advantage gives task utility; prior KL discourages unbounded graph specialization; temporal KL stabilizes beliefs in predictable periods; change weighting relaxes inertia after shifts; action prediction detects behavioral change; reward prediction detects reward shifts before behavior necessarily changes. Surprise is a context feature, not a direct edge-removal penalty. This avoids equating novelty with harmfulness.

**Ablations:** `reward_coef: 0` disables the reward prediction term and reward-error change channel (reward history remains available); `adaptive_weighting: false` keeps constant temporal regularization; `temporal_coef: 0` removes temporal regularization. All options live under `algorithm.adaptive_options` in YAML.

**Limitations:** a shared policy can average conflicting individual incentives. Predictive error also responds to ordinary randomness, and its calibration can be imperfect. The temporal term cannot operate within a one-step episode, though both prediction heads still train. Neighbor information assumes the existing project's local message exchange. No theorem guarantees robustness or superiority.

## 4. Environment registry and research application

The registry describes observation/action dimensions, allowable environment options, required topology, task metric and node-state semantics. Existing environments are retained; no new simulator is introduced. Firefighting requires its physical path/grid topology. Missing optional dependencies are reported before launch. Raw encoded observations remain visible in the agent table, with the environment's interpretation shown in the controls.

API:

- `GET /api/environments`: environment capabilities, algorithms and defaults.
- `POST /api/runs`: validated flat runner configuration; returns a run ID.
- `GET /api/runs` and `GET /api/runs/{id}`: saved runs and status.
- `GET /api/runs/{id}/events?cursor=N`: incremental episode events.
- `GET /api/runs/{id}/steps?cursor=N`: incremental recorded step frames.
- `POST /api/runs/{id}/cancel`: terminate the active worker.
- `GET /api/runs/{id}/artifacts/{name}`: allowlisted configuration, metrics, model, log and plot artifacts.

No shell commands are accepted from the UI. Each run writes a resolved configuration, per-episode events, sampled step traces, final metrics, model weights and code provenance including dirty status. Step recordings cover the first/final episodes, every tenth episode, shock onset ±1 and recovery ±1. The old episode-summary visualization is retained for compatibility; it is distinct from the new actual step replay.

**Why:** makes experiments inspectable without tying algorithms to one simulator, and exposes both incentives and communication decisions rather than only an aggregate reward curve.

## 5. Evidence and interpretation

Tests cover corrected likelihood replay, one-step predictor updates, causal state/reset behavior, evaluation isolation, reward accounting and demo launch/cancel/replay. Existing adapter integration tests exercise every installed COGNAC environment.

`results/adaptive_suite/REPORT.md` and `paired_summary.json` summarize matched-seed differences in held-out native task returns. The paired JSON also includes trapezoidal area over observed post-shock evaluation checkpoints, the existing sustained-recovery latency, and communication cost. Lower latency/cost is preferable; higher native return/area is preferable. Each run also includes full training/evaluation returns, learning rewards and losses. Soft communication cost is an edge-retention index, not measured bandwidth savings: soft-mask inference still exchanges physical-neighbor features. Positive paired differences favor adaptive. Bootstrap intervals resample paired seeds, not individual transitions. Five seeds and short training are preliminary evidence, and comparisons across many settings require caution about multiple comparisons. Existing adaptation latency remains the repository's sustained-recovery metric; compare only within the same environment/reward scale.

Do not promote the new variant based on reward redistribution alone or on in-sample return. Require consistent held-out task performance, improved post-shock behavior and acceptable no-shock performance across the specified settings. Negative and inconclusive results are retained.

## Current measured outcome

The initial complete matrix contains **560 runs** (100 episodes each), covering both environments, both topologies, all four conditions, seven variants and five matched seeds. The automated suite has **72 passing tests**; the browser was also used to load the reward-shock replay and launch a completed firefighting-grid run.

Against corrected Temporal BayesG, 14 of 16 scenario bootstrap confidence intervals for the held-out native-return difference include zero. The COGNAC SysAdmin ring/no-shock interval favors adaptive; the consensus scale-free/no-shock interval favors Temporal. These are descriptive intervals across multiple comparisons, not evidence of broad superiority. In particular, the consensus ring reward-shock mean difference is +2.430 with interval [-1.249, +7.169], so the positive mean does not establish a reliable improvement.

**Decision:** retain `bayesg_adaptive` as an experimental option. Do not replace the established baselines or claim best performance. A next research iteration should investigate the scale-free regression and use independent validation seeds for any tuning; the current held-out results must remain unchanged.
