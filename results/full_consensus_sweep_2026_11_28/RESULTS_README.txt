FULL CONSENSUS SWEEP — RESULTS REFERENCE

Total: 63,700 independent configurations.
Environment: built-in consensus.
Topologies: ring, grid, erdos_renyi, scale_free, watts_strogatz, sbm, regular.
Algorithms: ippo, networked_ppo, bayesg_temporal, bayesg_adaptive,
  bayesg_pure_elbo, bayesg_heuristic, bayesg_legacy, gat_ppo, median_gnn,
  trimmed_mean_gnn, gib_ppo, independent_ppo, gossip_ppo.
Agent counts: 10, 20, 30, 40, 50. Seeds: 69, 67, 420, 42, 50.
Training: 100 episodes, maximum 50 steps each (native early termination retained).
Shocks: reward_redistribution, sensor_spoofing, stealthy_action, transient,
  migrating, contagious, topology_churn.
Selections: random, hubs, boundary, none. Synonym aliases are not duplicated.
Default shock fraction: 0.3; onset: episode 50; transient end: episode 85;
  reward strength: 1.0; corruption behavior: adversarial.
none disables agent shocks, but does not disable topology churn.
Held-out evaluation: every 10 training episodes, four evaluation episodes.
CPU: eight workers, one Torch compute thread each.

FILES
manifest.json: fixed settings and source hash.
jobs.jsonl: all requested jobs and their individual configuration hashes.
progress.json: current state, completed/failed counts, active jobs.
progress.jsonl: append-only job completion/failure events.
summary.csv: aggregate per-attempt scores (use latest row per key on retry).
sweep.log: coordinator output.
source/: frozen Python source, package inventory, Git revision context.
runs/consensus/<topology>/agents_<N>/<algorithm>/<regime>/<selection>/seed_<seed>/:
  config.json, metrics.json, model.pt, learning_curve.png, events.jsonl,
  worker.log, job.json. job.json state=completed confirms successful completion.
  Step-level recording is disabled for this large sweep.

COMMANDS (from project root)
.venv/bin/python -m src.experiments.run_full_sweep --status
.venv/bin/python -m src.experiments.run_full_sweep --detach --workers 8
The second command starts/resumes: completed jobs are skipped, failed or
interrupted jobs rerun from the beginning using the frozen source.
See project commands.txt section 19 for logs and graceful pause instructions.
Keep the machine on and awake. This does not automatically resume after reboot.

Research interpretation: incomplete results are provisional. Compare matched
seeds only after all required conditions finish; do not infer improvement from
the order in which jobs complete. Models are saved; this script resumes jobs,
not partially trained checkpoints. Pauses after 20 failures per invocation or
when less than 5 GiB disk space remains.
