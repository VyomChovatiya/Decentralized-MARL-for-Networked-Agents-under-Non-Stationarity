"""Compare complete consensus training runs on CPU and CUDA."""
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from src.experiments.run_experiment import run_single_experiment


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable')
    output = ROOT / 'results/cpu_gpu_benchmark_2026_11_29'
    output.mkdir(parents=True, exist_ok=True)
    records = []
    # Exclude first-time CUDA initialization from measured runs.
    for device in ['cpu', 'cuda']:
        run_single_experiment(algorithm='networked_ppo', num_agents=10,
                              total_episodes=1, max_steps=2, device=device,
                              verbose=False, shock_step=None)
    for algorithm in ['networked_ppo', 'bayesg_adaptive', 'independent_ppo']:
        for agents in [10, 50]:
            for repetition, seed in enumerate([69, 67]):
                devices = ['cpu', 'cuda'] if repetition == 0 else ['cuda', 'cpu']
                for device in devices:
                    random.seed(seed)
                    config = dict(env_name='consensus', topology='ring', algorithm=algorithm,
                                  num_agents=agents, total_episodes=10, max_steps=50,
                                  seed=seed, device=device, verbose=False, hidden_dim=64,
                                  epochs=4, shock_step=5, shock_fraction=0.3,
                                  shock_regime='reward_redistribution', reward_strength=1.0,
                                  eval_interval=5, eval_episodes=4)
                    if device == 'cuda':
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    metrics = run_single_experiment(**config)
                    if device == 'cuda':
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    record = dict(**config, seconds=elapsed,
                                  training_steps=sum(metrics['episode_lengths']),
                                  peak_vram_mb=metrics['peak_vram_mb'])
                    records.append(record)
                    (output / 'measurements.json').write_text(json.dumps(dict(
                        gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                        notes='Main eight-worker CPU sweep remained active. Single benchmark worker; one Torch CPU thread. Includes environment, learning and evaluation. Excludes disk artifact writes. Device-dependent trajectories can have different episode lengths.',
                        runs=records), indent=2))
                    print(f'{algorithm} N={agents} seed={seed} {device}: {elapsed:.2f}s, {record["training_steps"]} training steps', flush=True)
    lines = ['# CPU versus GPU benchmark', '',
             'Two seeds per configuration, 10 training episodes, 50-step limit, four evaluation episodes every five training episodes. Main CPU sweep remained active.', '',
             '| Algorithm | Agents | CPU seconds (mean) | GPU seconds (mean) | CPU/GPU speedup |',
             '|---|---:|---:|---:|---:|']
    for algorithm in ['networked_ppo', 'bayesg_adaptive', 'independent_ppo']:
        for agents in [10, 50]:
            means = {device: statistics.mean(r['seconds'] for r in records if
                     r['algorithm'] == algorithm and r['num_agents'] == agents and r['device'] == device)
                     for device in ['cpu', 'cuda']}
            lines.append(f'| {algorithm} | {agents} | {means["cpu"]:.2f} | {means["cuda"]:.2f} | {means["cpu"]/means["cuda"]:.2f}x |')
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
