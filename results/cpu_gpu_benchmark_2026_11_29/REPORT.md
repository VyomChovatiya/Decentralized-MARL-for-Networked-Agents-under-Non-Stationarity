# CPU versus GPU benchmark

Two seeds per configuration, 10 training episodes, 50-step limit, four evaluation episodes every five training episodes. Main CPU sweep remained active.

| Algorithm | Agents | CPU seconds (mean) | GPU seconds (mean) | CPU/GPU speedup |
|---|---:|---:|---:|---:|
| networked_ppo | 10 | 0.91 | 1.89 | 0.48x |
| networked_ppo | 50 | 2.08 | 3.18 | 0.66x |
| bayesg_adaptive | 10 | 3.30 | 4.79 | 0.69x |
| bayesg_adaptive | 50 | 28.16 | 8.59 | 3.28x |
| independent_ppo | 10 | 4.43 | 10.03 | 0.44x |
| independent_ppo | 50 | 23.26 | 51.86 | 0.45x |
