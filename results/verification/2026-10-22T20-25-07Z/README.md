# Saved-output verification

Started (Asia/Kolkata): 2026-10-23T01:55:07.451861+05:30
Suite exit code: 0
Fresh benchmark duration: 39.52 seconds

The original priority suite was executed on CPU from the current checkout. Its relative output paths were isolated under this verification directory; existing benchmark artifacts were not overwritten. The suite uses seed 42 and its source-defined hyperparameters.

## Fresh training compared with saved results

| Saved result | Return arrays identical | Scalar metrics differing | Maximum per-episode return difference |
|---|---|---:|---:|
| priority2_no_shock/bayesg/metrics.json | False | 4 | 63.879999999999995 |
| priority2_no_shock/ippo/metrics.json | False | 3 | 77.4 |
| priority2_no_shock/networked_ppo/metrics.json | False | 3 | 62.33500000000001 |
| priority3_hub_vs_periphery/bayesg_boundary_shock/metrics.json | False | 5 | 48.829629629629615 |
| priority3_hub_vs_periphery/bayesg_hub_shock/metrics.json | False | 6 | 41.38024691358024 |
| priority3_hub_vs_periphery/netppo_boundary_shock/metrics.json | False | 5 | 52.41975308641974 |
| priority3_hub_vs_periphery/netppo_hub_shock/metrics.json | False | 6 | 64.9654320987654 |
| priority3_random_shock/bayesg/metrics.json | False | 7 | 63.879999999999995 |
| priority3_random_shock/ippo/metrics.json | False | 6 | 77.4 |
| priority3_random_shock/networked_ppo/metrics.json | False | 6 | 68.75510204081635 |

## Internal consistency

- Saved summary/individual pairs matching: 10/10.
- Saved main-run metrics matching current metric calculations: 10/10.
- Fresh-run metrics matching current metric calculations: 10/10.

## Legacy run_latest artifact

Current metric differences: `{"adaptation_latency": {"saved": 9, "recomputed": 11}}`.
Missing metadata: algorithm, topology, num_agents, comm_costs.
This file cannot be assigned confidently to an algorithm from its saved metadata. Communication cost cannot be independently checked because per-episode communication costs were not saved.

## Interpretation

Passing pytest checks software behavior covered by the tests. Benchmark correspondence requires separate comparison of saved training data, summaries, and plots. Fresh reproduction results are listed above; differences do not by themselves identify a code bug.

comparison.json contains exact values and environment details. benchmark_output.txt contains the full fresh-suite output. Fresh JSON and plots are inside results/ in this verification directory.

## Practical conclusion

Saved main summaries and metric calculations agree internally, but none of the ten fresh training return arrays reproduces the corresponding saved array in this environment. The cause is not established; original software/hardware/configuration provenance is incomplete.

All 44 numeric entries checked in the three README tables agree with the original saved JSON after rounding.

## Mean return comparison

| Scenario | Algorithm | Saved | Fresh |
|---|---|---:|---:|
| No shock | ippo | -5.6136 | -10.0586 |
| No shock | networked_ppo | 1.0991 | 3.5432 |
| No shock | bayesg | 5.5710 | 0.5819 |
| Ring shock | ippo | -3.5246 | -8.3912 |
| Ring shock | networked_ppo | -4.8255 | -2.0682 |
| Ring shock | bayesg | 5.0766 | -0.5569 |
| Hub/periphery | NetPPO (Hub Shock) | -11.7358 | -6.6032 |
| Hub/periphery | NetPPO (Boundary Shock) | -6.7527 | -6.4808 |
| Hub/periphery | BayesG (Hub Shock) | 0.3298 | 1.6729 |
| Hub/periphery | BayesG (Boundary Shock) | 4.3232 | 5.9142 |

## Plot correspondence

Fourteen main plots were regenerated from the ORIGINAL saved JSON into regenerated_from_saved_data/. All 14 PNGs differ at pixel level; four also differ slightly in dimensions. A visual review of the no-shock comparison and edge-pruning figure found the same curve/mask patterns with layout/rendering differences. Pixel differences alone are not treated as a data discrepancy. plot_checks.json contains dimensions and numeric image differences. Fresh TRAINING plots are separately stored under results/.

## Presentation wording to correct

- The README claims greater than 50% reductions in both instability and shock drop for hub/periphery experiments. The original saved instability reductions are about 49.18% for hubs and 48.86% for periphery. Shock-drop reductions are about 57.47% and 72.11%, respectively.
- The instability metric is standard deviation, and recovery uses an 85% positive pre-shock threshold with four-episode smoothing. The existing shock indexing issue remains; this verification did not alter metric code.
- Soft edge weights are a communication proxy, not measured bandwidth savings.
- The no-shock mean-return ranking changes between the saved run and this fresh run. A claim that BayesG always outperforms Networked-PPO is not supported by these two runs.

## Reproduction limits

The suite completed successfully with seed 42 on CPU. The exact original dependency versions, device behavior, resolved configs, and source revision were not embedded in the original benchmark JSON, so the numerical differences cannot be attributed confidently to a particular cause. The fresh environment and source hashes are saved in comparison.json. The existing 19 passing unit tests do not establish reproduction of training curves.

Original benchmark artifacts were preserved. The reproduction harness is saved as reproduce.py.
