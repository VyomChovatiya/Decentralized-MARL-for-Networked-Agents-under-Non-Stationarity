# Adaptive BayesG: matched-seed results

Score: mean held-out native task return at post-shock evaluation checkpoints. Positive paired differences favor adaptive. Bootstrap intervals use paired seeds; five seeds remain limited evidence.

All **560 runs** completed. Compared with corrected Temporal BayesG, **14 of 16** scenario confidence intervals include zero; one favors adaptive and one favors Temporal. This does not demonstrate consistent superiority. The new variant remains experimental. Intervals are descriptive and unadjusted for multiple comparisons.

![Paired comparisons](comparison_summary.png)

| Environment | Topology | Regime | Comparison | Mean difference [95% CI] |
|---|---|---|---|---|
| cognac_sysadmin | ring | action | adaptive - fixed_temporal_weight | 0.051 [0.007, 0.111] |
| cognac_sysadmin | ring | action | adaptive - ippo | -0.006 [-0.050, 0.035] |
| cognac_sysadmin | ring | action | adaptive - networked_ppo | 0.001 [-0.049, 0.043] |
| cognac_sysadmin | ring | action | adaptive - no_reward_prediction | -0.013 [-0.069, 0.031] |
| cognac_sysadmin | ring | action | adaptive - no_temporal_regularization | -0.031 [-0.073, 0.011] |
| cognac_sysadmin | ring | action | adaptive - temporal | -0.000 [-0.013, 0.014] |
| cognac_sysadmin | ring | none | adaptive - fixed_temporal_weight | 0.034 [0.008, 0.060] |
| cognac_sysadmin | ring | none | adaptive - ippo | 0.084 [0.024, 0.139] |
| cognac_sysadmin | ring | none | adaptive - networked_ppo | 0.026 [-0.007, 0.060] |
| cognac_sysadmin | ring | none | adaptive - no_reward_prediction | 0.034 [0.000, 0.068] |
| cognac_sysadmin | ring | none | adaptive - no_temporal_regularization | 0.042 [0.009, 0.067] |
| cognac_sysadmin | ring | none | adaptive - temporal | 0.051 [0.017, 0.089] |
| cognac_sysadmin | ring | reward | adaptive - fixed_temporal_weight | 0.031 [-0.000, 0.059] |
| cognac_sysadmin | ring | reward | adaptive - ippo | 0.020 [-0.019, 0.071] |
| cognac_sysadmin | ring | reward | adaptive - networked_ppo | 0.028 [-0.021, 0.078] |
| cognac_sysadmin | ring | reward | adaptive - no_reward_prediction | 0.068 [-0.006, 0.162] |
| cognac_sysadmin | ring | reward | adaptive - no_temporal_regularization | 0.009 [-0.043, 0.054] |
| cognac_sysadmin | ring | reward | adaptive - temporal | 0.028 [-0.010, 0.055] |
| cognac_sysadmin | ring | transient_reward | adaptive - fixed_temporal_weight | 0.020 [0.003, 0.037] |
| cognac_sysadmin | ring | transient_reward | adaptive - ippo | 0.001 [-0.020, 0.022] |
| cognac_sysadmin | ring | transient_reward | adaptive - networked_ppo | 0.020 [-0.019, 0.073] |
| cognac_sysadmin | ring | transient_reward | adaptive - no_reward_prediction | 0.063 [0.017, 0.099] |
| cognac_sysadmin | ring | transient_reward | adaptive - no_temporal_regularization | 0.032 [-0.004, 0.066] |
| cognac_sysadmin | ring | transient_reward | adaptive - temporal | 0.012 [-0.017, 0.043] |
| cognac_sysadmin | scale_free | action | adaptive - fixed_temporal_weight | -0.014 [-0.142, 0.070] |
| cognac_sysadmin | scale_free | action | adaptive - ippo | -0.038 [-0.093, 0.000] |
| cognac_sysadmin | scale_free | action | adaptive - networked_ppo | -0.039 [-0.099, 0.029] |
| cognac_sysadmin | scale_free | action | adaptive - no_reward_prediction | 0.001 [-0.068, 0.070] |
| cognac_sysadmin | scale_free | action | adaptive - no_temporal_regularization | -0.013 [-0.089, 0.067] |
| cognac_sysadmin | scale_free | action | adaptive - temporal | -0.015 [-0.063, 0.032] |
| cognac_sysadmin | scale_free | none | adaptive - fixed_temporal_weight | 0.029 [0.005, 0.053] |
| cognac_sysadmin | scale_free | none | adaptive - ippo | 0.083 [0.001, 0.169] |
| cognac_sysadmin | scale_free | none | adaptive - networked_ppo | -0.017 [-0.074, 0.042] |
| cognac_sysadmin | scale_free | none | adaptive - no_reward_prediction | 0.018 [-0.026, 0.062] |
| cognac_sysadmin | scale_free | none | adaptive - no_temporal_regularization | 0.039 [-0.004, 0.078] |
| cognac_sysadmin | scale_free | none | adaptive - temporal | 0.034 [-0.044, 0.115] |
| cognac_sysadmin | scale_free | reward | adaptive - fixed_temporal_weight | -0.027 [-0.082, 0.025] |
| cognac_sysadmin | scale_free | reward | adaptive - ippo | -0.002 [-0.039, 0.039] |
| cognac_sysadmin | scale_free | reward | adaptive - networked_ppo | -0.006 [-0.067, 0.063] |
| cognac_sysadmin | scale_free | reward | adaptive - no_reward_prediction | -0.012 [-0.077, 0.052] |
| cognac_sysadmin | scale_free | reward | adaptive - no_temporal_regularization | 0.027 [-0.010, 0.056] |
| cognac_sysadmin | scale_free | reward | adaptive - temporal | -0.010 [-0.084, 0.074] |
| cognac_sysadmin | scale_free | transient_reward | adaptive - fixed_temporal_weight | -0.019 [-0.103, 0.052] |
| cognac_sysadmin | scale_free | transient_reward | adaptive - ippo | 0.013 [-0.013, 0.042] |
| cognac_sysadmin | scale_free | transient_reward | adaptive - networked_ppo | -0.010 [-0.058, 0.031] |
| cognac_sysadmin | scale_free | transient_reward | adaptive - no_reward_prediction | -0.018 [-0.078, 0.037] |
| cognac_sysadmin | scale_free | transient_reward | adaptive - no_temporal_regularization | 0.006 [-0.090, 0.123] |
| cognac_sysadmin | scale_free | transient_reward | adaptive - temporal | 0.003 [-0.073, 0.060] |
| consensus | ring | action | adaptive - fixed_temporal_weight | 1.916 [0.302, 3.530] |
| consensus | ring | action | adaptive - ippo | 11.049 [0.204, 19.052] |
| consensus | ring | action | adaptive - networked_ppo | 1.927 [-6.434, 9.413] |
| consensus | ring | action | adaptive - no_reward_prediction | 0.617 [-1.380, 2.528] |
| consensus | ring | action | adaptive - no_temporal_regularization | -0.800 [-3.642, 2.043] |
| consensus | ring | action | adaptive - temporal | 1.187 [-8.624, 9.465] |
| consensus | ring | none | adaptive - fixed_temporal_weight | 2.540 [0.764, 4.199] |
| consensus | ring | none | adaptive - ippo | 13.751 [7.858, 19.342] |
| consensus | ring | none | adaptive - networked_ppo | 6.252 [3.636, 9.073] |
| consensus | ring | none | adaptive - no_reward_prediction | 2.222 [0.159, 4.315] |
| consensus | ring | none | adaptive - no_temporal_regularization | 2.426 [0.074, 4.778] |
| consensus | ring | none | adaptive - temporal | 1.662 [-0.455, 3.778] |
| consensus | ring | reward | adaptive - fixed_temporal_weight | 6.738 [0.985, 13.256] |
| consensus | ring | reward | adaptive - ippo | 16.977 [9.164, 24.791] |
| consensus | ring | reward | adaptive - networked_ppo | 3.770 [0.752, 6.854] |
| consensus | ring | reward | adaptive - no_reward_prediction | -0.343 [-2.265, 1.005] |
| consensus | ring | reward | adaptive - no_temporal_regularization | 3.902 [-1.598, 11.302] |
| consensus | ring | reward | adaptive - temporal | 2.430 [-1.249, 7.169] |
| consensus | ring | transient_reward | adaptive - fixed_temporal_weight | 5.198 [0.765, 9.713] |
| consensus | ring | transient_reward | adaptive - ippo | 14.119 [5.740, 22.976] |
| consensus | ring | transient_reward | adaptive - networked_ppo | 0.989 [-4.080, 8.434] |
| consensus | ring | transient_reward | adaptive - no_reward_prediction | -2.614 [-5.901, 0.498] |
| consensus | ring | transient_reward | adaptive - no_temporal_regularization | 0.821 [-4.243, 6.456] |
| consensus | ring | transient_reward | adaptive - temporal | -0.822 [-6.080, 4.898] |
| consensus | scale_free | action | adaptive - fixed_temporal_weight | -2.997 [-10.053, 3.088] |
| consensus | scale_free | action | adaptive - ippo | 7.175 [-0.711, 16.095] |
| consensus | scale_free | action | adaptive - networked_ppo | -5.619 [-11.427, -0.181] |
| consensus | scale_free | action | adaptive - no_reward_prediction | -1.764 [-7.346, 3.818] |
| consensus | scale_free | action | adaptive - no_temporal_regularization | -2.094 [-9.998, 4.049] |
| consensus | scale_free | action | adaptive - temporal | -1.241 [-8.861, 6.876] |
| consensus | scale_free | none | adaptive - fixed_temporal_weight | -0.904 [-2.631, 0.932] |
| consensus | scale_free | none | adaptive - ippo | 12.180 [4.799, 17.000] |
| consensus | scale_free | none | adaptive - networked_ppo | 2.552 [-1.609, 5.722] |
| consensus | scale_free | none | adaptive - no_reward_prediction | 1.488 [-0.623, 3.600] |
| consensus | scale_free | none | adaptive - no_temporal_regularization | 2.451 [-0.788, 7.130] |
| consensus | scale_free | none | adaptive - temporal | -2.698 [-5.255, -0.483] |
| consensus | scale_free | reward | adaptive - fixed_temporal_weight | -3.274 [-5.968, -0.932] |
| consensus | scale_free | reward | adaptive - ippo | 12.293 [5.386, 19.036] |
| consensus | scale_free | reward | adaptive - networked_ppo | 2.957 [-5.893, 11.184] |
| consensus | scale_free | reward | adaptive - no_reward_prediction | -0.487 [-5.554, 4.940] |
| consensus | scale_free | reward | adaptive - no_temporal_regularization | -2.512 [-5.880, 0.855] |
| consensus | scale_free | reward | adaptive - temporal | -2.169 [-6.863, 2.324] |
| consensus | scale_free | transient_reward | adaptive - fixed_temporal_weight | -2.506 [-7.001, 0.326] |
| consensus | scale_free | transient_reward | adaptive - ippo | 11.348 [4.575, 18.341] |
| consensus | scale_free | transient_reward | adaptive - networked_ppo | 0.243 [-8.106, 10.237] |
| consensus | scale_free | transient_reward | adaptive - no_reward_prediction | -1.955 [-6.340, 2.431] |
| consensus | scale_free | transient_reward | adaptive - no_temporal_regularization | -1.336 [-5.532, 2.671] |
| consensus | scale_free | transient_reward | adaptive - temporal | -4.450 [-10.103, 0.705] |

These are experimental results, not a guarantee of improvement. No default algorithm is promoted automatically. Full native/learning returns, recovery metrics, communication costs and provenance are in each run directory.
