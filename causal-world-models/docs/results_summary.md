# Experimental results

The archived run used PyBullet 3.2.7 in DIRECT mode on x86-64 Linux and trained on CPU. It used 14,400 transitions for training, 3,600 for validation, and 4,320 per main test condition. Each test condition contains 180 distinct trajectories, with matching exogenous conditions across intervention pairs. The manifest records versions, source hashes, seed values, and trajectory ranges. The numerical simulator produced the same float32 inputs and targets on this run.

The three learned models use five training seeds each. Unless otherwise marked, table cells show mean ± seed SD [pointwise crossed bootstrap 95% interval]. The analytical reference is deterministic, and its intervals resample trajectories. The intervals do not cover variation in the training dataset or simulator law.

## Primary results

### One-step velocity RMSE (mm/s)

| Condition | MLP | Feature MLP | Structured | Coulomb reference |
| --- | ---: | ---: | ---: | ---: |
| In-distribution | 0.049 ± 0.007 [0.041, 0.059] | 0.032 ± 0.009 [0.025, 0.039] | 0.006 ± 0.005 [0.003, 0.011] | 14.224 [13.714, 14.724] |
| Mass | 2.895 ± 1.550 [1.765, 4.160] | 2.017 ± 0.476 [1.582, 2.399] | 0.027 ± 0.021 [0.009, 0.049] | 12.933 [12.536, 13.360] |
| Friction | 0.933 ± 0.279 [0.700, 1.161] | 0.597 ± 0.157 [0.457, 0.726] | 0.022 ± 0.019 [0.008, 0.039] | 23.906 [23.673, 24.135] |
| Combined | 5.766 ± 4.187 [3.044, 9.282] | 5.508 ± 1.651 [4.172, 6.735] | 0.523 ± 0.300 [0.282, 0.768] | 22.023 [21.832, 22.203] |
| Composition | 0.187 ± 0.116 [0.102, 0.285] | 0.145 ± 0.045 [0.106, 0.185] | 0.008 ± 0.007 [0.003, 0.013] | 16.742 [16.528, 16.960] |

### One-step velocity MAE (mm/s)

| Condition | MLP | Feature MLP | Structured | Coulomb reference |
| --- | ---: | ---: | ---: | ---: |
| In-distribution | 0.034 ± 0.004 [0.030, 0.038] | 0.024 ± 0.005 [0.019, 0.028] | 0.005 ± 0.004 [0.002, 0.008] | 13.829 [13.335, 14.327] |
| Mass | 2.390 ± 1.268 [1.462, 3.437] | 1.568 ± 0.421 [1.204, 1.892] | 0.010 ± 0.008 [0.004, 0.017] | 12.633 [12.247, 13.055] |
| Friction | 0.694 ± 0.271 [0.491, 0.934] | 0.443 ± 0.147 [0.320, 0.563] | 0.012 ± 0.010 [0.005, 0.020] | 23.848 [23.615, 24.078] |
| Combined | 5.249 ± 4.015 [2.675, 8.673] | 4.987 ± 1.731 [3.547, 6.224] | 0.279 ± 0.184 [0.138, 0.435] | 21.968 [21.779, 22.148] |
| Composition | 0.130 ± 0.074 [0.075, 0.192] | 0.091 ± 0.030 [0.067, 0.118] | 0.006 ± 0.005 [0.002, 0.010] | 16.671 [16.457, 16.887] |

### 0.48 s rollout position RMSE (mm)

| Condition | MLP | Feature MLP | Structured | Coulomb reference |
| --- | ---: | ---: | ---: | ---: |
| In-distribution | 0.110 ± 0.012 [0.091, 0.135] | 0.065 ± 0.013 [0.053, 0.075] | 0.009 ± 0.010 [0.002, 0.017] | 39.566 [38.132, 40.957] |
| Mass | 7.947 ± 4.553 [4.584, 11.560] | 5.521 ± 1.358 [4.308, 6.591] | 0.043 ± 0.038 [0.015, 0.080] | 36.691 [35.528, 37.942] |
| Friction | 2.553 ± 0.779 [1.901, 3.196] | 1.587 ± 0.456 [1.200, 1.963] | 0.036 ± 0.034 [0.012, 0.065] | 67.343 [66.704, 67.976] |
| Combined | 15.550 ± 11.530 [8.020, 25.306] | 14.252 ± 4.894 [10.277, 17.840] | 0.450 ± 0.315 [0.212, 0.715] | 64.370 [63.787, 64.929] |
| Composition | 0.518 ± 0.355 [0.263, 0.815] | 0.380 ± 0.175 [0.239, 0.529] | 0.016 ± 0.014 [0.006, 0.027] | 47.069 [46.460, 47.696] |

### Generalization gap

The absolute change from each model's ID rollout RMSE is shown below in millimetres. The structured model's gap in the combined shift was 0.441 mm versus 15.441 mm for the conventional MLP. It also had the lowest absolute error, so the smaller gap cannot be attributed to a weak ID score.

| Condition | MLP | Feature MLP | Structured | Coulomb reference |
| --- | ---: | ---: | ---: | ---: |
| Mass | 7.838 ± 4.557 [4.462, 11.449] | 5.456 ± 1.362 [4.237, 6.536] | 0.034 ± 0.029 [0.012, 0.064] | -2.875 [-4.710, -1.020] |
| Friction | 2.443 ± 0.772 [1.791, 3.090] | 1.522 ± 0.458 [1.136, 1.900] | 0.027 ± 0.024 [0.010, 0.050] | 27.777 [26.259, 29.273] |
| Combined | 15.441 ± 11.535 [7.910, 25.202] | 14.187 ± 4.891 [10.218, 17.777] | 0.441 ± 0.305 [0.208, 0.698] | 24.805 [23.283, 26.278] |
| Composition | 0.408 ± 0.355 [0.153, 0.711] | 0.316 ± 0.172 [0.175, 0.464] | 0.007 ± 0.005 [0.003, 0.012] | 7.503 [5.961, 9.025] |

The structured model had lower error on both RMSE metrics in every test set. All ten paired structured-minus-MLP comparisons, and all ten paired structured-minus-Feature-MLP comparisons, had pointwise 95% intervals below zero. Under the combined shift, structured minus conventional was −15.10 mm for rollout position RMSE [−24.98, −7.32] and −5.24 mm/s for one-step velocity RMSE [−8.83, −2.43]. Structured minus Feature MLP was −13.80 mm [−17.32, −9.86] and −4.99 mm/s [−6.16, −3.66]. Feature engineering improved the five mean rollout errors, with a small gain under the combined shift. The structured model better exploited the simulator's invariant functional constraints. These comparisons support the hypothesis for the specified settings and do not isolate the graph from its quantitative priors.

## Intervention effects

The actual terminal velocity effects averaged −1.538 m/s (mass), −1.199 m/s (friction), and −2.708 m/s (combined). The corresponding mean position effects were −0.385, −0.300, and −0.681 m. All models predicted the correct position and velocity effect direction in every evaluated pair. Each intervention level was larger than its anchor, and this makes sign an easy task.

### Terminal velocity effect MAE (mm/s)

| Condition | MLP | Feature MLP | Structured | Coulomb reference |
| --- | ---: | ---: | ---: | ---: |
| Mass | 55.955 ± 31.330 [32.882, 81.489] | 37.162 ± 10.047 [28.480, 44.739] | 0.187 ± 0.147 [0.073, 0.347] | 15.873 [14.501, 17.435] |
| Friction | 15.855 ± 6.740 [10.915, 21.915] | 9.988 ± 3.768 [6.829, 13.017] | 0.186 ± 0.152 [0.072, 0.330] | 253.280 [241.812, 263.606] |
| Combined | 121.699 ± 98.023 [57.197, 204.232] | 116.866 ± 42.159 [81.423, 146.748] | 6.553 ± 4.324 [3.220, 10.233] | 208.170 [196.239, 218.979] |

### Terminal position effect MAE (mm)

| Condition | MLP | Feature MLP | Structured | Coulomb reference |
| --- | ---: | ---: | ---: | ---: |
| Mass | 14.174 ± 8.004 [8.225, 20.716] | 9.372 ± 2.536 [7.183, 11.264] | 0.039 ± 0.032 [0.015, 0.072] | 2.903 [2.658, 3.184] |
| Friction | 3.952 ± 1.654 [2.752, 5.439] | 2.528 ± 0.845 [1.811, 3.221] | 0.041 ± 0.034 [0.016, 0.072] | 63.529 [60.624, 66.127] |
| Combined | 30.141 ± 23.707 [14.636, 50.384] | 27.973 ± 10.587 [19.055, 35.474] | 0.827 ± 0.592 [0.380, 1.335] | 56.103 [53.180, 58.841] |

The Coulomb reference's large absolute position bias partly cancels under the mass-only comparison, producing smaller mass effect errors than either dense learner. It underestimates the effect of raising friction because it omits speed strengthening. This illustrates why absolute trajectory error and intervention-effect error tell different stories.

## Failure analysis

Both the conventional and structured models had their maximum across-seed terminal position MSE on **combined-0003**, with m = 2.147 kg and μ = 0.480. Its simulated speed fell from 1.844 to 0.671 m/s. The training transitions cover input speeds from 1.801 to 6.024 m/s. The conventional model's terminal RMSE across seeds was 71.7 mm on this case, and the structured model's was 5.63 mm. For seed 47, both underpredicted terminal position, by 52.8 mm and 5.55 mm respectively. At 0.67 m/s that structured checkpoint's dimensionless contact multiplier is 1.241 versus 1.185 in the simulator, consistent with excessive predicted opposition at low speed. The figure also shows **combined-0001**, the structured model's next-worst case (4.64 mm across-seed terminal RMSE).

About 57.6% of combined-shift one-step inputs were below the smallest training velocity. The structured model's mean absolute velocity error there was 0.469 mm/s versus 0.022 mm/s on the remaining combined-shift inputs. That is a diagnostic partition of this dataset. Lower speed co-occurs with high mass and friction in this condition. Isolating a speed effect would require another controlled test. All predicted trajectories in the five main test sets remained in forward sliding.

## Optional target-position planning

All models plan from the same frozen checkpoints and targets using the same 31-action search. These are mean executed errors and fractions within 1 cm, each over 180 test environments per seed.

### Mean target error (cm)

| Condition | MLP | Feature MLP | Structured | Coulomb reference |
| --- | ---: | ---: | ---: | ---: |
| In-distribution | 0.190 ± 0.000 [0.171, 0.207] | 0.190 ± 0.000 [0.171, 0.207] | 0.189 ± 0.000 [0.171, 0.206] | 6.508 [6.080, 6.944] |
| Mass | 1.209 ± 0.608 [0.727, 1.692] | 0.843 ± 0.216 [0.645, 1.035] | 0.107 ± 0.001 [0.098, 0.117] | 4.984 [4.602, 5.357] |
| Friction | 0.457 ± 0.110 [0.369, 0.560] | 0.328 ± 0.061 [0.276, 0.382] | 0.199 ± 0.001 [0.181, 0.217] | 9.372 [8.665, 10.036] |
| Combined | 2.316 ± 1.411 [1.306, 3.526] | 2.277 ± 0.825 [1.603, 2.913] | 0.145 ± 0.040 [0.117, 0.182] | 5.798 [5.285, 6.313] |
| Composition | 0.179 ± 0.027 [0.155, 0.206] | 0.162 ± 0.005 [0.148, 0.177] | 0.154 ± 0.000 [0.141, 0.168] | 7.373 [6.911, 7.808] |

### Target success (%)

| Condition | MLP | Feature MLP | Structured | Coulomb reference |
| --- | ---: | ---: | ---: | ---: |
| In-distribution | 100.00 ± 0.00 [100.00, 100.00] | 100.00 ± 0.00 [100.00, 100.00] | 100.00 ± 0.00 [100.00, 100.00] | 6.11 [2.78, 9.44] |
| Mass | 51.00 ± 25.67 [33.11, 74.17] | 65.22 ± 13.30 [53.89, 77.61] | 100.00 ± 0.00 [100.00, 100.00] | 8.33 [4.44, 12.22] |
| Friction | 91.00 ± 6.10 [84.50, 96.11] | 98.11 ± 2.14 [95.78, 99.78] | 100.00 ± 0.00 [100.00, 100.00] | 3.33 [1.11, 6.11] |
| Combined | 26.11 ± 27.33 [9.00, 51.67] | 19.33 ± 22.54 [5.89, 38.84] | 100.00 ± 0.00 [100.00, 100.00] | 8.33 [4.44, 12.22] |
| Composition | 100.00 ± 0.00 [100.00, 100.00] | 100.00 ± 0.00 [100.00, 100.00] | 100.00 ± 0.00 [100.00, 100.00] | 3.89 [1.11, 6.67] |

The structured model reached the 1 cm target in all 900 evaluated runs per condition. In the combined shift its mean error was 0.145 cm [0.117, 0.182], versus 2.316 cm [1.306, 3.526] for the conventional MLP. The in-distribution and composition conditions had 100% success for every learned model, so this threshold cannot separate them there. In the combined shift the feature MLP had slightly smaller mean error than the conventional MLP but a lower success fraction (19.3% versus 26.1%). The intervals are wide and the threshold and MAE respond differently to the error distribution. An empirical bootstrap interval of [100%, 100%] means there were no observed failures to resample. It gives no out-of-sample guarantee.

## Reproducibility and evidence

- [Full run manifest](../results/logs/run.json), [training runs](../results/logs/training_runs.csv), and [loss history](../results/logs/loss_history.csv)
- [Velocity, position and rollout validity](../results/metrics/summary.csv), [OOD gaps](../results/metrics/generalization_gaps.csv), [paired model contrasts](../results/metrics/contrasts.csv), and [paired intervention summaries](../results/metrics/intervention_summary.csv)
- [Prediction error](../results/figures/05_prediction_error.pdf), [intervention effects](../results/figures/09_intervention_effects.pdf), [failure cases](../results/figures/10_failure_cases.pdf), and [planning performance](../results/figures/11_planning.pdf)
- [Automated tests](../results/logs/tests.txt), [core audit](../results/logs/core_audit.txt), [planning audit](../results/logs/planning_audit.txt), and [independent numerical run comparison](../results/logs/independent_backend_run.txt)
