# Hyperparameter search review

## Search design

- Stage 1 candidates: 72
- Stage 2 refined candidates: 56
- Calibration cases: 8 murmur morphologies/noise conditions
- Independent holdout cases: 12 unseen seeds and morphology/noise combinations
- Selection prioritizes diagnostic waveform and envelope correlation, then energy fidelity, SNR gain, transient preservation, and background reduction.
- A candidate is feasible only if mean diagnostic correlation and envelope correlation are at least 0.30, energy fidelity is at least 0.35, transient preservation is at least 0.70, and every calibration case gains at least 0.5 dB SNR.

## Searched ranges

- Stage 1: lambda_g in [0, 0.5], K in [4, 48]
- Stage 2: local refinement around the best OGS prior region
- No Huber/reference parameters are present in the synthetic search
- epsilon fixed at 1e-3; iteration count checked separately

## Recommended parameters

- lambda_g = 0.04
- K = 32
- search max_iter = 30
- deployment max_iter = 60
- calibration selection score = 0.5222
- calibration mean SNR gain = 5.569 dB
- calibration mean diagnostic correlation = 0.301
- calibration mean diagnostic envelope correlation = 0.367

## Holdout means

| model               |   background_error_ratio |   diagnostic_corr |   diagnostic_energy_fidelity |   diagnostic_envelope_corr |   diagnostic_snr_db |   snr_gain_db |   transient_preservation |
|:--------------------|-------------------------:|------------------:|-----------------------------:|---------------------------:|--------------------:|--------------:|-------------------------:|
| aggressive_snr      |                   0.3528 |            0.1780 |                       0.4581 |                     0.1895 |             -1.9317 |        6.9466 |                   0.7101 |
| current_grid_winner |                   0.2856 |            0.0919 |                       0.4167 |                     0.0794 |             -1.6150 |        6.8223 |                   0.5554 |
| raw_bandpass        |                   1.0000 |            0.3561 |                       0.1198 |                     0.4090 |             -9.0369 |        0.0000 |                   0.3247 |
| recommended         |                   0.5354 |            0.2905 |                       0.5141 |                     0.3038 |             -3.8679 |        5.0673 |                   0.8262 |
| waveform_priority   |                   0.7223 |            0.3402 |                       0.2346 |                     0.3577 |             -6.2070 |        2.7655 |                   0.6968 |

## Paired difference: recommended minus comparison

| metric                     |   aggressive_snr |   current_grid_winner |   waveform_priority |
|:---------------------------|-----------------:|----------------------:|--------------------:|
| background_error_ratio     |           0.1826 |                0.2498 |             -0.1869 |
| diagnostic_corr            |           0.1125 |                0.1986 |             -0.0497 |
| diagnostic_energy_fidelity |           0.0560 |                0.0974 |              0.2795 |
| diagnostic_envelope_corr   |           0.1143 |                0.2243 |             -0.0539 |
| diagnostic_snr_db          |          -1.9362 |               -2.2529 |              2.3390 |
| snr_gain_db                |          -1.8793 |               -1.7551 |              2.3017 |
| transient_preservation     |           0.1161 |                0.2708 |              0.1294 |

### Recommended minus current-grid winner, with paired bootstrap 95% CI

| metric                     |   mean_paired_difference |   ci95_low |   ci95_high |
|:---------------------------|-------------------------:|-----------:|------------:|
| snr_gain_db                |                  -1.7551 |    -2.5484 |     -1.0784 |
| diagnostic_snr_db          |                  -2.2529 |    -3.3525 |     -1.3420 |
| diagnostic_corr            |                   0.1986 |     0.1714 |      0.2245 |
| diagnostic_envelope_corr   |                   0.2243 |     0.0444 |      0.4067 |
| diagnostic_energy_fidelity |                   0.0974 |    -0.1982 |      0.3909 |
| transient_preservation     |                   0.2708 |     0.1242 |      0.3963 |
| background_error_ratio     |                   0.2498 |     0.2008 |      0.2951 |

Positive differences favor the recommended model except for background_error_ratio, where a negative difference is better.

## Iteration sensitivity

|   max_iter |   mean_actual_iterations |   mean_snr_gain_db |   mean_diagnostic_corr |   mean_diagnostic_envelope_corr |   mean_transient_preservation |   mean_runtime_s |
|-----------:|-------------------------:|-------------------:|-----------------------:|--------------------------------:|------------------------------:|-----------------:|
|    10.0000 |                  10.0000 |             4.7402 |                 0.2726 |                          0.3279 |                        0.8391 |           0.0018 |
|    20.0000 |                  20.0000 |             5.0056 |                 0.2545 |                          0.2796 |                        0.8355 |           0.0035 |
|    30.0000 |                  30.0000 |             4.9499 |                 0.2500 |                          0.2692 |                        0.8362 |           0.0052 |
|    60.0000 |                  48.7500 |             4.9519 |                 0.2494 |                          0.2702 |                        0.8361 |           0.0091 |
|   100.0000 |                  54.7500 |             4.9521 |                 0.2506 |                          0.2721 |                        0.8361 |           0.0094 |

## Interpretation

The search can identify a better denoising/preservation tradeoff than the previous grid winner, but no tested parameter setting reconstructs the stochastic murmur with positive masked diagnostic SNR on average. Hyperparameter tuning improves the compromise; it does not solve the underlying single-channel identifiability problem.
