# Final synthetic experiment summary

## Selected hyperparameters

- lambda_g = 0.15
- K = 8
- lambda_r = 0.003
- delta = 0.1

The selected point is chosen from the Pareto front using a weighted rule that balances SNR improvement, ground-truth murmur preservation, transient preservation, cycle consistency, and background error.

All synthetic experiments are single-channel. No dev_2 or shoulder signal is used.

## Main output files

- `hyperparameter_grid.csv`
- `selected_hyperparameters.csv`
- `synthetic_experiment_metrics.csv`
- `figures/01_hyperparameter_pareto.png`
- `figures/03_murmur_diamond_high_speech_spectrogram.png`
- `figures/03_murmur_plateau_low_walking_spectrogram.png`
- `figures/03_murmur_decrescendo_medium_speech_spectrogram.png`
- `figures/03_murmur_musical_mid_speech_spectrogram.png`
- `figures/05_solver_convergence_synthetic.png`
