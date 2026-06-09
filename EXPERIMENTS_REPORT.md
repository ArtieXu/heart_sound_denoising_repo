# Experiment map and reportable results

## 1. Current structure

The report should be organized as two evidence tracks rather than one mixed
pipeline:

1. **Real 2MIC denoising:** resting, walking, and speaking recordings. There is
   no clean target, so this track reports QC, cross-channel diagnostics,
   signal-retention measures, and cardiac-structure proxies.
2. **Synthetic murmur preservation:** clean PCG, injected murmur, and
   interference are all known. This track supports SNR and ground-truth murmur
   preservation claims.

The old `run_pipeline.py` entry point is deprecated and should not be used as
the source for the current report.

## 2. Real three-status experiment

### Question

How does the Huber-free DMR-OGS denoiser change the dev2 chest PCG relative to
bandpass-only processing during resting, walking, and speaking?

### Flow

```text
2MIC/*.npz
  -> reconstruct dev2 chest recordings
  -> robust scaling + 25-150 Hz bandpass
  -> compare bandpass-only and DMR-OGS
  -> evaluate every non-overlapping 10 s segment
  -> aggregate by recording and by status
```

Run:

```bash
python run_real_experiments.py --data-dir 2MIC --out-dir results_real
```

Primary implementation:

- `run_real_experiments.py`: experiment orchestration, QC, metrics, audio
- `src/pcg_denoise/dataio.py`: reconstructs continuous signals from NPZ windows
- `src/pcg_denoise/preprocess.py`: robust scaling and bandpass filtering
- `src/pcg_denoise/algorithms.py`: DMR-OGS
- `src/pcg_denoise/plotting.py`: report figures

### Data and QC

| recording | status | duration | dev2 hard clipping | QC |
|---|---|---:|---:|---|
| resting_1 | resting | 467 s | 0% | pass |
| resting_2 | resting | 312 s | 0.0654% | fail: hard ADC clipping |
| walking_1 | walking | 116 s | 0% | pass |
| walking_2 | walking | 125 s | 0% | pass |
| speaking_1 | speaking | 362 s | 0% | pass |

`resting_2` remains in per-recording outputs but is excluded from the primary
resting aggregate. The formal experiment uses dev2 only.

### Main real-data results

DMR-OGS uses `lambda_g=0.04`, `K=32`, `eps=1e-3`, and 60 iterations, with no
Huber/reference term.

| status | periodicity, bandpass -> OGS | paired median change | cycle consistency paired change | envelope retention | RMS retention |
|---|---:|---:|---:|---:|---:|
| resting | 0.6375 -> 0.6385 | +0.0004 | -0.0022 | 0.9989 | 0.8871 |
| walking | 0.3700 -> 0.3724 | +0.0023 | +0.0026 | 0.9856 | 0.7961 |
| speaking | 0.2936 -> 0.3031 | +0.0111 | +0.0007 | 0.9913 | 0.8099 |

Interpretation:

- DMR-OGS lowers RMS by about 11-20% while retaining 0.986-0.999 envelope
  correlation.
- DMR-OGS gives only small and inconsistent improvements in periodic structure.
  The real data support a cautious signal-cleaning claim, not a measured SNR
  improvement claim.
- These are within-recording descriptive results from one subject, not
  population-level statistics.

### Real results to report

- `results_real/recording_diagnostics.csv`: dev2 dataset/QC table.
- `results_real/status_metrics.csv`: main three-status comparison.
- `results_real/status_paired_changes.csv`: paired OGS-minus-bandpass changes.
- `results_real/figures/00_status_metric_summary.png`: compact status figure.
- One representative waveform and spectrogram per status from
  `results_real/figures/`.
- `results_real/figures/speaking_1_04_half_window_4s_timeseries.png`: the first
  4 seconds of one speaking NPZ window, including raw dev2 ADC samples.
- `results_real/figures/speaking_1_05_full_window_8s_spectrogram.png`: raw,
  bandpass-only, and DMR-OGS spectrograms for the same 8 seconds.
- Same-gain before/after listening examples from `results_real/audio/`.

Do not report real-data SNR, RMSE, clinical murmur accuracy, or results from
`resting_2` as normal resting performance.

## 3. Hyperparameter search

### Question

Which Huber-free OGS parameters balance interference suppression with murmur
and cardiac-transient preservation?

### Flow

```text
8 calibration cases
  -> stage 1: 72 candidates
  -> stage 2: 56 refined candidates
  -> feasibility and Pareto selection
  -> independent 12-case holdout evaluation
```

Run:

```bash
python run_hyperparameter_search.py --out-dir results_hyperparameter_search
```

Selected operating point:

- `lambda_g=0.04`
- `K=32`
- search iterations: 30
- deployment iterations: 60

On the 12 holdout cases, this point averages:

| metric | result |
|---|---:|
| SNR gain | +5.067 dB |
| murmur waveform correlation | 0.291 |
| murmur envelope correlation | 0.304 |
| murmur energy fidelity | 0.514 |
| cardiac-transient preservation | 0.826 |
| background error ratio | 0.535 |

The selected point sacrifices about 1.76 dB SNR gain versus the aggressive
grid winner, but improves murmur waveform correlation by 0.199 and transient
preservation by 0.271 on paired holdout comparisons.

Report `results_hyperparameter_search/SEARCH_REVIEW.md`,
`selected_hyperparameters.csv`, the holdout tables, and the Pareto figure.

## 4. Synthetic murmur preservation

### Question

When the denoiser suppresses speech/motion or walking interference, how much of
the known injected murmur remains?

### Flow

```text
normal synthetic PCG
  + configurable CirCor-informed murmur
  + speech/motion or walking interference at known SNR
  -> bandpass-only, DMR-OGS, transient-guard comparison
  -> compare output with known clean PCG and known murmur component
```

Run:

```bash
python run_final_experiments.py --out-dir results_final --max-iter 60
```

Average over four showcase scenarios:

| method | SNR gain | murmur corr | murmur envelope corr | energy fidelity | transient preservation | background error ratio |
|---|---:|---:|---:|---:|---:|---:|
| bandpass only | 0.000 dB | 0.353 | 0.413 | 0.157 | 0.432 | 1.000 |
| DMR-OGS | +4.370 dB | 0.275 | 0.327 | 0.564 | 0.840 | 0.605 |
| transient guard | +5.089 dB | 0.193 | 0.161 | 0.357 | 0.808 | 0.537 |

DMR-OGS is the primary compromise. It substantially improves SNR, murmur
energy fidelity, transient preservation, and background error, but does not
preserve the exact stochastic murmur waveform. The weak cases are low plateau
walking murmur (`corr=0.172`) and musical murmur (`corr=0.174`). The transient
guard gains more SNR but damages murmur waveform/envelope preservation, so it
should remain an ablation rather than the recommended result.

Report:

- `results_final/synthetic_experiment_metrics.csv`
- `results_final/figures/03_*_spectrogram.png`
- `results_final/figures/04_*_metric_bars.png`
- `results_final/figures/05_solver_convergence_synthetic.png`

## 5. Defensible final conclusion

The real dev2 recordings show that Huber-free DMR-OGS produces visibly and
quantitatively smoother signals while retaining the cardiac envelope, but the
real recordings alone cannot prove SNR improvement.

The synthetic ground-truth experiments provide that quantitative evidence:
DMR-OGS improves SNR by roughly 4-5 dB and preserves transient energy well, but
exact murmur texture recovery remains limited. The algorithm is therefore a
reasonable denoising/preservation compromise, not a clinically validated
murmur-preserving reconstruction method.
