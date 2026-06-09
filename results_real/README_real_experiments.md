# Real 2MIC three-status experiment

## Experiment question

How does the Huber-free DMR-OGS denoiser change the dev2 chest PCG relative to bandpass-only processing on resting, walking, and speaking recordings?

The real recordings have no clean target. Therefore SNR improvement, clean-signal RMSE, and murmur preservation cannot be claimed from this experiment. Results are reported as signal-quality proxies and input-retention measurements over non-overlapping 10 s segments.

## Processing

- input: `dev2` chest PCG only
- preprocessing: robust clipping/scaling, then 25-150 Hz zero-phase Butterworth bandpass
- DMR-OGS: `lambda_g=0.04`, `K=32`, no Huber/reference term
- aggregation: median and interquartile range over 10 s segments

## Data quality

- `resting_1` (resting, 467.0 s): hard-clip=0.0000%, QC=pass
- `resting_2` (resting, 312.0 s): hard-clip=0.0654%, QC=hard ADC clipping in dev2
- `walking_1` (walking, 116.0 s): hard-clip=0.0000%, QC=pass
- `walking_2` (walking, 125.0 s): hard-clip=0.0000%, QC=pass
- `speaking_1` (speaking, 362.0 s): hard-clip=0.0000%, QC=pass

`resting_2` is retained in the per-session files but excluded from the primary status aggregate because dev2 reaches the ADC limits.

## Primary status results

| status | method | periodicity | cycle consistency | envelope retention | RMS retention |
|---|---|---:|---:|---:|---:|
| resting | bandpass_only | 0.6375 | 0.0214 | 1.0000 | 1.0000 |
| resting | dmr_ogs | 0.6385 | 0.0213 | 0.9989 | 0.8871 |
| walking | bandpass_only | 0.3700 | 0.0237 | 1.0000 | 1.0000 |
| walking | dmr_ogs | 0.3724 | 0.0189 | 0.9856 | 0.7961 |
| speaking | bandpass_only | 0.2936 | 0.0142 | 1.0000 | 1.0000 |
| speaking | dmr_ogs | 0.3031 | 0.0187 | 0.9913 | 0.8099 |

## Paired DMR-OGS change from bandpass-only

| status | metric | median change | fraction of segments improved |
|---|---|---:|---:|
| resting | periodicity_score | +0.0004 | 52.2% |
| resting | cycle_consistency | -0.0022 | 34.8% |
| speaking | periodicity_score | +0.0111 | 58.3% |
| speaking | cycle_consistency | +0.0007 | 52.8% |
| walking | periodicity_score | +0.0023 | 56.5% |
| walking | cycle_consistency | +0.0026 | 65.2% |

These are descriptive within-recording segment comparisons, not population-level statistics; the data contain only one subject and one or two recordings per status.

## What can be reported

- Recording inventory, duration, sampling rate, and the QC exclusion.
- Segment-level periodicity, cycle consistency, envelope retention, RMS retention, and estimated heart-rate distributions.
- Representative before/after waveforms, spectrograms, and audio for each recording.

## What should not be reported as established

- Real-data SNR improvement or RMSE: no clean real target exists.
- Clinical S1/S2 or murmur detection accuracy: no expert labels exist for these recordings.
- A claim that lower RMS alone means better denoising.
- Results from `resting_2` as normal resting performance because the chest channel is clipped.

## Output files

- `recording_diagnostics.csv`: dev2 recording-level QC
- `segment_metrics.csv`: every method and 10 s segment
- `session_metrics.csv`: per-recording medians and IQRs
- `status_metrics.csv`: QC-passing status-level medians and IQRs
- `status_paired_changes.csv`: paired DMR-OGS minus bandpass changes
- `figures/`: dev2 PSD, representative waveform, spectrogram, and status summaries
- `figures/speaking_1_04_half_window_4s_timeseries.png`: raw, bandpass, and DMR-OGS for the first 4 s of one speaking window
- `figures/speaking_1_05_full_window_8s_spectrogram.png`: corresponding spectrograms
- `speaking_window.json`: selected speaking window and time range
- `audio/`: bandpass-only and DMR-OGS full-session WAV files using the same gain within each recording
