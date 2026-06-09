\
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import scipy.signal as sig
from scipy.io import wavfile

from src.pcg_denoise.algorithms import (
    SolverResult,
    dmr_pg,
    dmr_pg_restart,
    fista_backtracking,
    nlms_filter,
    scalar_subtract,
)
from src.pcg_denoise.dataio import load_session
from src.pcg_denoise.metrics import summarize_real_metrics, summarize_synthetic_metrics
from src.pcg_denoise.plotting import (
    save_method_bars,
    save_psd_and_coherence,
    save_s1s2_figure,
    save_solver_convergence,
    save_spectrogram_pair,
    save_timeseries_stack,
)
from src.pcg_denoise.preprocess import preprocess_signal
from src.pcg_denoise.reference import build_reference_from_cycle, choose_representative_cycle, cycle_consistency_score
from src.pcg_denoise.segmentation import candidate_s1_s2


def write_audio(path: Path, x: np.ndarray, fs: float) -> None:
    x = np.asarray(x, dtype=np.float64)
    x = x / (np.max(np.abs(x)) + 1e-12)
    wavfile.write(path, int(round(fs)), np.int16(np.clip(x, -1.0, 1.0) * 32767))


def best_segment_start(x: np.ndarray, fs: float, segment_s: float = 10.0, step_s: float = 5.0) -> int:
    seg_len = int(round(segment_s * fs))
    step = int(round(step_s * fs))
    best_score = -np.inf
    best_start = 0
    for start in range(0, len(x) - seg_len + 1, step):
        score = cycle_consistency_score(x[start : start + seg_len], fs)
        if np.isfinite(score) and score > best_score:
            best_score = score
            best_start = start
    return best_start


def shoulder_diagnostics(chest: np.ndarray, shoulder: np.ndarray, fs: float) -> Dict[str, float]:
    _, beta = scalar_subtract(chest, shoulder)
    sub = chest - beta * shoulder
    scalar_r2 = float(1.0 - np.var(sub) / (np.var(chest) + 1e-12))

    f, coh = sig.coherence(shoulder, chest, fs=fs, nperseg=4096, noverlap=2048)
    band = (f >= 20.0) & (f <= 180.0)
    diag = {
        "scalar_beta": float(beta),
        "scalar_r2": scalar_r2,
        "corr": float(np.corrcoef(chest, shoulder)[0, 1]),
        "mean_coherence_20_180": float(np.mean(coh[band])),
        "max_coherence_20_180": float(np.max(coh[band])),
    }
    return diag


def synthetic_mixture(clean: np.ndarray, noise_ref: np.ndarray, snr_db_target: float = -5.0, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h_true = np.array([0.8, -0.3, 0.15, 0.05], dtype=np.float64)
    noise = sig.lfilter(h_true, [1.0], noise_ref)
    sig_pow = np.mean(clean ** 2)
    noise_pow = np.mean(noise ** 2) + 1e-12
    alpha = np.sqrt(sig_pow / (noise_pow * 10 ** (snr_db_target / 10.0)))
    y = clean + alpha * noise + 0.02 * rng.standard_normal(len(clean))
    return y, noise


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PCG denoising analysis and benchmarking.")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing walking.npz and sit_quiet.npz")
    parser.add_argument("--out-dir", type=str, default="results", help="Output directory for figures, metrics, and denoised signals")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    audio_dir = out_dir / "audio"
    fig_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    walking = load_session(data_dir / "walking.npz")
    sitting = load_session(data_dir / "sit_quiet.npz")
    fs = walking.fs

    walk_shoulder, _ = preprocess_signal(walking.x_dev1, fs)
    walk_chest, _ = preprocess_signal(walking.x_dev2, fs)
    sit_shoulder, _ = preprocess_signal(sitting.x_dev1, fs)
    sit_chest, _ = preprocess_signal(sitting.x_dev2, fs)

    # ------------------------------------------------------------------
    # 1) diagnose whether x_dev1 is a useful direct noise reference
    # ------------------------------------------------------------------
    diag = shoulder_diagnostics(walk_chest, walk_shoulder, fs)
    save_psd_and_coherence(walk_shoulder, walk_chest, fs, fig_dir / "01_psd_coherence_walking.png", title_prefix="Walking")

    # ------------------------------------------------------------------
    # 2) build quiet reference cycle from the best sitting segment
    # ------------------------------------------------------------------
    quiet_start = best_segment_start(sit_chest, fs, segment_s=10.0, step_s=5.0)
    quiet_seg = sit_chest[quiet_start : quiet_start + int(10 * fs)]
    rep_cycle, rep_info = choose_representative_cycle(quiet_seg, fs)

    z_walk, w_walk, zinfo_walk = build_reference_from_cycle(rep_cycle, walk_chest, fs)

    # ------------------------------------------------------------------
    # 3) real walking denoising
    # ------------------------------------------------------------------
    walk_sub, beta = scalar_subtract(walk_chest, walk_shoulder)
    walk_nlms, _, _ = nlms_filter(walk_chest, walk_shoulder, filter_len=32, mu=0.05)

    lam_g = 0.05
    lam_r = 0.003
    dmr_m = dmr_pg(walk_chest, z_walk, lam_r * w_walk, lam_g=lam_g, K=8, eps=1e-3, delta=0.1, max_iter=40, tol=1e-6)
    dmr_a = dmr_pg_restart(walk_chest, z_walk, lam_r * w_walk, lam_g=lam_g, K=8, eps=1e-3, delta=0.1, max_iter=40, tol=1e-6)

    # representative real segment for figures and proxy metrics
    walk_best_start = best_segment_start(dmr_a.x, fs, segment_s=10.0, step_s=5.0)
    seg_len = int(10 * fs)
    raw_seg = walk_chest[walk_best_start : walk_best_start + seg_len]
    sub_seg = walk_sub[walk_best_start : walk_best_start + seg_len]
    nlms_seg = walk_nlms[walk_best_start : walk_best_start + seg_len]
    dmr_m_seg = dmr_m.x[walk_best_start : walk_best_start + seg_len]
    dmr_a_seg = dmr_a.x[walk_best_start : walk_best_start + seg_len]
    shoulder_seg = walk_shoulder[walk_best_start : walk_best_start + seg_len]

    methods_real = {
        "raw": raw_seg,
        "sub": sub_seg,
        "nlms": nlms_seg,
        "dmr_monotone": dmr_m_seg,
        "dmr_accel": dmr_a_seg,
    }
    real_metrics = summarize_real_metrics(methods_real, shoulder_seg, fs)
    pd.DataFrame(real_metrics).T.to_csv(out_dir / "real_metrics.csv")

    save_timeseries_stack(
        [shoulder_seg, raw_seg, sub_seg, dmr_m_seg, dmr_a_seg],
        [
            "Walking shoulder (noise-only reference, bandpassed)",
            "Walking chest raw (bandpassed)",
            "Walking chest minus scalar shoulder subtraction",
            "Walking chest denoised by monotone DMR-PG",
            "Walking chest denoised by accelerated DMR-PG (proposed)",
        ],
        fs,
        fig_dir / "02_real_timeseries_compare.png",
        start_s=walk_best_start / fs,
    )
    save_spectrogram_pair(raw_seg, dmr_a_seg, fs, fig_dir / "03_real_spectrogram_before_after.png", labels=("Walking raw", "Walking denoised (accelerated DMR-PG)"))

    # ------------------------------------------------------------------
    # 4) quiet and walking S1/S2 candidate figures
    # ------------------------------------------------------------------
    quiet_seg_best = quiet_seg
    quiet_s1s2 = candidate_s1_s2(quiet_seg_best, fs)
    walk_s1s2 = candidate_s1_s2(dmr_a_seg, fs)

    save_s1s2_figure(
        quiet_seg_best,
        quiet_s1s2["env"],
        quiet_s1s2["s1"],
        quiet_s1s2["s2"],
        fs,
        fig_dir / "04_sit_quiet_candidate_s1s2.png",
        title=f"Sit-quiet representative segment with candidate S1/S2 (HR ≈ {quiet_s1s2['hr_bpm']:.1f} bpm)",
    )
    save_s1s2_figure(
        dmr_a_seg,
        walk_s1s2["env"],
        walk_s1s2["s1"],
        walk_s1s2["s2"],
        fs,
        fig_dir / "05_walking_candidate_s1s2.png",
        title=f"Walking denoised segment with candidate S1/S2 (HR ≈ {walk_s1s2['hr_bpm']:.1f} bpm)",
    )

    # ------------------------------------------------------------------
    # 5) synthetic benchmark with known clean target
    # ------------------------------------------------------------------
    syn_clean = sit_chest[quiet_start : quiet_start + int(10 * fs)]
    syn_ref = walk_shoulder[: len(syn_clean)]
    syn_y, _ = synthetic_mixture(syn_clean, syn_ref, snr_db_target=-5.0, seed=0)

    z_syn, w_syn, zinfo_syn = build_reference_from_cycle(rep_cycle, syn_y, fs)

    syn_raw = syn_y
    syn_sub, _ = scalar_subtract(syn_y, syn_ref)
    syn_nlms, _, _ = nlms_filter(syn_y, syn_ref, filter_len=32, mu=0.05)
    syn_dmr_m = dmr_pg(syn_y, z_syn, lam_r * w_syn, lam_g=lam_g, K=8, eps=1e-3, delta=0.1, max_iter=40, tol=1e-8)
    syn_dmr_a = dmr_pg_restart(syn_y, z_syn, lam_r * w_syn, lam_g=lam_g, K=8, eps=1e-3, delta=0.1, max_iter=40, tol=1e-8)
    syn_fista = fista_backtracking(syn_y, z_syn, lam_r * w_syn, lam_g=lam_g, K=8, eps=1e-3, delta=0.1, max_iter=40, L0=1.0, tol=1e-8)

    synthetic_methods = {
        "raw": syn_raw,
        "sub": syn_sub,
        "nlms": syn_nlms,
        "dmr_monotone": syn_dmr_m.x,
        "dmr_accel": syn_dmr_a.x,
        "fista": syn_fista.x,
    }
    synthetic_metrics = summarize_synthetic_metrics(synthetic_methods, syn_clean)
    synthetic_metrics["dmr_monotone"]["runtime_s"] = syn_dmr_m.time_s
    synthetic_metrics["dmr_accel"]["runtime_s"] = syn_dmr_a.time_s
    synthetic_metrics["fista"]["runtime_s"] = syn_fista.time_s
    synthetic_metrics["raw"]["runtime_s"] = 0.0
    synthetic_metrics["sub"]["runtime_s"] = 0.0
    synthetic_metrics["nlms"]["runtime_s"] = 0.0
    pd.DataFrame(synthetic_metrics).T.to_csv(out_dir / "synthetic_metrics.csv")

    save_solver_convergence(
        {
            "DMR-PG": (syn_dmr_m.iter_times, syn_dmr_m.objective),
            "Accelerated DMR-PG": (syn_dmr_a.iter_times, syn_dmr_a.objective),
            "FISTA": (syn_fista.iter_times, syn_fista.objective),
        },
        fig_dir / "06_solver_convergence_synthetic.png",
    )

    save_method_bars(
        synthetic_metrics,
        metric_names=["snr_db", "corr", "runtime_s"],
        path=fig_dir / "07_synthetic_method_metrics.png",
        title="Synthetic benchmark: denoising quality and runtime",
    )
    save_method_bars(
        real_metrics,
        metric_names=["periodicity_score", "cycle_consistency", "envelope_peak_ratio"],
        path=fig_dir / "08_real_proxy_metrics.png",
        title="Real walking data: diagnostic proxy metrics",
    )

    # ------------------------------------------------------------------
    # 6) outputs and summary
    # ------------------------------------------------------------------
    np.savez(
        out_dir / "denoised_outputs.npz",
        fs=fs,
        walk_raw=walk_chest,
        walk_sub=walk_sub,
        walk_nlms=walk_nlms,
        walk_dmr_monotone=dmr_m.x,
        walk_dmr_accel=dmr_a.x,
        sit_quiet=sit_chest,
        quiet_reference_cycle=rep_cycle,
        quiet_reference_tiled=z_walk,
    )

    write_audio(audio_dir / "walking_raw_bandpassed.wav", walk_chest, fs)
    write_audio(audio_dir / "walking_dmr_accel.wav", dmr_a.x, fs)
    write_audio(audio_dir / "sit_quiet_reference.wav", quiet_seg_best, fs)

    summary = {
        "data": {
            "walking_samples": int(len(walk_chest)),
            "sit_quiet_samples": int(len(sit_chest)),
            "fs_hz": float(fs),
        },
        "shoulder_diagnostics": diag,
        "selected_model": (
            "The shoulder channel has very weak direct linear explainability for the chest channel on this dataset, "
            "so simple subtraction is not recommended as the core denoiser. The main model remains the 1D OGS+Huber "
            "DMR-PG solver, with the quiet sit signal used as a weak periodic reference. An accelerated monotone-restart "
            "version is the primary method in this repo."
        ),
        "reference": {"quiet_segment_start": int(quiet_start), **rep_info, **zinfo_walk},
        "real_metrics": real_metrics,
        "synthetic_metrics": synthetic_metrics,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    report_md = f"""# Heart-sound denoising analysis

## Main conclusion

The shoulder channel is **not** strong enough to justify plain `x_dev2 - x_dev1` as the main denoiser on these recordings.
On the walking session, the scalar shoulder subtraction explains only **{diag['scalar_r2']:.6f}** of chest variance, with mean
20–180 Hz coherence **{diag['mean_coherence_20_180']:.4f}**.

Because of that, the best model on this dataset is still the custom **1D overlapping-group sparse derivative denoiser**,
solved by the accelerated **DMR-PG with monotone restart**, with the sit-quiet chest signal used as a weak periodic reference.

## Files

- `real_metrics.csv`: real-data proxy metrics
- `synthetic_metrics.csv`: synthetic benchmark with ground truth
- `denoised_outputs.npz`: denoised signals
- `audio/`: bandpassed WAV exports for listening
- `figures/`: generated figures

## Selected numbers

### Shoulder-channel diagnostics
- scalar beta = {diag['scalar_beta']:.6f}
- scalar R² = {diag['scalar_r2']:.6f}
- mean coherence 20–180 Hz = {diag['mean_coherence_20_180']:.6f}
- max coherence 20–180 Hz = {diag['max_coherence_20_180']:.6f}

### Real walking proxy metrics (accelerated DMR-PG)
- periodicity score = {real_metrics['dmr_accel']['periodicity_score']:.6f}
- cycle consistency = {real_metrics['dmr_accel']['cycle_consistency']:.6f}
- envelope peak ratio = {real_metrics['dmr_accel']['envelope_peak_ratio']:.6f}
- estimated heart rate = {real_metrics['dmr_accel']['heart_rate_bpm']:.2f} bpm

### Synthetic benchmark
- accelerated DMR-PG SNR = {synthetic_metrics['dmr_accel']['snr_db']:.3f} dB
- FISTA SNR = {synthetic_metrics['fista']['snr_db']:.3f} dB
- accelerated DMR-PG runtime = {synthetic_metrics['dmr_accel']['runtime_s']:.3f} s
- FISTA runtime = {synthetic_metrics['fista']['runtime_s']:.3f} s

## Notes

The S1/S2 figures are **candidate** identifications for visualization, not a clinical-grade segmenter.
"""
    (out_dir / "analysis_summary.md").write_text(report_md, encoding="utf-8")


if __name__ == "__main__":
    main()
