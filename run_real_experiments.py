from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal as sig
from scipy.io import wavfile

from src.pcg_denoise.algorithms import dmr_ogs_restart
from src.pcg_denoise.dataio import load_session
from src.pcg_denoise.metrics import envelope_peak_ratio, periodicity_proxy
from src.pcg_denoise.plotting import (
    save_spectrogram_pair,
    save_timeseries_stack,
)
from src.pcg_denoise.preprocess import preprocess_signal, signal_envelope
from src.pcg_denoise.reference import cycle_consistency_score


@dataclass(frozen=True)
class SessionSpec:
    session_id: str
    status: str
    path: Path


METHOD_ORDER = ["bandpass_only", "dmr_ogs"]


def discover_sessions(data_dir: Path) -> list[SessionSpec]:
    patterns = [
        ("resting", "sitting quiet", "sit_quiet.npz"),
        ("walking", "walking", "walking.npz"),
        ("speaking", "talking", "talking.npz"),
    ]
    sessions: list[SessionSpec] = []
    for status, folder, filename in patterns:
        paths = sorted((data_dir / folder).rglob(filename))
        for index, path in enumerate(paths, start=1):
            sessions.append(
                SessionSpec(
                    session_id=f"{status}_{index}",
                    status=status,
                    path=path,
                )
            )
    if not sessions:
        raise FileNotFoundError(f"No session NPZ files found below {data_dir}")
    return sessions


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.clip(np.corrcoef(x, y)[0, 1], -1.0, 1.0))


def write_audio(path: Path, x: np.ndarray, fs: float, peak: float | None = None) -> None:
    if peak is None:
        peak = float(np.max(np.abs(x)) + 1e-12)
    wavfile.write(path, int(round(fs)), np.int16(np.clip(x / peak, -1.0, 1.0) * 32767))


def recording_diagnostics(
    chest_raw: np.ndarray,
    chest: np.ndarray,
    fs: float,
) -> Dict[str, float | bool | str]:
    hard_clip_fraction = float(np.mean(np.abs(chest_raw) >= 32767))
    qc_pass = hard_clip_fraction <= 1e-4
    qc_reason = "pass" if qc_pass else "hard ADC clipping in dev2"
    return {
        "duration_s": float(len(chest) / fs),
        "fs_hz": float(fs),
        "dev2_raw_std": float(np.std(chest_raw)),
        "dev2_hard_clip_fraction": hard_clip_fraction,
        "qc_pass": bool(qc_pass),
        "qc_reason": qc_reason,
    }


def run_methods(
    chest: np.ndarray,
    lam_g: float,
    group_size: int,
    eps: float,
    max_iter: int,
) -> tuple[Dict[str, np.ndarray], Dict[str, float | int]]:
    ogs = dmr_ogs_restart(
        chest,
        lam_g=lam_g,
        K=group_size,
        eps=eps,
        max_iter=max_iter,
        tol=1e-6,
    )
    methods = {
        "bandpass_only": chest,
        "dmr_ogs": ogs.x,
    }
    runtime = {
        "dmr_ogs_runtime_s": float(ogs.time_s),
        "dmr_ogs_iterations": int(ogs.iterations),
    }
    return methods, runtime


def segment_metric_rows(
    spec: SessionSpec,
    methods: Dict[str, np.ndarray],
    fs: float,
    segment_s: float,
    qc_pass: bool,
) -> list[dict[str, float | int | str | bool]]:
    segment_len = int(round(segment_s * fs))
    n_segments = len(methods["bandpass_only"]) // segment_len
    rows: list[dict[str, float | int | str | bool]] = []
    for segment_index in range(n_segments):
        lo = segment_index * segment_len
        hi = lo + segment_len
        raw_segment = methods["bandpass_only"][lo:hi]
        raw_envelope = signal_envelope(raw_segment, fs)
        raw_rms = float(np.sqrt(np.mean(raw_segment**2)) + 1e-12)

        for method, signal in methods.items():
            segment = signal[lo:hi]
            envelope = signal_envelope(segment, fs)
            periodicity, heart_hz = periodicity_proxy(segment, fs)
            output_rms = float(np.sqrt(np.mean(segment**2)))
            rows.append(
                {
                    "session_id": spec.session_id,
                    "status": spec.status,
                    "source_file": str(spec.path),
                    "qc_pass": bool(qc_pass),
                    "segment_index": int(segment_index),
                    "start_s": float(lo / fs),
                    "method": method,
                    "periodicity_score": float(periodicity),
                    "cycle_consistency": float(cycle_consistency_score(segment, fs)),
                    "envelope_peak_ratio": float(envelope_peak_ratio(segment, fs)),
                    "heart_rate_bpm": float(60.0 * heart_hz),
                    "output_input_corr": safe_corr(segment, raw_segment),
                    "envelope_input_corr": safe_corr(envelope, raw_envelope),
                    "output_input_rms_ratio": output_rms / raw_rms,
                    "change_rms_ratio": float(
                        np.sqrt(np.mean((segment - raw_segment) ** 2)) / raw_rms
                    ),
                }
            )
    return rows


def choose_representative_segment(
    segment_metrics: pd.DataFrame,
    method: str = "bandpass_only",
) -> int:
    subset = segment_metrics[segment_metrics["method"] == method].copy()
    target = float(subset["cycle_consistency"].median())
    return int((subset["cycle_consistency"] - target).abs().idxmin())


def aggregate_metrics(segment_metrics: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    metric_cols = [
        "periodicity_score",
        "cycle_consistency",
        "envelope_peak_ratio",
        "heart_rate_bpm",
        "output_input_corr",
        "envelope_input_corr",
        "output_input_rms_ratio",
        "change_rms_ratio",
    ]
    rows = []
    for keys, group in segment_metrics.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_segments"] = int(len(group))
        for metric in metric_cols:
            values = group[metric].to_numpy(dtype=np.float64)
            row[f"{metric}_median"] = float(np.nanmedian(values))
            row[f"{metric}_q25"] = float(np.nanquantile(values, 0.25))
            row[f"{metric}_q75"] = float(np.nanquantile(values, 0.75))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_changes(segment_metrics: pd.DataFrame) -> pd.DataFrame:
    metrics = ["periodicity_score", "cycle_consistency"]
    base = segment_metrics[
        segment_metrics["qc_pass"]
        & segment_metrics["method"].isin(["bandpass_only", "dmr_ogs"])
    ]
    wide = base.pivot(
        index=["status", "session_id", "segment_index"],
        columns="method",
        values=metrics,
    )
    rows = []
    for status, group in wide.groupby(level="status"):
        for metric in metrics:
            changes = (
                group[(metric, "dmr_ogs")] - group[(metric, "bandpass_only")]
            ).to_numpy(dtype=np.float64)
            rows.append(
                {
                    "status": status,
                    "metric": metric,
                    "n_segments": int(len(changes)),
                    "median_paired_change": float(np.median(changes)),
                    "mean_paired_change": float(np.mean(changes)),
                    "fraction_improved": float(np.mean(changes > 0.0)),
                }
            )
    return pd.DataFrame(rows)


def save_status_metric_figure(status_metrics: pd.DataFrame, path: Path) -> None:
    metrics = [
        ("periodicity_score_median", "Cardiac periodicity"),
        ("cycle_consistency_median", "Cycle consistency"),
        ("envelope_input_corr_median", "Envelope retention"),
        ("output_input_rms_ratio_median", "RMS retention"),
    ]
    statuses = ["resting", "walking", "speaking"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    x = np.arange(len(statuses))
    width = 0.34
    for ax, (metric, title) in zip(axes.ravel(), metrics):
        for index, method in enumerate(METHOD_ORDER):
            values = []
            for status in statuses:
                selected = status_metrics[
                    (status_metrics["status"] == status)
                    & (status_metrics["method"] == method)
                ]
                values.append(float(selected.iloc[0][metric]) if not selected.empty else np.nan)
            ax.bar(x + (index - 0.5) * width, values, width=width, label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(statuses)
        ax.set_title(title)
        ax.grid(alpha=0.2, axis="y")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Real 2MIC data: median 10 s segment metrics (QC-passing sessions)")
    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_dev2_psd(chest: np.ndarray, fs: float, path: Path, title: str) -> None:
    frequencies, psd = sig.welch(chest, fs=fs, nperseg=4096, noverlap=2048)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.semilogy(frequencies, psd + 1e-15)
    ax.set_xlim(0, 250)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def load_dev2_window(
    npz_path: Path,
    window_index: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    with np.load(npz_path, allow_pickle=True) as data:
        meta = data["meta"].item()
        raw_window = data["x_dev2"][window_index].astype(np.float64)
        info = {
            "window_index": int(data["window_idx"][window_index]),
            "window_start_us": int(data["t0_us"][window_index]),
            "window_end_us": int(data["t1_us"][window_index]),
            "window_duration_s": float(meta["window_duration_s"]),
            "window_step_s": float(meta["window_step_s"]),
        }
    return raw_window, info


def save_speaking_window_timeseries(
    raw_counts: np.ndarray,
    bandpass: np.ndarray,
    denoised: np.ndarray,
    fs: float,
    session_start_s: float,
    window_index: int,
    path: Path,
) -> None:
    time_s = np.arange(len(raw_counts)) / fs
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
    axes[0].plot(time_s, raw_counts, lw=0.75)
    axes[0].set_ylabel("ADC counts")
    axes[0].set_title("Raw dev2")

    axes[1].plot(time_s, bandpass, lw=0.75)
    axes[1].set_ylabel("Normalized")
    axes[1].set_title("Bandpass only (25-150 Hz)")

    axes[2].plot(time_s, denoised, lw=0.75)
    axes[2].set_ylabel("Normalized")
    axes[2].set_title("DMR-OGS")
    filtered_limit = max(
        float(np.max(np.abs(bandpass))),
        float(np.max(np.abs(denoised))),
    ) + 1e-12
    axes[1].set_ylim(-filtered_limit, filtered_limit)
    axes[2].set_ylim(-filtered_limit, filtered_limit)

    for axis in axes:
        axis.grid(alpha=0.2)
    axes[-1].set_xlabel("Time within window (s)")
    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_speaking_window_spectrogram(
    raw_scaled: np.ndarray,
    bandpass: np.ndarray,
    denoised: np.ndarray,
    fs: float,
    session_start_s: float,
    window_index: int,
    path: Path,
) -> None:
    labels = [
        "Raw dev2 (scaled only, no bandpass)",
        "Bandpass only (25-150 Hz)",
        "DMR-OGS",
    ]
    signals = [raw_scaled, bandpass, denoised]
    spectra = []
    for signal in signals:
        frequencies, times, spectrum = sig.spectrogram(
            signal,
            fs=fs,
            nperseg=512,
            noverlap=384,
            scaling="spectrum",
            mode="magnitude",
        )
        mask = frequencies <= 250.0
        spectra.append(
            (
                frequencies[mask],
                times,
                20.0 * np.log10(spectrum[mask] + 1e-8),
            )
        )

    reference_db = float(np.percentile(spectra[0][2], 99.5))
    spectra = [
        (frequencies, times, spectrum_db - reference_db)
        for frequencies, times, spectrum_db in spectra
    ]
    vmax = 0.0
    vmin = -70.0
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for axis, label, (frequencies, times, spectrum_db) in zip(
        axes,
        labels,
        spectra,
    ):
        image = axis.pcolormesh(
            times,
            frequencies,
            spectrum_db,
            shading="auto",
            vmin=vmin,
            vmax=vmax,
        )
        axis.set_ylim(0.0, 250.0)
        axis.set_ylabel("Hz")
        axis.set_title(label)
    axes[-1].set_xlabel("Time within window (s)")
    plt.tight_layout(rect=[0.0, 0.0, 0.90, 1.0])
    color_axis = fig.add_axes([0.92, 0.14, 0.018, 0.72])
    colorbar = fig.colorbar(image, cax=color_axis, label="dB")
    colorbar.set_ticks(np.arange(-70, 1, 10))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_summary(
    out_dir: Path,
    diagnostics: pd.DataFrame,
    status_metrics: pd.DataFrame,
    paired_change_metrics: pd.DataFrame,
    lam_g: float,
    group_size: int,
    segment_s: float,
) -> None:
    lines = [
        "# Real 2MIC three-status experiment",
        "",
        "## Experiment question",
        "",
        "How does the Huber-free DMR-OGS denoiser change the dev2 chest PCG relative to bandpass-only processing on resting, walking, and speaking recordings?",
        "",
        "The real recordings have no clean target. Therefore SNR improvement, clean-signal RMSE, and murmur preservation cannot be claimed from this experiment. Results are reported as signal-quality proxies and input-retention measurements over non-overlapping 10 s segments.",
        "",
        "## Processing",
        "",
        "- input: `dev2` chest PCG only",
        "- preprocessing: robust clipping/scaling, then 25-150 Hz zero-phase Butterworth bandpass",
        f"- DMR-OGS: `lambda_g={lam_g}`, `K={group_size}`, no Huber/reference term",
        f"- aggregation: median and interquartile range over {segment_s:g} s segments",
        "",
        "## Data quality",
        "",
    ]
    for row in diagnostics.itertuples():
        lines.append(
            f"- `{row.session_id}` ({row.status}, {row.duration_s:.1f} s): "
            f"hard-clip={100.0 * row.dev2_hard_clip_fraction:.4f}%, QC={row.qc_reason}"
        )
    lines.extend(
        [
            "",
            "`resting_2` is retained in the per-session files but excluded from the primary status aggregate because dev2 reaches the ADC limits.",
            "",
            "## Primary status results",
            "",
            "| status | method | periodicity | cycle consistency | envelope retention | RMS retention |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in status_metrics.itertuples():
        lines.append(
            f"| {row.status} | {row.method} | {row.periodicity_score_median:.4f} | "
            f"{row.cycle_consistency_median:.4f} | {row.envelope_input_corr_median:.4f} | "
            f"{row.output_input_rms_ratio_median:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Paired DMR-OGS change from bandpass-only",
            "",
            "| status | metric | median change | fraction of segments improved |",
            "|---|---|---:|---:|",
        ]
    )
    for row in paired_change_metrics.itertuples():
        lines.append(
            f"| {row.status} | {row.metric} | {row.median_paired_change:+.4f} | "
            f"{100.0 * row.fraction_improved:.1f}% |"
        )
    lines.extend(
        [
            "",
            "These are descriptive within-recording segment comparisons, not population-level statistics; the data contain only one subject and one or two recordings per status.",
            "",
            "## What can be reported",
            "",
            "- Recording inventory, duration, sampling rate, and the QC exclusion.",
            "- Segment-level periodicity, cycle consistency, envelope retention, RMS retention, and estimated heart-rate distributions.",
            "- Representative before/after waveforms, spectrograms, and audio for each recording.",
            "",
            "## What should not be reported as established",
            "",
            "- Real-data SNR improvement or RMSE: no clean real target exists.",
            "- Clinical S1/S2 or murmur detection accuracy: no expert labels exist for these recordings.",
            "- A claim that lower RMS alone means better denoising.",
            "- Results from `resting_2` as normal resting performance because the chest channel is clipped.",
            "",
            "## Output files",
            "",
            "- `recording_diagnostics.csv`: dev2 recording-level QC",
            "- `segment_metrics.csv`: every method and 10 s segment",
            "- `session_metrics.csv`: per-recording medians and IQRs",
            "- `status_metrics.csv`: QC-passing status-level medians and IQRs",
            "- `status_paired_changes.csv`: paired DMR-OGS minus bandpass changes",
            "- `figures/`: dev2 PSD, representative waveform, spectrogram, and status summaries",
            "- `figures/speaking_1_04_half_window_4s_timeseries.png`: raw, bandpass, and DMR-OGS for the first 4 s of one speaking window",
            "- `figures/speaking_1_05_full_window_8s_spectrogram.png`: corresponding spectrograms",
            "- `speaking_window.json`: selected speaking window and time range",
            "- `audio/`: bandpass-only and DMR-OGS full-session WAV files using the same gain within each recording",
        ]
    )
    (out_dir / "README_real_experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-data denoising experiments on all 2MIC statuses.")
    parser.add_argument("--data-dir", type=Path, default=Path("2MIC"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_real"))
    parser.add_argument("--segment-s", type=float, default=10.0)
    parser.add_argument("--lam-g", type=float, default=0.04)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--max-iter", type=int, default=60)
    args = parser.parse_args()

    out_dir = args.out_dir
    figure_dir = out_dir / "figures"
    audio_dir = out_dir / "audio"
    figure_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    diagnostics_rows = []
    segment_rows = []
    runtime_rows = []

    for spec in discover_sessions(args.data_dir):
        session = load_session(spec.path)
        fs = session.fs
        chest, chest_info = preprocess_signal(session.x_dev2, fs)
        diagnostics = recording_diagnostics(
            session.x_dev2,
            chest,
            fs,
        )
        diagnostics_rows.append(
            {
                "session_id": spec.session_id,
                "status": spec.status,
                "source_file": str(spec.path),
                **diagnostics,
                "dev2_clip_value": chest_info["clip_value"],
                "dev2_scale_value": chest_info["scale_value"],
            }
        )

        methods, runtime = run_methods(
            chest,
            lam_g=args.lam_g,
            group_size=args.group_size,
            eps=args.eps,
            max_iter=args.max_iter,
        )
        runtime_rows.append({"session_id": spec.session_id, **runtime})
        session_rows = segment_metric_rows(
            spec,
            methods,
            fs,
            segment_s=args.segment_s,
            qc_pass=bool(diagnostics["qc_pass"]),
        )
        segment_rows.extend(session_rows)

        session_frame = pd.DataFrame(session_rows)
        representative_row = choose_representative_segment(session_frame)
        representative_segment = int(session_frame.loc[representative_row, "segment_index"])
        segment_len = int(round(args.segment_s * fs))
        lo = representative_segment * segment_len
        hi = lo + segment_len

        save_dev2_psd(
            chest,
            fs,
            figure_dir / f"{spec.session_id}_01_dev2_psd.png",
            title=f"{spec.session_id} ({spec.status}) dev2 PSD",
        )
        save_timeseries_stack(
            [methods[name][lo:hi] for name in METHOD_ORDER],
            METHOD_ORDER,
            fs,
            figure_dir / f"{spec.session_id}_02_representative_timeseries.png",
            start_s=lo / fs,
            share_y=True,
        )
        save_spectrogram_pair(
            methods["bandpass_only"][lo:hi],
            methods["dmr_ogs"][lo:hi],
            fs,
            figure_dir / f"{spec.session_id}_03_spectrogram.png",
            labels=(
                f"{spec.session_id}: bandpass only",
                f"{spec.session_id}: Huber-free DMR-OGS",
            ),
        )
        if spec.session_id == "speaking_1":
            step_s = float(session.meta["window_step_s"])
            window_index = int(round((lo / fs) / step_s))
            raw_window, window_info = load_dev2_window(spec.path, window_index)
            window_len = len(raw_window)
            raw_signal = raw_window
            bandpass_signal = methods["bandpass_only"][lo : lo + window_len]
            denoised_signal = methods["dmr_ogs"][lo : lo + window_len]
            raw_scaled = (
                np.clip(
                    raw_signal,
                    -float(chest_info["clip_value"]),
                    float(chest_info["clip_value"]),
                )
                / float(chest_info["scale_value"])
            )
            half_len = int(round(4.0 * fs))
            save_speaking_window_timeseries(
                raw_signal[:half_len],
                bandpass_signal[:half_len],
                denoised_signal[:half_len],
                fs,
                session_start_s=lo / fs,
                window_index=window_index,
                path=figure_dir / "speaking_1_04_half_window_4s_timeseries.png",
            )
            save_speaking_window_spectrogram(
                raw_scaled,
                bandpass_signal,
                denoised_signal,
                fs,
                session_start_s=lo / fs,
                window_index=window_index,
                path=figure_dir / "speaking_1_05_full_window_8s_spectrogram.png",
            )
            with open(
                out_dir / "speaking_window.json",
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    {
                        "session_id": spec.session_id,
                        "source_file": str(spec.path),
                        "channel": "dev2",
                        "selection_rule": (
                            "NPZ window beginning at the representative "
                            "10 s speaking segment"
                        ),
                        "session_start_s": float(lo / fs),
                        "shown_duration_s": 8.0,
                        "shown_range": "complete 8 s NPZ window",
                        "raw_timeseries_units": "ADC counts",
                        "raw_spectrogram_processing": (
                            "robust scale only; no bandpass"
                        ),
                        **window_info,
                    },
                    handle,
                    indent=2,
                )
        shared_audio_peak = float(np.max(np.abs(methods["bandpass_only"])) + 1e-12)
        write_audio(
            audio_dir / f"{spec.session_id}_bandpass_only.wav",
            methods["bandpass_only"],
            fs,
            peak=shared_audio_peak,
        )
        write_audio(
            audio_dir / f"{spec.session_id}_dmr_ogs.wav",
            methods["dmr_ogs"],
            fs,
            peak=shared_audio_peak,
        )

    diagnostics_frame = pd.DataFrame(diagnostics_rows)
    segment_frame = pd.DataFrame(segment_rows)
    runtime_frame = pd.DataFrame(runtime_rows)
    session_metrics = aggregate_metrics(segment_frame, ["session_id", "status", "qc_pass", "method"])
    included_segments = segment_frame[segment_frame["qc_pass"]].copy()
    status_metrics = aggregate_metrics(included_segments, ["status", "method"])
    paired_change_metrics = paired_changes(segment_frame)

    diagnostics_frame.to_csv(out_dir / "recording_diagnostics.csv", index=False)
    runtime_frame.to_csv(out_dir / "runtime_metrics.csv", index=False)
    segment_frame.to_csv(out_dir / "segment_metrics.csv", index=False)
    session_metrics.to_csv(out_dir / "session_metrics.csv", index=False)
    status_metrics.to_csv(out_dir / "status_metrics.csv", index=False)
    paired_change_metrics.to_csv(out_dir / "status_paired_changes.csv", index=False)
    save_status_metric_figure(status_metrics, figure_dir / "00_status_metric_summary.png")

    summary = {
        "experiment": "real 2MIC resting/walking/speaking denoising",
        "input_channel": "dev2 only",
        "clean_ground_truth_available": False,
        "primary_method": "Huber-free DMR-OGS",
        "parameters": {
            "preprocess_band_hz": [25.0, 150.0],
            "lam_g": args.lam_g,
            "K": args.group_size,
            "eps": args.eps,
            "max_iter": args.max_iter,
            "segment_s": args.segment_s,
        },
        "qc_exclusion_rule": "exclude session from primary aggregate if dev2 hard-clip fraction > 1e-4",
        "diagnostics": diagnostics_frame.to_dict(orient="records"),
        "status_metrics": status_metrics.to_dict(orient="records"),
    }
    with open(out_dir / "summary_real.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    write_summary(
        out_dir,
        diagnostics_frame,
        status_metrics,
        paired_change_metrics,
        lam_g=args.lam_g,
        group_size=args.group_size,
        segment_s=args.segment_s,
    )
    print(f"Wrote real-data experiment results to {out_dir}")


if __name__ == "__main__":
    main()
