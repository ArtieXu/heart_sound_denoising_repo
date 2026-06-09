from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal as sig


def save_synthetic_timeseries(case, methods: Dict[str, np.ndarray], path: str | Path, tlim=(2.0, 5.5)) -> None:
    fs = case.fs
    lo, hi = int(tlim[0] * fs), int(tlim[1] * fs)
    names = ["clean_target", "noisy"] + list(methods.keys())
    signals = [case.clean_target, case.noisy] + [methods[k] for k in methods]
    fig, axes = plt.subplots(len(signals), 1, figsize=(10, 1.45 * len(signals)), sharex=True)
    t = case.t[lo:hi]
    for ax, name, x in zip(axes, names, signals):
        ax.plot(t, x[lo:hi], lw=0.8)
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Synthetic {case.meta['anomaly']} + {case.meta['noise_kind']} waveform comparison", y=0.995)
    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_simple_murmur_waveform(
    case,
    dmr_ogs: np.ndarray,
    path: str | Path,
) -> None:
    labels = ["Clean target", "Raw noisy", "Bandpass", "DMR-PG"]
    signals = [case.clean_target, case.raw_noisy, case.noisy, dmr_ogs]
    fig, axes = plt.subplots(4, 1, figsize=(11, 7), sharex=True)
    time_s = case.t
    processed_limit = max(
        float(np.max(np.abs(case.clean_target))),
        float(np.max(np.abs(case.noisy))),
        float(np.max(np.abs(dmr_ogs))),
    ) + 1e-12
    murmur_mask = np.asarray(case.masks["diagnostic"], dtype=bool)
    changes = np.diff(np.r_[False, murmur_mask, False].astype(np.int8))
    interval_starts = np.flatnonzero(changes == 1)
    interval_ends = np.flatnonzero(changes == -1)
    diagnostic_envelope = np.abs(sig.hilbert(case.diagnostic_component))
    murmur_peaks = [
        start + int(np.argmax(diagnostic_envelope[start:end]))
        for start, end in zip(interval_starts, interval_ends)
    ]

    for index, (axis, label, signal) in enumerate(zip(axes, labels, signals)):
        axis.plot(time_s, signal, lw=0.75)
        axis.set_title(label)
        axis.grid(alpha=0.2)
        if index != 1:
            axis.set_ylim(-processed_limit, processed_limit)
        for interval_index, (start, end) in enumerate(
            zip(interval_starts, interval_ends)
        ):
            axis.axvspan(
                time_s[start],
                time_s[min(end, len(time_s) - 1)],
                color="tab:orange",
                alpha=0.08,
                linewidth=0,
            )
            peak = murmur_peaks[interval_index]
            axis.plot(
                time_s[peak],
                signal[peak],
                marker="D",
                ms=4.5,
                color="crimson",
                markeredgecolor="white",
                markeredgewidth=0.5,
                linestyle="none",
                label="Murmur peak" if index == 0 and interval_index == 0 else None,
            )
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Murmur Denoising")
    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_synthetic_spectrogram_stack(case, methods: Dict[str, np.ndarray], path: str | Path) -> None:
    labels = ["Clean target", "Noisy input"] + list(methods.keys())
    signals = [case.clean_target, case.noisy] + [methods[k] for k in methods]
    fig, axes = plt.subplots(len(signals), 1, figsize=(10, 1.6 * len(signals)), sharex=True)
    # Shared scale anchored to noisy input.
    f, t, sxx = sig.spectrogram(case.noisy, fs=case.fs, nperseg=256, noverlap=192, scaling="spectrum", mode="magnitude")
    mask = f <= 250
    sdb_noisy = 20.0 * np.log10(sxx[mask] + 1e-9)
    vmax = float(np.percentile(sdb_noisy, 99.5))
    vmin = vmax - 60.0
    for ax, label, x in zip(axes, labels, signals):
        f, tt, sxx = sig.spectrogram(x, fs=case.fs, nperseg=256, noverlap=192, scaling="spectrum", mode="magnitude")
        mask = f <= 250
        sdb = 20.0 * np.log10(sxx[mask] + 1e-9)
        im = ax.pcolormesh(tt, f[mask], sdb, shading="auto", vmin=vmin, vmax=vmax)
        ax.set_ylim(0, 250)
        ax.set_ylabel("Hz")
        ax.set_title(label, fontsize=9)
    axes[-1].set_xlabel("Time (s)")
    fig.colorbar(im, ax=axes, shrink=0.98, pad=0.01, label="dB")
    fig.suptitle(f"Synthetic {case.meta['anomaly']} preservation under denoising", y=0.995)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_metric_bars(df: pd.DataFrame, path: str | Path, scenario: str) -> None:
    keep = ["snr_improvement_db", "diagnostic_corr", "diagnostic_envelope_corr", "transient_preservation"]
    methods = list(df["method"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, metric in zip(axes.ravel(), keep):
        ax.bar(methods, df[metric].astype(float))
        ax.set_title(metric.replace("_", " "))
        ax.tick_params(axis="x", rotation=25)
        ax.grid(alpha=0.2, axis="y")
    fig.suptitle(f"Synthetic metrics: {scenario}")
    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_pareto_plot(df: pd.DataFrame, best_row: pd.Series, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = df["weighted_score"].astype(float)
    sizes = 50 + 180 * df["transient_preservation"].fillna(0).astype(float)
    sc = ax.scatter(df["snr_improvement_db"], df["diagnostic_corr"], c=colors, s=sizes, alpha=0.75)
    pareto = df[df["pareto"]]
    ax.scatter(pareto["snr_improvement_db"], pareto["diagnostic_corr"], facecolors="none", edgecolors="black", s=110, label="Pareto")
    ax.scatter([best_row["snr_improvement_db"]], [best_row["diagnostic_corr"]], marker="*", s=240, label="selected")
    ax.set_xlabel("SNR improvement (dB)")
    ax.set_ylabel("Murmur waveform correlation")
    ax.set_title("Hyperparameter calibration Pareto view")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.colorbar(sc, ax=ax, label="weighted score")
    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_convergence_plot(curves: Dict[str, tuple[np.ndarray, np.ndarray]], path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (times, obj) in curves.items():
        ax.plot(times, obj, lw=1.8, label=name)
    ax.set_xlabel("Wall time (s)")
    ax.set_ylabel("Objective value")
    ax.set_title("Synthetic benchmark: objective convergence")
    ax.grid(alpha=0.25)
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
