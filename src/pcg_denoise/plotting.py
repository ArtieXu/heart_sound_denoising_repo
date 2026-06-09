\
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as sig


def save_timeseries_stack(
    signals: Sequence[np.ndarray],
    titles: Sequence[str],
    fs: float,
    path: str | Path,
    start_s: float = 0.0,
    share_y: bool = False,
) -> None:
    n = len(signals)
    t = np.arange(len(signals[0])) / fs + start_s
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.3 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for ax, x, title in zip(axes, signals, titles):
        ax.plot(t, x, lw=0.8)
        ax.set_title(title)
        ax.grid(alpha=0.2)
    if share_y:
        limit = max(float(np.max(np.abs(x))) for x in signals) + 1e-12
        for ax in axes:
            ax.set_ylim(-limit, limit)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_psd_and_coherence(x1: np.ndarray, x2: np.ndarray, fs: float, path: str | Path, title_prefix: str = "") -> None:
    f1, p1 = sig.welch(x1, fs=fs, nperseg=4096, noverlap=2048)
    f2, p2 = sig.welch(x2, fs=fs, nperseg=4096, noverlap=2048)
    fc, coh = sig.coherence(x1, x2, fs=fs, nperseg=4096, noverlap=2048)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].semilogy(f1, p1 + 1e-15, label="shoulder")
    axes[0].semilogy(f2, p2 + 1e-15, label="chest")
    axes[0].set_title(f"{title_prefix} PSD")
    axes[0].set_ylabel("PSD")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(fc, coh)
    axes[1].set_title(f"{title_prefix} magnitude-squared coherence")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Coherence")
    axes[1].set_xlim(0, 250)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_solver_convergence(curves: Dict[str, Tuple[np.ndarray, np.ndarray]], path: str | Path) -> None:
    """
    curves[name] = (iter_times, objective)
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, (times, obj) in curves.items():
        ax.plot(times, obj, label=name)
    ax.set_xlabel("Wall time (s)")
    ax.set_ylabel("Objective")
    ax.set_title("Solver convergence")
    ax.grid(alpha=0.25)
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_method_bars(metric_table: Dict[str, Dict[str, float]], metric_names: Sequence[str], path: str | Path, title: str) -> None:
    methods = list(metric_table.keys())
    x = np.arange(len(methods))
    width = 0.8 / len(metric_names)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, metric in enumerate(metric_names):
        vals = [metric_table[m][metric] for m in methods]
        ax.bar(x + (i - (len(metric_names) - 1) / 2) * width, vals, width=width, label=metric)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20)
    ax.set_title(title)
    ax.grid(alpha=0.2, axis="y")
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_spectrogram_pair(x1: np.ndarray, x2: np.ndarray, fs: float, path: str | Path, labels: Tuple[str, str]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    spectra = []
    for x in [x1, x2]:
        f, t, sxx = sig.spectrogram(x, fs=fs, nperseg=512, noverlap=384, scaling="spectrum", mode="magnitude")
        mask = f <= 250
        spectra.append((f, t, mask, 20 * np.log10(sxx[mask] + 1e-8)))
    reference_db = spectra[0][3]
    vmax = float(np.percentile(reference_db, 99.5))
    vmin = vmax - 60.0
    for ax, (f, t, mask, spectrum_db), label in zip(axes, spectra, labels):
        im = ax.pcolormesh(
            t,
            f[mask],
            spectrum_db,
            shading="gouraud",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_ylabel("Hz")
        ax.set_title(label)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout(rect=[0.0, 0.0, 0.90, 1.0])
    color_axis = fig.add_axes([0.92, 0.15, 0.018, 0.70])
    fig.colorbar(im, cax=color_axis, label="dB (shared scale)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_s1s2_figure(x: np.ndarray, env: np.ndarray, s1: np.ndarray, s2: np.ndarray, fs: float, path: str | Path, title: str) -> None:
    t = np.arange(len(x)) / fs
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    axes[0].plot(t, x, lw=0.8)
    axes[0].set_title(title)
    axes[0].grid(alpha=0.2)

    axes[1].plot(t, env, lw=1.0, label="envelope")
    if len(s1):
        axes[1].plot(s1 / fs, env[s1], "ro", ms=4, label="candidate S1")
    if len(s2):
        axes[1].plot(s2 / fs, env[s2], "go", ms=4, label="candidate S2")
    axes[1].grid(alpha=0.2)
    axes[1].legend()
    axes[1].set_xlabel("Time (s)")
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
