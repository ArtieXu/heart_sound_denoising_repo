\
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import scipy.signal as sig

from .preprocess import signal_envelope


def estimate_period_env_band(x: np.ndarray, fs: float, fmin: float = 0.6, fmax: float = 1.4) -> float:
    """
    Estimate the dominant cardiac-cycle period from the envelope spectrum.
    """
    env = signal_envelope(x, fs, lowpass_hz=8.0)
    down = max(1, int(round(fs / 100.0)))
    env_ds = sig.resample_poly(env, up=1, down=down)
    fs_ds = fs / down
    sos = sig.butter(3, [fmin / (fs_ds / 2), fmax / (fs_ds / 2)], btype="bandpass", output="sos")
    env_bp = sig.sosfiltfilt(sos, env_ds)
    nperseg = min(len(env_bp), 8192)
    f, pxx = sig.welch(env_bp, fs=fs_ds, nperseg=nperseg)
    mask = (f >= fmin) & (f <= fmax)
    if not np.any(mask):
        raise ValueError("No frequencies inside requested band.")
    f0 = float(f[mask][np.argmax(pxx[mask])])
    return 1.0 / f0


def cycle_consistency_score(x: np.ndarray, fs: float, fmin: float = 0.6, fmax: float = 1.4) -> float:
    """
    Proxy for beat-to-beat repeatability.

    The signal is segmented using a fixed period estimated from the envelope
    spectrum. The score is the best median pairwise correlation across a small
    grid of phase offsets.
    """
    period_s = estimate_period_env_band(x, fs, fmin=fmin, fmax=fmax)
    L = max(8, int(round(period_s * fs)))
    best = -np.inf
    n_offsets = min(40, L)
    for off in np.linspace(0, L - 1, n_offsets, dtype=int):
        ncyc = (len(x) - off) // L
        if ncyc < 4:
            continue
        arr = x[off : off + ncyc * L].reshape(ncyc, L)
        energy = np.sum(arr * arr, axis=1)
        idx = np.argsort(energy)[-min(20, len(energy)) :]
        sub = arr[idx]
        sub0 = sub - sub.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(sub0, axis=1) + 1e-12
        C = (sub0 @ sub0.T) / (norms[:, None] * norms[None, :])
        mask = ~np.eye(len(C), dtype=bool)
        score = float(np.median(C[mask]))
        best = max(best, score)
    return float(best) if np.isfinite(best) else float("nan")


def choose_representative_cycle(
    x_ref: np.ndarray,
    fs: float,
    fmin: float = 0.6,
    fmax: float = 1.4,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Pick one representative cycle from a quiet reference segment.

    A fixed cardiac period is estimated from the envelope. Among a grid of
    phase offsets, the function chooses a high-energy cycle whose waveform has
    the largest median correlation to other high-energy cycles.
    """
    period_s = estimate_period_env_band(x_ref, fs, fmin=fmin, fmax=fmax)
    L = max(8, int(round(period_s * fs)))
    best_score = -np.inf
    best_cycle: np.ndarray | None = None
    best_offset = 0

    n_offsets = min(60, L)
    for off in np.linspace(0, L - 1, n_offsets, dtype=int):
        ncyc = (len(x_ref) - off) // L
        if ncyc < 6:
            continue
        arr = x_ref[off : off + ncyc * L].reshape(ncyc, L)
        energy = np.sum(arr * arr, axis=1)
        idx = np.argsort(energy)[-min(20, len(energy)) :]
        sub = arr[idx]
        sub0 = sub - sub.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(sub0, axis=1) + 1e-12
        C = (sub0 @ sub0.T) / (norms[:, None] * norms[None, :])
        np.fill_diagonal(C, 0.0)
        j = int(np.argmax(np.median(C, axis=1)))
        score = float(np.median(C[j]))
        if score > best_score:
            best_score = score
            best_offset = int(off)
            best_cycle = sub[j].copy()

    if best_cycle is None:
        best_cycle = x_ref[:L].copy()
    return best_cycle, {"period_s": period_s, "cycle_len": int(L), "offset": int(best_offset), "score": float(best_score)}


def build_reference_from_cycle(
    cycle: np.ndarray,
    target_signal: np.ndarray,
    fs: float,
    fmin: float = 0.6,
    fmax: float = 1.4,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Tile a quiet-environment reference cycle across a target signal.

    The reference cycle is resampled to the target cardiac period and then
    phase-shifted on a coarse grid to maximize envelope correlation.
    """
    target_period_s = estimate_period_env_band(target_signal, fs, fmin=fmin, fmax=fmax)
    L_t = max(8, int(round(target_period_s * fs)))
    cycle_rs = sig.resample(np.asarray(cycle, dtype=np.float64), L_t)
    n_rep = int(np.ceil((len(target_signal) + L_t) / L_t))
    ref_long = np.tile(cycle_rs, n_rep)

    env_t = signal_envelope(target_signal, fs, lowpass_hz=8.0)
    best_corr = -np.inf
    best_offset = 0
    best_ref: np.ndarray | None = None
    n_offsets = min(50, L_t)
    for off in np.linspace(0, L_t - 1, n_offsets, dtype=int):
        z = ref_long[off : off + len(target_signal)]
        env_z = signal_envelope(z, fs, lowpass_hz=8.0)
        c = float(np.corrcoef(env_t, env_z)[0, 1])
        if c > best_corr:
            best_corr = c
            best_offset = int(off)
            best_ref = z.copy()

    if best_ref is None:
        best_ref = ref_long[: len(target_signal)].copy()

    env = signal_envelope(best_ref, fs, lowpass_hz=8.0)
    w = env / (float(np.quantile(env, 0.95)) + 1e-12)
    w = np.clip(w, 0.1, 1.0)
    info = {
        "target_period_s": float(target_period_s),
        "cycle_len": int(L_t),
        "phase_corr": float(best_corr),
        "phase_offset": int(best_offset),
    }
    return best_ref, w, info
