\
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .preprocess import signal_envelope
from .reference import cycle_consistency_score, estimate_period_env_band


def snr_db(clean: np.ndarray, estimate: np.ndarray) -> float:
    clean = np.asarray(clean, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    num = np.mean(clean * clean)
    den = np.mean((clean - estimate) ** 2) + 1e-12
    return float(10.0 * np.log10(num / den))


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(np.asarray(x), np.asarray(y))[0, 1])


def periodicity_proxy(x: np.ndarray, fs: float, fmin: float = 0.6, fmax: float = 1.4) -> Tuple[float, float]:
    """
    Fraction of envelope-band power concentrated at the dominant cardiac-cycle frequency.
    """
    env = signal_envelope(x, fs, lowpass_hz=8.0)
    down = max(1, int(round(fs / 100.0)))
    env_ds = env[::down]
    fs_ds = fs / down
    from scipy import signal as sig

    sos = sig.butter(3, [fmin / (fs_ds / 2), fmax / (fs_ds / 2)], btype="bandpass", output="sos")
    env_bp = sig.sosfiltfilt(sos, env_ds)
    f, pxx = sig.welch(env_bp, fs=fs_ds, nperseg=min(len(env_bp), 4096))
    mask = (f >= fmin) & (f <= fmax)
    peak = float(np.max(pxx[mask]))
    total = float(np.sum(pxx[mask]) + 1e-12)
    peak_f = float(f[mask][np.argmax(pxx[mask])])
    return peak / total, peak_f


def envelope_peak_ratio(x: np.ndarray, fs: float) -> float:
    env = signal_envelope(x, fs, lowpass_hz=8.0)
    return float(np.quantile(env, 0.95) / (np.median(env) + 1e-12))


def summarize_real_metrics(methods: Dict[str, np.ndarray], shoulder: np.ndarray, fs: float) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for name, x in methods.items():
        periodicity, heart_hz = periodicity_proxy(x, fs)
        summary[name] = {
            "periodicity_score": float(periodicity),
            "heart_rate_hz": float(heart_hz),
            "heart_rate_bpm": float(60.0 * heart_hz),
            "cycle_consistency": float(cycle_consistency_score(x, fs)),
            "envelope_peak_ratio": float(envelope_peak_ratio(x, fs)),
            "shoulder_corr": float(correlation(x, shoulder)),
        }
    return summary


def summarize_synthetic_metrics(methods: Dict[str, np.ndarray], clean: np.ndarray) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for name, x in methods.items():
        summary[name] = {
            "snr_db": float(snr_db(clean, x)),
            "corr": float(correlation(clean, x)),
            "rmse": float(np.sqrt(np.mean((clean - x) ** 2))),
        }
    return summary
