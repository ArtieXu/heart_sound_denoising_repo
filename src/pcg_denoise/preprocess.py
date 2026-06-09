\
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import scipy.signal as sig


def robust_clip_scale(x: np.ndarray, clip_q: float = 0.995, scale_q: float = 0.99) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Winsorize extreme outliers and scale by a robust amplitude percentile.
    """
    x = np.asarray(x, dtype=np.float64)
    clip_val = float(np.quantile(np.abs(x), clip_q))
    x_clip = np.clip(x, -clip_val, clip_val)
    scale_val = float(np.quantile(np.abs(x_clip), scale_q)) + 1e-12
    return x_clip / scale_val, {"clip_value": clip_val, "scale_value": scale_val}


def bandpass_filter(x: np.ndarray, fs: float, low_hz: float = 25.0, high_hz: float = 150.0, order: int = 4) -> np.ndarray:
    """
    Zero-phase Butterworth bandpass for heart sound isolation.
    """
    if not (0.0 < low_hz < high_hz < fs / 2):
        raise ValueError("Band edges must satisfy 0 < low < high < fs/2")
    sos = sig.butter(order, [low_hz / (fs / 2), high_hz / (fs / 2)], btype="bandpass", output="sos")
    return sig.sosfiltfilt(sos, np.asarray(x, dtype=np.float64))


def preprocess_signal(
    x: np.ndarray,
    fs: float,
    low_hz: float = 25.0,
    high_hz: float = 150.0,
    clip_q: float = 0.995,
    scale_q: float = 0.99,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Robustly clip, scale, and bandpass-filter a 1D PCG signal.
    """
    x_scaled, info = robust_clip_scale(x, clip_q=clip_q, scale_q=scale_q)
    x_bp = bandpass_filter(x_scaled, fs, low_hz=low_hz, high_hz=high_hz)
    info.update({"fs": float(fs), "low_hz": float(low_hz), "high_hz": float(high_hz)})
    return x_bp, info


def signal_envelope(x: np.ndarray, fs: float, lowpass_hz: float = 8.0) -> np.ndarray:
    """
    Hilbert envelope followed by zero-phase lowpass smoothing.
    """
    env = np.abs(sig.hilbert(np.asarray(x, dtype=np.float64)))
    sos = sig.butter(3, lowpass_hz / (fs / 2), btype="lowpass", output="sos")
    return sig.sosfiltfilt(sos, env)
