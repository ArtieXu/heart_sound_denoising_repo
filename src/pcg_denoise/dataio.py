\
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np


@dataclass
class SessionData:
    """Container for one aligned recording session."""
    x_dev1: np.ndarray
    x_dev2: np.ndarray
    fs: float
    meta: Dict[str, Any]


def reconstruct_continuous(x_windows: np.ndarray, step_samples: int) -> np.ndarray:
    """
    Reconstruct a continuous signal from overlapping windows with fixed step.

    The input windows are assumed to be aligned and equally spaced. The first
    window is kept in full, and each later window contributes only its final
    `step_samples` samples.
    """
    if x_windows.ndim != 2:
        raise ValueError("x_windows must be a 2D array of shape (n_windows, win_len)")
    n_windows, win_len = x_windows.shape
    if step_samples <= 0 or step_samples > win_len:
        raise ValueError("step_samples must be in [1, win_len]")
    out = np.empty(win_len + (n_windows - 1) * step_samples, dtype=x_windows.dtype)
    out[:win_len] = x_windows[0]
    for i in range(1, n_windows):
        a = win_len + (i - 1) * step_samples
        b = win_len + i * step_samples
        out[a:b] = x_windows[i, -step_samples:]
    return out


def load_session(npz_path: str | Path) -> SessionData:
    """
    Load one session npz file and reconstruct continuous x_dev1/x_dev2 signals.

    Expected keys:
        x_dev1, x_dev2, meta
    """
    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=True) as data:
        meta = data["meta"].item()
        fs = float(meta["sample_rate_hz"])
        step_samples = int(round(float(meta["window_step_s"]) * fs))
        x_dev1 = reconstruct_continuous(data["x_dev1"], step_samples)
        x_dev2 = reconstruct_continuous(data["x_dev2"], step_samples)
    return SessionData(x_dev1=x_dev1.astype(np.float64), x_dev2=x_dev2.astype(np.float64), fs=fs, meta=meta)
