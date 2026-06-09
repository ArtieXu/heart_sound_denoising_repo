\
from __future__ import annotations

from typing import Dict

import numpy as np
import scipy.signal as sig

from .preprocess import signal_envelope
from .reference import estimate_period_env_band


def candidate_s1_s2(x: np.ndarray, fs: float) -> Dict[str, np.ndarray | float]:
    """
    Heuristic S1/S2 detector for visualization.

    This is not a clinical-grade segmenter. It is intended for quick
    diagnostics and figure generation on denoised PCG signals.
    """
    x = np.asarray(x, dtype=np.float64)
    env = signal_envelope(x, fs, lowpass_hz=8.0)
    period_s = estimate_period_env_band(x, fs, fmin=0.6, fmax=1.4)

    med = float(np.median(env))
    q95 = float(np.quantile(env, 0.95))
    fine_peaks, _ = sig.find_peaks(
        env,
        distance=max(1, int(0.08 * fs)),
        height=med + 0.15 * (q95 - med),
        prominence=max(1e-12, 0.03 * (q95 - med)),
    )
    anchor_peaks, _ = sig.find_peaks(
        env,
        distance=max(1, int(0.6 * period_s * fs)),
        height=med + 0.20 * (q95 - med),
        prominence=max(1e-12, 0.05 * (q95 - med)),
    )

    s1 = []
    s2 = []
    for p in anchor_peaks:
        cand = fine_peaks[(fine_peaks > p + int(0.08 * period_s * fs)) & (fine_peaks < p + int(0.45 * period_s * fs))]
        s1.append(int(p))
        if len(cand):
            s2.append(int(cand[np.argmax(env[cand])]))

    s1_arr = np.asarray(s1, dtype=int)
    s2_arr = np.asarray(s2, dtype=int)
    hr_bpm = float(60.0 / np.median(np.diff(s1_arr) / fs)) if len(s1_arr) > 1 else float("nan")
    return {"env": env, "s1": s1_arr, "s2": s2_arr, "period_s": float(period_s), "hr_bpm": hr_bpm}
