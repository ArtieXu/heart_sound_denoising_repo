from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import scipy.signal as sig

from .murmur import (
    MurmurConfig,
    grade_relative_rms,
    load_murmur_profile,
    murmur_envelope,
    murmur_interval,
    synthesize_murmur_texture,
)
from .preprocess import bandpass_filter


@dataclass
class SyntheticPCG:
    """Single-channel synthetic PCG with known clean and diagnostic components."""

    fs: float
    t: np.ndarray
    clean_normal: np.ndarray
    diagnostic_component: np.ndarray
    clean_target: np.ndarray
    noise_component: np.ndarray
    raw_noisy: np.ndarray
    noisy: np.ndarray
    masks: Dict[str, np.ndarray]
    meta: Dict[str, Any]


def _gabor(t: np.ndarray, center: float, freq: float, sigma: float, amp: float, phase: float = 0.0) -> np.ndarray:
    return amp * np.exp(-0.5 * ((t - center) / sigma) ** 2) * np.sin(2.0 * np.pi * freq * (t - center) + phase)


def _add_interval_mask(mask: np.ndarray, t: np.ndarray, lo: float, hi: float) -> None:
    mask[(t >= lo) & (t <= hi)] = True


def generate_clean_pcg(
    fs: float = 1000.0,
    duration_s: float = 10.0,
    heart_rate_bpm: float = 75.0,
    anomaly: str = "murmur",
    seed: int = 0,
    murmur_config: MurmurConfig | None = None,
    murmur_profile: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray], Dict[str, Any]]:
    """Generate normal S1/S2 and a separately observable diagnostic component."""

    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=np.float64) / fs
    period = 60.0 / heart_rate_bpm
    config = murmur_config or MurmurConfig()
    if anomaly == "murmur" and murmur_profile is None:
        murmur_profile = load_murmur_profile()

    clean_normal = np.zeros(n, dtype=np.float64)
    diagnostic = np.zeros(n, dtype=np.float64)
    s1_mask = np.zeros(n, dtype=bool)
    s2_mask = np.zeros(n, dtype=bool)
    anomaly_mask = np.zeros(n, dtype=bool)
    beat_mask = np.zeros(n, dtype=bool)
    events: list[tuple[float, float]] = []

    beat_starts = np.arange(0.25, duration_s - 0.2, period)
    for t0 in beat_starts:
        jitter = rng.normal(0.0, 0.008)
        s1 = t0 + jitter
        s2 = t0 + 0.34 * period + rng.normal(0.0, 0.006)
        amp = 1.0 + 0.08 * rng.normal()
        clean_normal += _gabor(t, s1, freq=42.0 + 3.0 * rng.normal(), sigma=0.026, amp=0.95 * amp)
        clean_normal += _gabor(t, s1 + 0.018, freq=68.0, sigma=0.018, amp=0.42 * amp, phase=0.4)
        clean_normal += _gabor(t, s2, freq=58.0 + 3.0 * rng.normal(), sigma=0.021, amp=0.70 * amp, phase=0.2)
        clean_normal += _gabor(t, s2 + 0.014, freq=90.0, sigma=0.014, amp=0.26 * amp, phase=-0.6)
        _add_interval_mask(s1_mask, t, s1 - 0.06, s1 + 0.08)
        _add_interval_mask(s2_mask, t, s2 - 0.05, s2 + 0.07)
        _add_interval_mask(beat_mask, t, s1 - 0.08, s2 + 0.09)
        events.append((s1, s2))

    for i, (s1, s2) in enumerate(events):
        next_s1 = events[i + 1][0] if i + 1 < len(events) else min(duration_s, s1 + period)
        if anomaly == "murmur":
            lo, hi = murmur_interval(s1, s2, next_s1, config.timing)
            idx = (t >= lo) & (t <= hi)
            count = int(np.sum(idx))
            if count:
                texture = synthesize_murmur_texture(count, fs, config, rng, murmur_profile)
                shaped = texture * murmur_envelope(count, config.shape, config.envelope_power)
                shaped /= np.sqrt(np.mean(shaped * shaped)) + 1e-12
                heart_idx = ((t >= s1 - 0.06) & (t <= s1 + 0.08)) | ((t >= s2 - 0.05) & (t <= s2 + 0.07))
                heart_rms = np.sqrt(np.mean(clean_normal[heart_idx] ** 2)) + 1e-12
                beat_scale = grade_relative_rms(murmur_profile, config.grade) * heart_rms
                beat_scale *= max(0.65, 1.0 + 0.12 * rng.normal())
                diagnostic[idx] += beat_scale * shaped
                anomaly_mask[idx] = True
        elif anomaly == "s3":
            center = s2 + 0.13
            diagnostic += _gabor(t, center, freq=32.0, sigma=0.035, amp=0.34)
            _add_interval_mask(anomaly_mask, t, center - 0.08, center + 0.08)
        elif anomaly == "s4":
            center = s1 - 0.12
            if center > 0:
                diagnostic += _gabor(t, center, freq=34.0, sigma=0.035, amp=0.28)
                _add_interval_mask(anomaly_mask, t, center - 0.08, center + 0.08)
        elif anomaly != "none":
            raise ValueError(f"Unknown anomaly type: {anomaly}")

    clean_target = clean_normal + diagnostic
    scale = np.quantile(np.abs(clean_target), 0.995) + 1e-12
    clean_normal = clean_normal / scale
    diagnostic = diagnostic / scale
    clean_target = clean_normal + diagnostic

    masks = {
        "s1": s1_mask,
        "s2": s2_mask,
        "cardiac_transient": s1_mask | s2_mask,
        "diagnostic": anomaly_mask,
        "beat": beat_mask | anomaly_mask,
        "background": ~(s1_mask | s2_mask | anomaly_mask),
    }
    meta: Dict[str, Any] = {
        "heart_rate_bpm": float(heart_rate_bpm),
        "period_s": float(period),
        "anomaly": anomaly,
        "duration_s": float(duration_s),
    }
    if anomaly == "murmur":
        meta.update(
            {
                "murmur_timing": config.timing,
                "murmur_shape": config.shape,
                "murmur_pitch": config.pitch,
                "murmur_quality": config.quality,
                "murmur_grade": int(config.grade),
                "murmur_model": "CirCor-fitted AR/LPC texture",
            }
        )
    return t, clean_normal, diagnostic, clean_target, masks, meta


def generate_noise(
    fs: float,
    n: int,
    kind: str = "speech_motion",
    seed: int = 1,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generate single-channel additive interference."""

    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / fs
    if kind == "white":
        noise = rng.standard_normal(n)
    elif kind == "speech_motion":
        raw = rng.standard_normal(n)
        hi = min(300.0, 0.85 * (fs / 2))
        lo = min(45.0, 0.5 * hi)
        sos = sig.butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="bandpass", output="sos")
        carrier = sig.sosfiltfilt(sos, raw)
        env_raw = rng.standard_normal(n)
        sos_env = sig.butter(3, 5.0 / (fs / 2), btype="lowpass", output="sos")
        env = np.abs(sig.sosfiltfilt(sos_env, env_raw))
        env = 0.35 + 0.65 * env / (np.quantile(env, 0.95) + 1e-12)
        impulses = (rng.random(n) < 0.008).astype(float) * rng.normal(0, 1.0, n)
        kernel = np.exp(-np.arange(max(2, int(0.18 * fs))) / (0.035 * fs))
        noise = carrier * env + 0.8 * np.convolve(impulses, kernel, mode="same")
    elif kind == "walking_impulse":
        cadence = 1.85
        steps = np.sin(2.0 * np.pi * cadence * t) > 0.97
        impulse = steps.astype(float) * (0.5 + 0.5 * rng.random(n))
        impulse += (rng.random(n) < 0.004).astype(float) * rng.normal(0, 1.5, n)
        kernel = np.exp(-np.arange(max(2, int(0.25 * fs))) / (0.05 * fs))
        impact = np.convolve(impulse, kernel, mode="same")
        raw = 0.35 * rng.standard_normal(n) + impact
        hi = min(250.0, 0.85 * (fs / 2))
        sos = sig.butter(4, [20.0 / (fs / 2), hi / (fs / 2)], btype="bandpass", output="sos")
        noise = sig.sosfiltfilt(sos, raw)
    else:
        raise ValueError(f"Unknown noise kind: {kind}")
    return noise / (np.std(noise) + 1e-12), {"noise_kind": kind}


def make_synthetic_case(
    anomaly: str = "murmur",
    noise_kind: str = "speech_motion",
    snr_db: float = -2.0,
    fs: float = 1000.0,
    duration_s: float = 10.0,
    heart_rate_bpm: float = 75.0,
    seed: int = 0,
    murmur_config: MurmurConfig | None = None,
    murmur_profile_path: str | Path | None = None,
    preprocess_high_hz: float = 300.0,
) -> SyntheticPCG:
    """Create a single-channel synthetic denoising case with exact in-band SNR."""

    profile = load_murmur_profile(murmur_profile_path) if anomaly == "murmur" else None
    t, clean_normal, diagnostic, clean_target, masks, meta = generate_clean_pcg(
        fs=fs,
        duration_s=duration_s,
        heart_rate_bpm=heart_rate_bpm,
        anomaly=anomaly,
        seed=seed,
        murmur_config=murmur_config,
        murmur_profile=profile,
    )
    noise_raw, noise_meta = generate_noise(fs, len(t), kind=noise_kind, seed=seed + 1000)

    high_hz = min(float(preprocess_high_hz), 0.45 * fs)
    raw_clean_target = clean_target.copy()
    clean_normal = bandpass_filter(clean_normal, fs, low_hz=25.0, high_hz=high_hz)
    diagnostic = bandpass_filter(diagnostic, fs, low_hz=25.0, high_hz=high_hz)
    clean_target = clean_normal + diagnostic
    noise = bandpass_filter(noise_raw, fs, low_hz=25.0, high_hz=high_hz)

    clean_power = float(np.mean(clean_target * clean_target))
    noise_power = float(np.mean(noise * noise)) + 1e-12
    alpha = np.sqrt(clean_power / (noise_power * 10.0 ** (snr_db / 10.0)))
    raw_noisy = raw_clean_target + alpha * noise_raw
    noise_component = alpha * noise
    noisy = clean_target + noise_component

    actual_snr = 10.0 * np.log10(clean_power / (np.mean(noise_component**2) + 1e-12))
    meta.update(noise_meta)
    meta.update(
        {
            "snr_db_input": float(snr_db),
            "snr_db_actual_in_band": float(actual_snr),
            "preprocess_low_hz": 25.0,
            "preprocess_high_hz": high_hz,
            "noise_model": "single-channel additive interference",
            "denoising_prior": "overlapping-group sparse derivative only",
        }
    )
    return SyntheticPCG(
        fs=fs,
        t=t,
        clean_normal=clean_normal,
        diagnostic_component=diagnostic,
        clean_target=clean_target,
        noise_component=noise_component,
        raw_noisy=raw_noisy,
        noisy=noisy,
        masks=masks,
        meta=meta,
    )
