from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import scipy.signal as sig


DEFAULT_PROFILE_PATH = Path(__file__).with_name("assets") / "circor_murmur_ar_profile.json"


@dataclass(frozen=True)
class MurmurConfig:
    """Controllable morphology for a data-driven synthetic murmur."""

    timing: str = "holosystolic"
    shape: str = "diamond"
    pitch: str = "medium"
    quality: str = "harsh"
    grade: int = 2
    envelope_power: float = 1.5


def load_murmur_profile(path: str | Path | None = None) -> Dict[str, Any]:
    profile_path = Path(path) if path is not None else DEFAULT_PROFILE_PATH
    with profile_path.open("r", encoding="utf-8") as f:
        profile = json.load(f)
    if "profiles" not in profile or "canonical_fs_hz" not in profile:
        raise ValueError(f"Invalid murmur profile: {profile_path}")
    return profile


def murmur_interval(
    s1: float,
    s2: float,
    next_s1: float,
    timing: str,
) -> Tuple[float, float]:
    """Map a clinical timing label to an interval bounded by S1/S2."""

    timing = timing.lower().replace("_", "-")
    systole = max(s2 - s1, 1e-3)
    diastole = max(next_s1 - s2, 1e-3)
    intervals = {
        "early-systolic": (s1 + 0.04, s1 + 0.55 * systole),
        "mid-systolic": (s1 + 0.22 * systole, s1 + 0.78 * systole),
        "late-systolic": (s1 + 0.45 * systole, s2 - 0.035),
        "holosystolic": (s1 + 0.035, s2 - 0.035),
        "early-diastolic": (s2 + 0.035, s2 + 0.45 * diastole),
        "mid-diastolic": (s2 + 0.22 * diastole, s2 + 0.78 * diastole),
        "holodiastolic": (s2 + 0.035, next_s1 - 0.035),
    }
    if timing not in intervals:
        raise ValueError(f"Unknown murmur timing: {timing}")
    lo, hi = intervals[timing]
    return float(lo), float(max(lo + 1e-3, hi))


def murmur_envelope(n: int, shape: str, power: float = 1.5) -> np.ndarray:
    """Generate a click-free clinical murmur intensity envelope."""

    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    shape = shape.lower()
    if shape == "crescendo":
        env = u**power
    elif shape == "decrescendo":
        env = (1.0 - u) ** power
    elif shape in {"diamond", "crescendo-decrescendo"}:
        env = np.sin(np.pi * u) ** power
    elif shape == "plateau":
        env = np.ones(n, dtype=np.float64)
    else:
        raise ValueError(f"Unknown murmur shape: {shape}")

    # A short taper prevents synthetic boundaries from becoming diagnostic cues.
    taper = sig.windows.tukey(n, alpha=min(0.25, 12.0 / max(n, 1)))
    return env * taper


def _normalized(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / (np.sqrt(np.mean(x * x)) + 1e-12)


def synthesize_murmur_texture(
    n: int,
    fs: float,
    config: MurmurConfig,
    rng: np.random.Generator,
    profile: Dict[str, Any],
) -> np.ndarray:
    """Generate an AR/LPC texture fitted to labeled CirCor murmur intervals."""

    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    pitch = config.pitch.lower()
    if pitch not in profile["profiles"]:
        raise ValueError(f"Unknown murmur pitch: {config.pitch}")

    p = profile["profiles"][pitch]
    denominator = np.asarray(p["denominator"], dtype=np.float64)
    profile_fs = float(profile["canonical_fs_hz"])
    duration_s = n / float(fs)
    n_profile = max(16, int(round(duration_s * profile_fs)))
    burn = max(64, 8 * (len(denominator) - 1))
    excitation = rng.standard_normal(n_profile + burn)
    texture = sig.lfilter([1.0], denominator, excitation)[burn:]
    texture = _normalized(texture)

    quality = config.quality.lower()
    if quality == "harsh":
        rough = _normalized(np.diff(texture, prepend=texture[0]))
        texture = _normalized(0.82 * texture + 0.30 * rough)
    elif quality == "musical":
        center = float(p["spectral_centroid_hz"])
        tt = np.arange(n_profile, dtype=np.float64) / profile_fs
        drift = 1.0 + 0.035 * np.sin(2.0 * np.pi * 1.7 * tt + rng.uniform(0, 2 * np.pi))
        phase1 = 2.0 * np.pi * np.cumsum(center * drift) / profile_fs
        phase2 = 2.0 * np.pi * np.cumsum(1.42 * center / drift) / profile_fs
        tonal = np.sin(phase1 + rng.uniform(0, 2 * np.pi))
        tonal += 0.45 * np.sin(phase2 + rng.uniform(0, 2 * np.pi))
        texture = _normalized(0.62 * texture + 0.48 * _normalized(tonal))
    elif quality != "blowing":
        raise ValueError(f"Unknown murmur quality: {config.quality}")

    if n_profile != n:
        texture = sig.resample(texture, n)
    return _normalized(texture)


def grade_relative_rms(profile: Dict[str, Any], grade: int) -> float:
    grade = int(np.clip(grade, 1, 3))
    values = profile.get(
        "synthesis_relative_rms_by_grade",
        {"1": 0.18, "2": 0.30, "3": 0.48},
    )
    return float(values[str(grade)])
