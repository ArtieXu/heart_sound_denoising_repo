from __future__ import annotations

import argparse
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.signal as sig
from scipy.io import wavfile


BASE_URL = "https://physionet.org/files/circor-heart-sound/1.0.3"
DEFAULT_RECORDS = [
    "13918_TV",
    "14241_PV",
    "46778_MV",
    "49824_PV",
    "50221_MV",
    "57700_PV",
    "85132_PV",
    "49595_AV",
    "49754_PV",
    "50238_MV",
    "50734_MV",
    "84714_AV",
    "84857_MV",
    "9979_TV",
    "49966_MV",
    "50056_PV",
    "69120_PV",
    "85172_PV",
]
TIMING_FRACTIONS = {
    "Early-systolic": (0.0, 0.55),
    "Mid-systolic": (0.20, 0.80),
    "Late-systolic": (0.45, 1.0),
    "Holosystolic": (0.0, 1.0),
}


def download(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, path)


def segment_autocorrelation(x: np.ndarray, order: int) -> np.ndarray:
    x = sig.detrend(np.asarray(x, dtype=np.float64))
    x = x / (np.std(x) + 1e-12)
    return np.asarray(
        [np.dot(x[: len(x) - k], x[k:]) / (len(x) - k) for k in range(order + 1)]
    )


def fit_profile(
    cache_dir: Path,
    metadata_path: Path,
    records: list[str],
    canonical_fs: int,
    order: int,
) -> dict:
    metadata = pd.read_csv(metadata_path).set_index("Patient ID")
    band_sos = sig.butter(
        4,
        [20.0 / (canonical_fs / 2), 300.0 / (canonical_fs / 2)],
        btype="bandpass",
        output="sos",
    )
    autocorr_by_pitch: dict[str, list[np.ndarray]] = {k: [] for k in ("Low", "Medium", "High")}
    centroid_by_pitch: dict[str, list[float]] = {k: [] for k in ("Low", "Medium", "High")}
    segment_count: dict[str, int] = {k: 0 for k in ("Low", "Medium", "High")}

    for record in records:
        patient_id = int(record.split("_", 1)[0])
        row = metadata.loc[patient_id]
        pitch = str(row["Systolic murmur pitch"])
        timing = str(row["Systolic murmur timing"])
        if pitch not in autocorr_by_pitch or timing not in TIMING_FRACTIONS:
            continue

        fs, audio = wavfile.read(cache_dir / f"{record}.wav")
        audio = np.asarray(audio, dtype=np.float64)
        annotations = np.loadtxt(cache_dir / f"{record}.tsv")
        lo_frac, hi_frac = TIMING_FRACTIONS[timing]
        record_autocorr = []
        record_centroids = []
        for start_s, end_s, state in annotations:
            if int(state) != 2:
                continue
            lo_s = start_s + lo_frac * (end_s - start_s)
            hi_s = start_s + hi_frac * (end_s - start_s)
            segment = audio[int(round(lo_s * fs)) : int(round(hi_s * fs))]
            if len(segment) < int(round(0.04 * fs)):
                continue
            segment = sig.resample_poly(segment, canonical_fs, fs)
            segment = sig.sosfiltfilt(band_sos, segment)
            record_autocorr.append(segment_autocorrelation(segment, order))

            f, pxx = sig.welch(segment, fs=canonical_fs, nperseg=min(256, len(segment)))
            keep = (f >= 20.0) & (f <= 300.0)
            record_centroids.append(float(np.sum(f[keep] * pxx[keep]) / (np.sum(pxx[keep]) + 1e-12)))

        if record_autocorr:
            # Equal record weighting prevents long recordings from dominating the fit.
            autocorr_by_pitch[pitch].append(np.mean(record_autocorr, axis=0))
            centroid_by_pitch[pitch].append(float(np.mean(record_centroids)))
            segment_count[pitch] += len(record_autocorr)

    profiles = {}
    for label in ("Low", "Medium", "High"):
        autocorr = np.mean(autocorr_by_pitch[label], axis=0)
        autocorr[0] *= 1.01  # Small diagonal loading keeps the AR model stable.
        predictor = la.solve_toeplitz((autocorr[:-1], autocorr[:-1]), autocorr[1:])
        denominator = np.concatenate([[1.0], -predictor])
        max_root = float(np.max(np.abs(np.roots(denominator))))
        if max_root >= 1.0:
            raise RuntimeError(f"Unstable {label} profile with maximum root {max_root:.4f}")
        profiles[label.lower()] = {
            "denominator": denominator.tolist(),
            "spectral_centroid_hz": float(np.median(centroid_by_pitch[label])),
            "record_count": len(autocorr_by_pitch[label]),
            "segment_count": segment_count[label],
            "maximum_pole_radius": max_root,
        }

    return {
        "version": 1,
        "source_dataset": "CirCor DigiScope Phonocardiogram Dataset v1.0.3",
        "source_doi": "10.13026/tshs-mw03",
        "license": "Open Data Commons Attribution License v1.0",
        "canonical_fs_hz": canonical_fs,
        "fit_band_hz": [20.0, 300.0],
        "ar_order": order,
        "fit_method": "record-balanced Yule-Walker LPC with 1 percent diagonal loading",
        "source_records": records,
        "profiles": profiles,
        "synthesis_relative_rms_by_grade": {"1": 0.18, "2": 0.30, "3": 0.48},
        "notes": (
            "AR coefficients are fitted only to annotated cardiac-state intervals. "
            "Levine grade is not an amplitude calibration, so synthesis RMS controls "
            "are conservative monotone values rather than direct loudness estimates."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit reusable murmur AR profiles from a small CirCor subset.")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/circor_murmur"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("src/pcg_denoise/assets/circor_murmur_ar_profile.json"),
    )
    parser.add_argument("--canonical-fs", type=int, default=1000)
    parser.add_argument("--ar-order", type=int, default=12)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    metadata_path = args.cache_dir / "training_data.csv"
    if args.download:
        download(f"{BASE_URL}/training_data.csv", metadata_path)
        for record in DEFAULT_RECORDS:
            for suffix in (".wav", ".tsv"):
                download(
                    f"{BASE_URL}/training_data/{record}{suffix}",
                    args.cache_dir / f"{record}{suffix}",
                )
    if not metadata_path.exists():
        raise FileNotFoundError("CirCor metadata is missing; rerun with --download.")

    profile = fit_profile(
        args.cache_dir,
        metadata_path,
        DEFAULT_RECORDS,
        canonical_fs=args.canonical_fs,
        order=args.ar_order,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
