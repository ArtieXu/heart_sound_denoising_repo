from __future__ import annotations

import numpy as np
import scipy.signal as sig

from src.pcg_denoise.calibration import DenoiseParams, calibrate_params, run_first_order_methods, synthetic_metrics
from src.pcg_denoise.murmur import MurmurConfig, load_murmur_profile
from src.pcg_denoise.synthetic import make_synthetic_case


def test_synthetic_case_shapes_and_masks():
    case = make_synthetic_case(
        fs=500.0,
        duration_s=3.0,
        anomaly="murmur",
        noise_kind="speech_motion",
        snr_db=-2.0,
        seed=123,
    )
    n = len(case.t)
    assert case.noisy.shape == (n,)
    assert case.clean_target.shape == (n,)
    assert case.diagnostic_component.shape == (n,)
    assert case.noise_component.shape == (n,)
    assert case.masks["diagnostic"].shape == (n,)
    assert case.masks["diagnostic"].sum() > 0
    assert np.isfinite(case.noisy).all()
    assert abs(case.meta["snr_db_actual_in_band"] + 2.0) < 1e-6
    assert case.meta["noise_model"] == "single-channel additive interference"


def test_first_order_methods_return_metrics():
    case = make_synthetic_case(
        fs=500.0,
        duration_s=3.0,
        anomaly="murmur",
        murmur_config=MurmurConfig("mid_systolic", "diamond", "medium", "harsh", 2),
        noise_kind="walking_impulse",
        seed=5,
    )
    params = DenoiseParams(lam_g=0.2, K=8, max_iter=3)
    methods = run_first_order_methods(case, params, include_guard=True)
    assert set(methods) == {"bandpass_only", "dmr_ogs", "transient_guard"}
    assert methods["dmr_ogs"].shape == case.noisy.shape
    metrics = synthetic_metrics(case, methods)
    assert np.isfinite(metrics["dmr_ogs"]["snr_db"])
    assert np.isfinite(metrics["dmr_ogs"]["diagnostic_nmse"])


def test_calibration_smoke():
    case = make_synthetic_case(fs=400.0, duration_s=2.5, anomaly="murmur", noise_kind="speech_motion", seed=7)
    grid = [
        DenoiseParams(lam_g=0.1, K=4, max_iter=2),
        DenoiseParams(lam_g=0.3, K=8, max_iter=2),
    ]
    df, best = calibrate_params([case], grid)
    assert len(df) == 2
    assert "weighted_score" in df.columns
    assert best["K"] in {4, 8}


def test_circor_profiles_are_stable():
    profile = load_murmur_profile()
    for pitch_profile in profile["profiles"].values():
        denominator = np.asarray(pitch_profile["denominator"], dtype=float)
        assert np.max(np.abs(np.roots(denominator))) < 1.0


def test_high_pitch_profile_has_higher_spectral_centroid():
    low = make_synthetic_case(
        fs=1000.0,
        duration_s=6.0,
        murmur_config=MurmurConfig(pitch="low", grade=3),
        noise_kind="white",
        seed=12,
    ).diagnostic_component
    high = make_synthetic_case(
        fs=1000.0,
        duration_s=6.0,
        murmur_config=MurmurConfig(pitch="high", grade=3),
        noise_kind="white",
        seed=12,
    ).diagnostic_component

    def spectral_centroid(x):
        frequency, psd = sig.welch(x, fs=1000.0, nperseg=512)
        return float(np.sum(frequency * psd) / (np.sum(psd) + 1e-12))

    assert spectral_centroid(high) > spectral_centroid(low) + 5.0
