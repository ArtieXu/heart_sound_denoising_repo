from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.signal as sig

from .algorithms import dmr_ogs_restart
from .metrics import snr_db, correlation, periodicity_proxy
from .preprocess import signal_envelope
from .reference import cycle_consistency_score
from .synthetic import SyntheticPCG


@dataclass(frozen=True)
class DenoiseParams:
    lam_g: float
    K: int
    eps: float = 1e-3
    max_iter: int = 35


def transient_guard(mild: np.ndarray, strong: np.ndarray, guard_weight: np.ndarray) -> np.ndarray:
    """Blend strong background cleaning with mild signal preservation near transients."""
    g = np.clip(np.asarray(guard_weight, dtype=np.float64), 0.0, 1.0)
    return g * mild + (1.0 - g) * strong


def run_first_order_methods(case: SyntheticPCG, params: DenoiseParams, include_guard: bool = True) -> Dict[str, np.ndarray]:
    """Run Huber-free OGS denoising ablations on one synthetic case."""
    dmr_ogs = dmr_ogs_restart(
        case.noisy, lam_g=params.lam_g, K=params.K, eps=params.eps,
        max_iter=params.max_iter, tol=1e-6
    ).x
    methods = {
        "bandpass_only": case.noisy,
        "dmr_ogs": dmr_ogs,
    }
    if include_guard:
        strong = dmr_ogs_restart(
            case.noisy, lam_g=1.6 * params.lam_g, K=max(params.K, 24), eps=params.eps,
            max_iter=params.max_iter, tol=1e-6
        ).x
        # Protect high-envelope structures without using a reference signal.
        env = signal_envelope(dmr_ogs, case.fs, lowpass_hz=10.0)
        env = env / (np.quantile(env, 0.95) + 1e-12)
        guard = np.clip(env, 0.0, 1.0) ** 1.5
        methods["transient_guard"] = transient_guard(dmr_ogs, strong, guard)
    return methods


def synthetic_metrics(case: SyntheticPCG, methods: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """Metrics emphasizing noise reduction and diagnostic-event preservation."""
    clean = case.clean_target
    diag = case.masks["diagnostic"]
    trans = case.masks["cardiac_transient"]
    bg = case.masks["background"]
    out: Dict[str, Dict[str, float]] = {}
    true_diagnostic = case.diagnostic_component[diag]
    clean_diag_energy = float(np.sum(true_diagnostic ** 2) + 1e-12)
    clean_trans_energy = float(np.sum(clean[trans] ** 2) + 1e-12)
    raw_snr = snr_db(clean, case.noisy)
    for name, x in methods.items():
        s = snr_db(clean, x)
        estimated_diagnostic = (x - case.clean_normal)[diag]
        diag_ratio = float(np.sum(estimated_diagnostic ** 2) / clean_diag_energy) if np.any(diag) else np.nan
        diag_nmse = (
            float(np.sum((estimated_diagnostic - true_diagnostic) ** 2) / clean_diag_energy)
            if np.any(diag)
            else np.nan
        )
        diag_snr = float(-10.0 * np.log10(diag_nmse + 1e-12)) if np.isfinite(diag_nmse) else np.nan
        diag_energy_fidelity = (
            float(np.exp(-abs(np.log(max(diag_ratio, 1e-12)))))
            if np.isfinite(diag_ratio)
            else np.nan
        )
        trans_ratio = float(np.sum(x[trans] ** 2) / clean_trans_energy) if np.any(trans) else np.nan
        bg_err = float(np.sqrt(np.mean((x[bg] - clean[bg]) ** 2))) if np.any(bg) else np.nan
        bg_raw = float(np.sqrt(np.mean((case.noisy[bg] - clean[bg]) ** 2)) + 1e-12) if np.any(bg) else np.nan
        diag_corr = correlation(true_diagnostic, estimated_diagnostic) if np.sum(diag) > 3 else np.nan
        if np.sum(diag) > 15:
            true_env = signal_envelope(true_diagnostic, case.fs, lowpass_hz=10.0)
            estimate_env = signal_envelope(estimated_diagnostic, case.fs, lowpass_hz=10.0)
            diag_env_corr = correlation(true_env, estimate_env)
            nperseg = min(256, true_diagnostic.size)
            _, true_psd = sig.welch(true_diagnostic, fs=case.fs, nperseg=nperseg)
            _, estimate_psd = sig.welch(estimated_diagnostic, fs=case.fs, nperseg=nperseg)
            diag_lsd = float(
                np.sqrt(
                    np.mean(
                        (
                            10.0 * np.log10(estimate_psd + 1e-12)
                            - 10.0 * np.log10(true_psd + 1e-12)
                        ) ** 2
                    )
                )
            )
        else:
            diag_env_corr = np.nan
            diag_lsd = np.nan
        trans_corr = correlation(clean[trans], x[trans]) if np.sum(trans) > 3 else np.nan
        try:
            per, hr_hz = periodicity_proxy(x, case.fs)
            cyc = cycle_consistency_score(x, case.fs)
        except Exception:
            per, hr_hz, cyc = np.nan, np.nan, np.nan
        out[name] = {
            "snr_db": float(s),
            "snr_improvement_db": float(s - raw_snr),
            "corr": correlation(clean, x),
            "diagnostic_energy_ratio": diag_ratio,
            "diagnostic_preservation": float(1.0 / (1.0 + diag_nmse)) if np.isfinite(diag_nmse) else np.nan,
            "diagnostic_nmse": diag_nmse,
            "diagnostic_snr_db": diag_snr,
            "diagnostic_corr": diag_corr,
            "diagnostic_envelope_corr": diag_env_corr,
            "diagnostic_energy_fidelity": diag_energy_fidelity,
            "diagnostic_log_spectral_distance_db": diag_lsd,
            "transient_energy_ratio": trans_ratio,
            "transient_preservation": float(max(0.0, 1.0 - abs(trans_ratio - 1.0))) if np.isfinite(trans_ratio) else np.nan,
            "transient_corr": trans_corr,
            "background_error_ratio": float(bg_err / bg_raw) if np.isfinite(bg_err) and np.isfinite(bg_raw) else np.nan,
            "periodicity_score": float(per),
            "cycle_consistency": float(cyc),
            "heart_rate_bpm": float(60.0 * hr_hz) if np.isfinite(hr_hz) else np.nan,
        }
    return out


def _normalize(values: np.ndarray, larger_is_better: bool = True) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(v)
    out = np.zeros_like(v, dtype=np.float64)
    if not np.any(finite):
        return out
    lo = float(np.min(v[finite])); hi = float(np.max(v[finite]))
    if hi - lo < 1e-12:
        out[finite] = 1.0
    else:
        out[finite] = (v[finite] - lo) / (hi - lo)
    if not larger_is_better:
        out = 1.0 - out
    return out


def pareto_mask(df: pd.DataFrame, objectives: Sequence[str]) -> np.ndarray:
    """Return True for nondominated rows, where all objectives are maximized."""
    X = df[list(objectives)].to_numpy(dtype=np.float64)
    n = X.shape[0]
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        dominates_i = np.all(X >= X[i] - 1e-12, axis=1) & np.any(X > X[i] + 1e-12, axis=1)
        if np.any(dominates_i):
            is_pareto[i] = False
    return is_pareto


def calibrate_params(cases: Sequence[SyntheticPCG], grid: Sequence[DenoiseParams]) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Evaluate a parameter grid and select a Pareto-balanced operating point.

    The selection rule first finds nondominated points over SNR improvement,
    diagnostic preservation, transient preservation, and cycle consistency. It
    then selects the largest weighted score subject to a minimum diagnostic
    preservation constraint when possible.
    """
    rows: List[Dict[str, float | int | str | bool]] = []
    for p in grid:
        agg: Dict[str, List[float]] = {k: [] for k in [
            "snr_improvement_db", "diagnostic_snr_db", "diagnostic_corr",
            "diagnostic_envelope_corr", "diagnostic_energy_fidelity",
            "transient_preservation", "cycle_consistency", "periodicity_score",
            "background_error_ratio"
        ]}
        for ci, case in enumerate(cases):
            methods = run_first_order_methods(case, p, include_guard=False)
            met = synthetic_metrics(case, {"candidate": methods["dmr_ogs"]})["candidate"]
            for key in agg:
                if np.isfinite(met[key]):
                    agg[key].append(float(met[key]))
        row: Dict[str, float | int | str | bool] = {
            "lam_g": p.lam_g, "K": p.K, "eps": p.eps, "max_iter": p.max_iter,
        }
        for key, vals in agg.items():
            row[key] = float(np.mean(vals)) if vals else np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    # Convert to normalized scores. Background error ratio is minimized.
    df["score_snr"] = _normalize(df["snr_improvement_db"].to_numpy(), True)
    df["score_diag_corr"] = _normalize(df["diagnostic_corr"].to_numpy(), True)
    df["score_diag_env"] = _normalize(df["diagnostic_envelope_corr"].to_numpy(), True)
    df["score_diag_energy"] = _normalize(df["diagnostic_energy_fidelity"].to_numpy(), True)
    df["score_trans"] = _normalize(df["transient_preservation"].to_numpy(), True)
    df["score_bg"] = _normalize(df["background_error_ratio"].to_numpy(), False)
    df["weighted_score"] = (
        0.15 * df["score_snr"]
        + 0.30 * df["score_diag_corr"]
        + 0.20 * df["score_diag_env"]
        + 0.15 * df["score_diag_energy"]
        + 0.10 * df["score_trans"]
        + 0.10 * df["score_bg"]
    )
    objectives = [
        "score_snr", "score_diag_corr", "score_diag_env",
        "score_diag_energy", "score_trans", "score_bg"
    ]
    df["pareto"] = pareto_mask(df, objectives)
    feasible = df[
        (df["diagnostic_corr"] >= 0.25)
        & (df["diagnostic_envelope_corr"] >= 0.25)
        & (df["transient_preservation"] >= 0.65)
        & (df["snr_improvement_db"] >= 0.5)
    ]
    if len(feasible) == 0:
        feasible = df
    pareto_feasible = feasible[feasible["pareto"]]
    if len(pareto_feasible) == 0:
        pareto_feasible = feasible
    best_idx = pareto_feasible["weighted_score"].idxmax()
    return df, df.loc[best_idx]


def default_parameter_grid(max_iter: int = 25) -> List[DenoiseParams]:
    # Huber-free grid over weak, medium, and strong OGS regularization.
    grid: List[DenoiseParams] = []
    for lam_g in [0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.18]:
        for K in [8, 16, 24, 32, 48]:
            grid.append(DenoiseParams(lam_g=lam_g, K=K, max_iter=max_iter))
    return grid
