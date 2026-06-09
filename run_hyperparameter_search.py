from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal as sig

from src.pcg_denoise.algorithms import dmr_ogs_restart
from src.pcg_denoise.calibration import DenoiseParams, pareto_mask
from src.pcg_denoise.metrics import snr_db
from src.pcg_denoise.murmur import MurmurConfig
from src.pcg_denoise.preprocess import signal_envelope
from src.pcg_denoise.synthetic import SyntheticPCG, make_synthetic_case


@dataclass(frozen=True)
class CaseSpec:
    name: str
    config: MurmurConfig
    noise_kind: str
    snr_db: float
    seed: int


CALIBRATION_SPECS = [
    CaseSpec("cal_early_med_speech", MurmurConfig("early_systolic", "decrescendo", "medium", "harsh", 2), "speech_motion", -2.0, 110),
    CaseSpec("cal_holo_low_walk", MurmurConfig("holosystolic", "plateau", "low", "blowing", 2), "walking_impulse", -3.0, 120),
    CaseSpec("cal_holo_high_speech", MurmurConfig("holosystolic", "diamond", "high", "harsh", 3), "speech_motion", -4.0, 130),
    CaseSpec("cal_mid_musical_white", MurmurConfig("mid_systolic", "diamond", "high", "musical", 1), "white", -1.5, 140),
    CaseSpec("cal_early_dia_high", MurmurConfig("early_diastolic", "decrescendo", "high", "blowing", 2), "speech_motion", -2.5, 150),
    CaseSpec("cal_holodia_low_walk", MurmurConfig("holodiastolic", "plateau", "low", "blowing", 3), "walking_impulse", -3.5, 160),
    CaseSpec("cal_late_med_white", MurmurConfig("late_systolic", "crescendo", "medium", "harsh", 2), "white", -3.0, 170),
    CaseSpec("cal_middia_low_speech", MurmurConfig("mid_diastolic", "diamond", "low", "blowing", 1), "speech_motion", -2.0, 180),
]


HOLDOUT_SPECS = [
    CaseSpec("hold_early_low_speech", MurmurConfig("early_systolic", "crescendo", "low", "blowing", 1), "speech_motion", -1.0, 211),
    CaseSpec("hold_late_med_white", MurmurConfig("late_systolic", "plateau", "medium", "harsh", 2), "white", -2.0, 212),
    CaseSpec("hold_holo_high_walk", MurmurConfig("holosystolic", "diamond", "high", "harsh", 3), "walking_impulse", -4.0, 213),
    CaseSpec("hold_mid_musical_speech", MurmurConfig("mid_systolic", "diamond", "high", "musical", 1), "speech_motion", -2.5, 214),
    CaseSpec("hold_earlydia_high_speech", MurmurConfig("early_diastolic", "decrescendo", "high", "blowing", 2), "speech_motion", -3.0, 215),
    CaseSpec("hold_middia_med_white", MurmurConfig("mid_diastolic", "diamond", "medium", "harsh", 2), "white", -2.0, 216),
    CaseSpec("hold_holodia_low_walk", MurmurConfig("holodiastolic", "plateau", "low", "blowing", 3), "walking_impulse", -4.0, 217),
    CaseSpec("hold_early_med_hard", MurmurConfig("early_systolic", "decrescendo", "medium", "harsh", 2), "speech_motion", -5.0, 218),
    CaseSpec("hold_holo_low_white", MurmurConfig("holosystolic", "plateau", "low", "blowing", 2), "white", -3.0, 219),
    CaseSpec("hold_late_high_musical", MurmurConfig("late_systolic", "crescendo", "high", "musical", 1), "speech_motion", -2.0, 220),
    CaseSpec("hold_earlydia_med_walk", MurmurConfig("early_diastolic", "decrescendo", "medium", "harsh", 3), "walking_impulse", -3.5, 221),
    CaseSpec("hold_holodia_high_white", MurmurConfig("holodiastolic", "plateau", "high", "blowing", 2), "white", -2.5, 222),
]


SEARCH_METRICS = [
    "snr_gain_db",
    "diagnostic_snr_db",
    "diagnostic_corr",
    "diagnostic_envelope_corr",
    "diagnostic_energy_fidelity",
    "transient_preservation",
    "background_error_ratio",
]


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.clip(np.corrcoef(x, y)[0, 1], -1.0, 1.0))


def build_cases(
    specs: Sequence[CaseSpec],
    fs: float,
    duration_s: float,
    preprocess_high_hz: float,
) -> list[tuple[CaseSpec, SyntheticPCG]]:
    return [
        (
            spec,
            make_synthetic_case(
                "murmur",
                spec.noise_kind,
                snr_db=spec.snr_db,
                fs=fs,
                duration_s=duration_s,
                seed=spec.seed,
                murmur_config=spec.config,
                preprocess_high_hz=preprocess_high_hz,
            ),
        )
        for spec in specs
    ]


def output_metrics(case: SyntheticPCG, estimate: np.ndarray) -> dict[str, float]:
    clean = case.clean_target
    diagnostic_mask = case.masks["diagnostic"]
    transient_mask = case.masks["cardiac_transient"]
    background_mask = case.masks["background"]

    true_diagnostic_full = case.diagnostic_component
    estimated_diagnostic_full = (estimate - case.clean_normal) * diagnostic_mask
    true_diagnostic = true_diagnostic_full[diagnostic_mask]
    estimated_diagnostic = estimated_diagnostic_full[diagnostic_mask]

    diagnostic_energy = float(np.sum(true_diagnostic**2) + 1e-12)
    diagnostic_nmse = float(np.sum((estimated_diagnostic - true_diagnostic) ** 2) / diagnostic_energy)
    diagnostic_energy_ratio = float(np.sum(estimated_diagnostic**2) / diagnostic_energy)
    diagnostic_energy_fidelity = float(
        np.exp(-abs(np.log(max(diagnostic_energy_ratio, 1e-12))))
    )
    diagnostic_snr = float(-10.0 * np.log10(diagnostic_nmse + 1e-12))

    true_env = signal_envelope(true_diagnostic_full, case.fs, lowpass_hz=10.0)
    estimate_env = signal_envelope(estimated_diagnostic_full, case.fs, lowpass_hz=10.0)

    clean_transient_energy = float(np.sum(clean[transient_mask] ** 2) + 1e-12)
    transient_energy_ratio = float(np.sum(estimate[transient_mask] ** 2) / clean_transient_energy)
    transient_preservation = float(max(0.0, 1.0 - abs(transient_energy_ratio - 1.0)))

    background_error = float(np.sqrt(np.mean((estimate[background_mask] - clean[background_mask]) ** 2)))
    raw_background_error = float(
        np.sqrt(np.mean((case.noisy[background_mask] - clean[background_mask]) ** 2)) + 1e-12
    )

    nperseg = min(256, max(16, true_diagnostic.size))
    _, true_psd = sig.welch(true_diagnostic, fs=case.fs, nperseg=nperseg)
    _, estimate_psd = sig.welch(estimated_diagnostic, fs=case.fs, nperseg=nperseg)
    diagnostic_lsd = float(
        np.sqrt(
            np.mean(
                (
                    10.0 * np.log10(estimate_psd + 1e-12)
                    - 10.0 * np.log10(true_psd + 1e-12)
                )
                ** 2
            )
        )
    )

    return {
        "snr_db": snr_db(clean, estimate),
        "snr_gain_db": snr_db(clean, estimate) - snr_db(clean, case.noisy),
        "diagnostic_snr_db": diagnostic_snr,
        "diagnostic_nmse": diagnostic_nmse,
        "diagnostic_corr": safe_corr(true_diagnostic, estimated_diagnostic),
        "diagnostic_envelope_corr": safe_corr(
            true_env[diagnostic_mask], estimate_env[diagnostic_mask]
        ),
        "diagnostic_energy_ratio": diagnostic_energy_ratio,
        "diagnostic_energy_fidelity": diagnostic_energy_fidelity,
        "diagnostic_log_spectral_distance_db": diagnostic_lsd,
        "transient_preservation": transient_preservation,
        "background_error_ratio": background_error / raw_background_error,
    }


def candidate_key(params: DenoiseParams) -> tuple[float, int]:
    return (float(params.lam_g), int(params.K))


def unique_params(params: Iterable[DenoiseParams]) -> list[DenoiseParams]:
    out: list[DenoiseParams] = []
    seen: set[tuple[float, int]] = set()
    for item in params:
        key = candidate_key(item)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def aggregate_candidate(
    params: DenoiseParams,
    case_rows: list[dict[str, float | str]],
    stage: str,
) -> dict[str, float | int | str | bool]:
    frame = pd.DataFrame(case_rows)
    row: dict[str, float | int | str | bool] = {
        "stage": stage,
        "lam_g": params.lam_g,
        "K": params.K,
        "eps": params.eps,
        "max_iter": params.max_iter,
    }
    for metric in SEARCH_METRICS:
        values = frame[metric].to_numpy(dtype=np.float64)
        row[f"mean_{metric}"] = float(np.nanmean(values))
        row[f"min_{metric}"] = float(np.nanmin(values))
        row[f"std_{metric}"] = float(np.nanstd(values))

    row["mean_background_reduction"] = float(
        np.clip(1.0 - float(row["mean_background_error_ratio"]), 0.0, 1.0)
    )
    row["selection_score"] = float(
        0.30 * np.clip(float(row["mean_diagnostic_corr"]), 0.0, 1.0)
        + 0.20 * np.clip(float(row["mean_diagnostic_envelope_corr"]), 0.0, 1.0)
        + 0.15 * np.clip(float(row["mean_diagnostic_energy_fidelity"]), 0.0, 1.0)
        + 0.15 * np.clip(float(row["mean_snr_gain_db"]) / 6.0, 0.0, 1.0)
        + 0.10 * np.clip(float(row["mean_transient_preservation"]), 0.0, 1.0)
        + 0.10 * float(row["mean_background_reduction"])
    )
    row["feasible"] = bool(
        float(row["mean_diagnostic_corr"]) >= 0.30
        and float(row["mean_diagnostic_envelope_corr"]) >= 0.30
        and float(row["mean_diagnostic_energy_fidelity"]) >= 0.35
        and float(row["mean_transient_preservation"]) >= 0.70
        and float(row["min_snr_gain_db"]) >= 0.50
    )
    return row


def evaluate_grid(
    cases: Sequence[tuple[CaseSpec, SyntheticPCG]],
    grid: Sequence[DenoiseParams],
    stage: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    aggregate_rows: list[dict[str, float | int | str | bool]] = []
    detail_rows: list[dict[str, float | int | str]] = []
    for index, params in enumerate(grid):
        candidate_rows: list[dict[str, float | str]] = []
        for spec, case in cases:
            start = perf_counter()
            result = dmr_ogs_restart(
                case.noisy,
                lam_g=params.lam_g,
                K=params.K,
                eps=params.eps,
                max_iter=params.max_iter,
                tol=1e-6,
            )
            metrics = output_metrics(case, result.x)
            metrics["runtime_s"] = perf_counter() - start
            metrics["iterations"] = float(result.iterations)
            candidate_rows.append({"case": spec.name, **metrics})
            detail_rows.append(
                {
                    "stage": stage,
                    "candidate_index": index,
                    "case": spec.name,
                    "lam_g": params.lam_g,
                    "K": params.K,
                    **metrics,
                }
            )
        aggregate_rows.append(aggregate_candidate(params, candidate_rows, stage))

    aggregate = pd.DataFrame(aggregate_rows)
    objectives = [
        "mean_snr_gain_db",
        "mean_diagnostic_corr",
        "mean_diagnostic_envelope_corr",
        "mean_diagnostic_energy_fidelity",
        "mean_transient_preservation",
        "mean_background_reduction",
    ]
    aggregate["pareto"] = pareto_mask(aggregate, objectives)
    return aggregate, pd.DataFrame(detail_rows)


def select_row(frame: pd.DataFrame) -> pd.Series:
    pool = frame[frame["feasible"] & frame["pareto"]]
    if pool.empty:
        pool = frame[frame["feasible"]]
    if pool.empty:
        pool = frame
    return pool.loc[pool["selection_score"].idxmax()]


def select_parsimonious_row(frame: pd.DataFrame, score_tolerance: float = 1e-3) -> pd.Series:
    """Prefer the shorter group among statistically indistinguishable scores."""
    pool = frame[frame["feasible"] & frame["pareto"]]
    if pool.empty:
        pool = frame[frame["feasible"]]
    if pool.empty:
        pool = frame
    best_score = float(pool["selection_score"].max())
    near_best = pool[pool["selection_score"] >= best_score - score_tolerance].copy()
    near_best = near_best.sort_values(
        ["K", "selection_score"],
        ascending=[True, False],
    )
    return near_best.iloc[0]


def params_from_row(row: pd.Series, max_iter: int) -> DenoiseParams:
    return DenoiseParams(
        lam_g=float(row["lam_g"]),
        K=int(row["K"]),
        eps=float(row.get("eps", 1e-3)),
        max_iter=max_iter,
    )


def bootstrap_summary(
    frame: pd.DataFrame,
    metrics: Sequence[str],
    seed: int = 20260608,
    n_boot: int = 5000,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for model, group in frame.groupby("model", sort=False):
        for metric in metrics:
            values = group[metric].to_numpy(dtype=np.float64)
            draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "ci95_low": float(np.quantile(draws, 0.025)),
                    "ci95_high": float(np.quantile(draws, 0.975)),
                }
            )
    return pd.DataFrame(rows)


def paired_bootstrap(
    frame: pd.DataFrame,
    anchor_model: str,
    comparison_model: str,
    metrics: Sequence[str],
    seed: int = 20260609,
    n_boot: int = 5000,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    left = frame[frame["model"] == anchor_model].set_index("case")
    right = frame[frame["model"] == comparison_model].set_index("case")
    rows = []
    for metric in metrics:
        diff = left.loc[right.index, metric].to_numpy(dtype=np.float64) - right[metric].to_numpy(dtype=np.float64)
        draws = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
        rows.append(
            {
                "anchor_model": anchor_model,
                "comparison_model": comparison_model,
                "metric": metric,
                "mean_paired_difference": float(np.mean(diff)),
                "ci95_low": float(np.quantile(draws, 0.025)),
                "ci95_high": float(np.quantile(draws, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def evaluate_models(
    cases: Sequence[tuple[CaseSpec, SyntheticPCG]],
    models: dict[str, DenoiseParams | None],
) -> pd.DataFrame:
    rows = []
    for spec, case in cases:
        for name, params in models.items():
            if params is None:
                estimate = case.noisy
                runtime = 0.0
                iterations = 0
            else:
                start = perf_counter()
                result = dmr_ogs_restart(
                    case.noisy,
                    lam_g=params.lam_g,
                    K=params.K,
                    eps=params.eps,
                    max_iter=params.max_iter,
                    tol=1e-6,
                )
                estimate = result.x
                runtime = perf_counter() - start
                iterations = result.iterations
            rows.append(
                {
                    "case": spec.name,
                    "model": name,
                    "timing": spec.config.timing,
                    "shape": spec.config.shape,
                    "pitch": spec.config.pitch,
                    "quality": spec.config.quality,
                    "grade": spec.config.grade,
                    "noise_kind": spec.noise_kind,
                    "input_snr_db": spec.snr_db,
                    "runtime_s": runtime,
                    "iterations": iterations,
                    **output_metrics(case, estimate),
                }
            )
    return pd.DataFrame(rows)


def save_search_figures(
    stage1: pd.DataFrame,
    final_grid: pd.DataFrame,
    selected: pd.Series,
    holdout: pd.DataFrame,
    out_dir: Path,
) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    scatter = ax.scatter(
        final_grid["mean_snr_gain_db"],
        final_grid["mean_diagnostic_corr"],
        c=final_grid["selection_score"],
        s=45 + 100 * final_grid["mean_transient_preservation"],
        alpha=0.75,
    )
    pareto = final_grid[final_grid["pareto"]]
    ax.scatter(
        pareto["mean_snr_gain_db"],
        pareto["mean_diagnostic_corr"],
        facecolors="none",
        edgecolors="black",
        s=100,
        label="Pareto",
    )
    ax.scatter(
        [selected["mean_snr_gain_db"]],
        [selected["mean_diagnostic_corr"]],
        marker="*",
        s=280,
        color="red",
        label="recommended",
    )
    ax.axhline(0.30, color="gray", ls="--", lw=1, label="corr constraint")
    ax.set_xlabel("Mean SNR improvement (dB)")
    ax.set_ylabel("Mean diagnostic waveform correlation")
    ax.set_title("Refined hyperparameter search")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.colorbar(scatter, ax=ax, label="selection score")
    fig.tight_layout()
    fig.savefig(fig_dir / "01_refined_pareto.png", dpi=200)
    plt.close(fig)

    pivot = stage1.pivot(index="K", columns="lam_g", values="selection_score")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    image = ax.imshow(pivot.to_numpy(), aspect="auto", origin="lower", cmap="viridis")
    ax.set_xticks(np.arange(len(pivot.columns)), [f"{x:g}" for x in pivot.columns], rotation=45)
    ax.set_yticks(np.arange(len(pivot.index)), [str(int(x)) for x in pivot.index])
    ax.set_xlabel("lambda_g")
    ax.set_ylabel("K")
    ax.set_title("Stage 1 prior sensitivity")
    fig.colorbar(image, ax=ax, label="selection score")
    fig.tight_layout()
    fig.savefig(fig_dir / "02_prior_sensitivity.png", dpi=200)
    plt.close(fig)

    metrics = [
        "snr_gain_db",
        "diagnostic_corr",
        "diagnostic_envelope_corr",
        "transient_preservation",
    ]
    models = ["raw_bandpass", "recommended", "current_grid_winner"]
    means = holdout[holdout["model"].isin(models)].groupby("model")[metrics].mean().reindex(models)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, metric in zip(axes.ravel(), metrics):
        ax.bar(means.index, means[metric])
        ax.set_title(metric.replace("_", " "))
        ax.tick_params(axis="x", rotation=20)
        ax.grid(alpha=0.2, axis="y")
    fig.suptitle("Independent holdout comparison")
    fig.tight_layout()
    fig.savefig(fig_dir / "03_holdout_comparison.png", dpi=200)
    plt.close(fig)


def write_report(
    out_dir: Path,
    selected: pd.Series,
    holdout_summary: pd.DataFrame,
    paired: pd.DataFrame,
    iteration_sensitivity: pd.DataFrame,
    search_counts: dict[str, int],
) -> None:
    focus_metrics = [
        "snr_gain_db",
        "diagnostic_snr_db",
        "diagnostic_corr",
        "diagnostic_envelope_corr",
        "diagnostic_energy_fidelity",
        "transient_preservation",
        "background_error_ratio",
    ]
    table = holdout_summary[holdout_summary["metric"].isin(focus_metrics)].pivot(
        index="model", columns="metric", values="mean"
    )
    paired_table = paired.pivot(index="metric", columns="comparison_model", values="mean_paired_difference")
    lines = [
        "# Hyperparameter search review",
        "",
        "## Search design",
        "",
        f"- Stage 1 candidates: {search_counts['stage1']}",
        f"- Stage 2 refined candidates: {search_counts['stage2']}",
        "- Calibration cases: 8 murmur morphologies/noise conditions",
        "- Independent holdout cases: 12 unseen seeds and morphology/noise combinations",
        "- Selection prioritizes diagnostic waveform and envelope correlation, then energy fidelity, SNR gain, transient preservation, and background reduction.",
        "- A candidate is feasible only if mean diagnostic correlation and envelope correlation are at least 0.30, energy fidelity is at least 0.35, transient preservation is at least 0.70, and every calibration case gains at least 0.5 dB SNR.",
        "",
        "## Searched ranges",
        "",
        "- Stage 1: lambda_g in [0, 0.5], K in [4, 48]",
        "- Stage 2: local refinement around the best OGS prior region",
        "- No Huber/reference parameters are present in the synthetic search",
        "- epsilon fixed at 1e-3; iteration count checked separately",
        "",
        "## Recommended parameters",
        "",
        f"- lambda_g = {float(selected['lam_g']):g}",
        f"- K = {int(selected['K'])}",
        f"- search max_iter = {int(selected['max_iter'])}",
        f"- deployment max_iter = {int(selected['deployment_max_iter'])}",
        f"- calibration selection score = {float(selected['selection_score']):.4f}",
        f"- calibration mean SNR gain = {float(selected['mean_snr_gain_db']):.3f} dB",
        f"- calibration mean diagnostic correlation = {float(selected['mean_diagnostic_corr']):.3f}",
        f"- calibration mean diagnostic envelope correlation = {float(selected['mean_diagnostic_envelope_corr']):.3f}",
        "",
        "## Holdout means",
        "",
        table.to_markdown(floatfmt=".4f"),
        "",
        "## Paired difference: recommended minus comparison",
        "",
        paired_table.to_markdown(floatfmt=".4f"),
        "",
        "### Recommended minus current-grid winner, with paired bootstrap 95% CI",
        "",
        paired[
            paired["comparison_model"] == "current_grid_winner"
        ][
            ["metric", "mean_paired_difference", "ci95_low", "ci95_high"]
        ].to_markdown(index=False, floatfmt=".4f"),
        "",
        "Positive differences favor the recommended model except for background_error_ratio, where a negative difference is better.",
        "",
        "## Iteration sensitivity",
        "",
        iteration_sensitivity.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Interpretation",
        "",
        "The search can identify a better denoising/preservation tradeoff than the previous grid winner, but no tested parameter setting reconstructs the stochastic murmur with positive masked diagnostic SNR on average. Hyperparameter tuning improves the compromise; it does not solve the underlying single-channel identifiability problem.",
    ]
    (out_dir / "SEARCH_REVIEW.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Staged, holdout-validated DMR-PG hyperparameter search.")
    parser.add_argument("--out-dir", type=Path, default=Path("results_hyperparameter_search"))
    parser.add_argument("--fs", type=float, default=1000.0)
    parser.add_argument("--duration-s", type=float, default=5.0)
    parser.add_argument("--holdout-duration-s", type=float, default=8.0)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--deployment-max-iter", type=int, default=60)
    parser.add_argument("--preprocess-high-hz", type=float, default=300.0)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    calibration_specs = CALIBRATION_SPECS[:4] if args.quick else CALIBRATION_SPECS
    holdout_specs = HOLDOUT_SPECS[:4] if args.quick else HOLDOUT_SPECS
    calibration_cases = build_cases(
        calibration_specs, args.fs, args.duration_s, args.preprocess_high_hz
    )
    holdout_cases = build_cases(
        holdout_specs, args.fs, args.holdout_duration_s, args.preprocess_high_hz
    )

    if args.quick:
        lam_g_values = [0.0, 0.02, 0.04, 0.08, 0.15]
        k_values = [8, 16, 32]
    else:
        lam_g_values = [0.0, 0.001, 0.003, 0.006, 0.01, 0.02, 0.04, 0.08, 0.12, 0.18, 0.30, 0.50]
        k_values = [4, 8, 16, 24, 32, 48]
    stage1_grid = [
        DenoiseParams(lam_g=lam_g, K=K, max_iter=args.max_iter)
        for lam_g in lam_g_values
        for K in k_values
    ]
    stage1, stage1_detail = evaluate_grid(calibration_cases, stage1_grid, "stage1_prior")
    stage1.to_csv(out_dir / "stage1_prior_grid.csv", index=False)
    stage1_detail.to_csv(out_dir / "stage1_case_metrics.csv", index=False)

    stage1_winner = select_row(stage1)
    if args.quick:
        center_lam_g = float(stage1_winner["lam_g"])
        local_lam_g = sorted(set(center_lam_g * multiplier for multiplier in [0.5, 1.0, 1.5]))
        local_k = sorted(set([max(4, int(stage1_winner["K"]) // 2), int(stage1_winner["K"]), min(48, int(stage1_winner["K"]) * 2)]))
    else:
        center_lam_g = float(stage1_winner["lam_g"])
        local_lam_g = sorted(
            set(
                float(np.clip(center_lam_g * multiplier, 0.0, 0.5))
                for multiplier in [0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5, 2.0]
            )
        )
        center_k = int(stage1_winner["K"])
        local_k = sorted(set(int(np.clip(center_k + offset, 4, 48)) for offset in [-12, -8, -4, 0, 4, 8, 16]))
    stage2_grid = unique_params(
        DenoiseParams(
            lam_g=lam_g,
            K=K,
            max_iter=args.max_iter,
        )
        for lam_g in local_lam_g
        for K in local_k
    )
    stage2, stage2_detail = evaluate_grid(calibration_cases, stage2_grid, "stage2_refined")
    stage2.to_csv(out_dir / "stage2_refined_grid.csv", index=False)
    stage2_detail.to_csv(out_dir / "stage2_case_metrics.csv", index=False)
    selected = select_parsimonious_row(stage2).copy()
    selected["deployment_max_iter"] = max(args.max_iter, args.deployment_max_iter)
    selected.to_frame().T.to_csv(out_dir / "selected_hyperparameters.csv", index=False)
    selected_params = params_from_row(selected, int(selected["deployment_max_iter"]))

    combined = pd.concat([stage1, stage2], ignore_index=True)
    waveform_pool = combined[
        (combined["min_snr_gain_db"] >= 0.5)
        & (combined["mean_transient_preservation"] >= 0.70)
    ]
    waveform_row = waveform_pool.loc[waveform_pool["mean_diagnostic_corr"].idxmax()]
    aggressive_pool = combined[combined["mean_transient_preservation"] >= 0.50]
    aggressive_row = aggressive_pool.loc[aggressive_pool["mean_snr_gain_db"].idxmax()]

    models = {
        "raw_bandpass": None,
        "recommended": selected_params,
        "waveform_priority": params_from_row(waveform_row, int(selected["deployment_max_iter"])),
        "aggressive_snr": params_from_row(aggressive_row, int(selected["deployment_max_iter"])),
        "current_grid_winner": DenoiseParams(
            lam_g=0.15,
            K=16,
            max_iter=int(selected["deployment_max_iter"]),
        ),
    }
    holdout = evaluate_models(holdout_cases, models)
    holdout.to_csv(out_dir / "holdout_case_metrics.csv", index=False)
    holdout_summary = bootstrap_summary(holdout, SEARCH_METRICS)
    holdout_summary.to_csv(out_dir / "holdout_summary_bootstrap.csv", index=False)

    paired_frames = []
    for comparison in ["current_grid_winner", "waveform_priority", "aggressive_snr"]:
        paired_frames.append(
            paired_bootstrap(holdout, "recommended", comparison, SEARCH_METRICS)
        )
    paired = pd.concat(paired_frames, ignore_index=True)
    paired.to_csv(out_dir / "paired_holdout_comparison.csv", index=False)

    iteration_rows = []
    iteration_cases = holdout_cases[:4]
    for max_iter in [10, 20, 30, 60, 100]:
        params = DenoiseParams(
            lam_g=selected_params.lam_g,
            K=selected_params.K,
            max_iter=max_iter,
        )
        frame = evaluate_models(iteration_cases, {f"iter_{max_iter}": params})
        iteration_rows.append(
            {
                "max_iter": max_iter,
                "mean_actual_iterations": float(frame["iterations"].mean()),
                "mean_snr_gain_db": float(frame["snr_gain_db"].mean()),
                "mean_diagnostic_corr": float(frame["diagnostic_corr"].mean()),
                "mean_diagnostic_envelope_corr": float(frame["diagnostic_envelope_corr"].mean()),
                "mean_transient_preservation": float(frame["transient_preservation"].mean()),
                "mean_runtime_s": float(frame["runtime_s"].mean()),
            }
        )
    iteration_sensitivity = pd.DataFrame(iteration_rows)
    iteration_sensitivity.to_csv(out_dir / "iteration_sensitivity.csv", index=False)

    save_search_figures(stage1, stage2, selected, holdout, out_dir)
    write_report(
        out_dir,
        selected,
        holdout_summary,
        paired,
        iteration_sensitivity,
        {"stage1": len(stage1), "stage2": len(stage2)},
    )
    config = {
        "calibration_specs": [
            {**asdict(spec), "config": asdict(spec.config)} for spec in calibration_specs
        ],
        "holdout_specs": [
            {**asdict(spec), "config": asdict(spec.config)} for spec in holdout_specs
        ],
        "models": {
            name: None if params is None else asdict(params) for name, params in models.items()
        },
        "selection_constraints": {
            "mean_diagnostic_corr_min": 0.30,
            "mean_diagnostic_envelope_corr_min": 0.30,
            "mean_diagnostic_energy_fidelity_min": 0.35,
            "mean_transient_preservation_min": 0.70,
            "min_case_snr_gain_db": 0.50,
        },
    }
    (out_dir / "search_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Wrote hyperparameter search results to {out_dir}")


if __name__ == "__main__":
    main()
