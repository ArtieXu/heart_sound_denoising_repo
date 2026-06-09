from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.pcg_denoise.algorithms import dmr_ogs, dmr_ogs_restart, fista_ogs
from src.pcg_denoise.calibration import (
    DenoiseParams,
    calibrate_params,
    default_parameter_grid,
    run_first_order_methods,
    synthetic_metrics,
)
from src.pcg_denoise.final_plots import (
    save_convergence_plot,
    save_metric_bars,
    save_pareto_plot,
    save_simple_murmur_waveform,
    save_synthetic_spectrogram_stack,
    save_synthetic_timeseries,
)
from src.pcg_denoise.murmur import MurmurConfig, load_murmur_profile
from src.pcg_denoise.synthetic import make_synthetic_case


def main() -> None:
    parser = argparse.ArgumentParser(description="Run final-report synthetic calibration and diagnostic-preservation experiments.")
    parser.add_argument("--out-dir", type=str, default="results_final")
    parser.add_argument("--fs", type=float, default=1000.0)
    parser.add_argument("--duration-s", type=float, default=10.0)
    parser.add_argument("--max-iter", type=int, default=25)
    parser.add_argument("--murmur-profile", type=Path, default=None)
    parser.add_argument("--preprocess-high-hz", type=float, default=300.0)
    parser.add_argument("--lam-g", type=float, default=0.04)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--quick", action="store_true", help="Use a smaller parameter grid for smoke testing.")
    args = parser.parse_args()
    profile = load_murmur_profile(args.murmur_profile)

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    data_dir = out_dir / "synthetic_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Validation cases span distinct murmur morphologies and are separate from
    # the showcase seeds below.
    # Use a shorter calibration horizon than the showcase simulations so that
    # the grid search remains lightweight and reproducible on laptops.
    cal_duration_s = min(float(args.duration_s), 5.0)
    calibration_cases = [
        make_synthetic_case(
            "murmur",
            "speech_motion",
            snr_db=-2.0,
            fs=args.fs,
            duration_s=cal_duration_s,
            seed=10,
            murmur_config=MurmurConfig(
                timing="early_systolic",
                shape="decrescendo",
                pitch="medium",
                quality="harsh",
                grade=2,
            ),
            murmur_profile_path=args.murmur_profile,
            preprocess_high_hz=args.preprocess_high_hz,
        ),
        make_synthetic_case(
            "murmur",
            "walking_impulse",
            snr_db=-3.0,
            fs=args.fs,
            duration_s=cal_duration_s,
            seed=20,
            murmur_config=MurmurConfig(
                timing="holosystolic",
                shape="plateau",
                pitch="low",
                quality="blowing",
                grade=2,
            ),
            murmur_profile_path=args.murmur_profile,
            preprocess_high_hz=args.preprocess_high_hz,
        ),
    ]
    if args.quick:
        grid = [
            DenoiseParams(lam_g=0.02, K=16, max_iter=12),
            DenoiseParams(lam_g=0.04, K=32, max_iter=12),
            DenoiseParams(lam_g=0.08, K=24, max_iter=12),
        ]
    else:
        grid = default_parameter_grid(max_iter=int(args.max_iter))

    cal_df, _ = calibrate_params(calibration_cases, grid)
    cal_df.to_csv(out_dir / "hyperparameter_grid.csv", index=False)

    selected = DenoiseParams(
        lam_g=float(args.lam_g),
        K=int(args.group_size),
        max_iter=int(args.max_iter),
    )
    selected_rows = cal_df[
        np.isclose(cal_df["lam_g"], selected.lam_g)
        & (cal_df["K"].astype(int) == selected.K)
    ]
    if selected_rows.empty:
        raise ValueError("Selected lambda_g/K pair must be present in the calibration grid.")
    selected_evidence = selected_rows.iloc[0]
    selected_evidence.to_frame().T.to_csv(out_dir / "selected_hyperparameters.csv", index=False)
    save_pareto_plot(cal_df, selected_evidence, fig_dir / "01_hyperparameter_pareto.png")

    experiment_specs = [
        (
            "murmur_diamond_high_speech",
            MurmurConfig("holosystolic", "diamond", "high", "harsh", 3),
            "speech_motion",
            -2.0,
            101,
        ),
        (
            "murmur_plateau_low_walking",
            MurmurConfig("holosystolic", "plateau", "low", "blowing", 2),
            "walking_impulse",
            -3.0,
            202,
        ),
        (
            "murmur_decrescendo_medium_speech",
            MurmurConfig("early_systolic", "decrescendo", "medium", "harsh", 2),
            "speech_motion",
            -2.5,
            303,
        ),
        (
            "murmur_musical_mid_speech",
            MurmurConfig("mid_systolic", "diamond", "high", "musical", 1),
            "speech_motion",
            -1.5,
            404,
        ),
    ]
    all_rows = []
    summary = {
        "objective": "data fidelity plus overlapping-group sparse derivative prior; no Huber term",
        "selected_hyperparameters": {
            "lam_g": selected.lam_g,
            "K": selected.K,
            "selection_source": "results_hyperparameter_search holdout-validated operating point",
        },
        "murmur_profile": {
            "source_dataset": profile["source_dataset"],
            "source_doi": profile["source_doi"],
            "canonical_fs_hz": profile["canonical_fs_hz"],
            "ar_order": profile["ar_order"],
        },
        "experiments": {},
    }

    for name, murmur_config, noise, snr, seed in experiment_specs:
        case = make_synthetic_case(
            "murmur",
            noise,
            snr_db=snr,
            fs=args.fs,
            duration_s=args.duration_s,
            seed=seed,
            murmur_config=murmur_config,
            murmur_profile_path=args.murmur_profile,
            preprocess_high_hz=args.preprocess_high_hz,
        )
        methods = run_first_order_methods(case, selected, include_guard=True)
        mets = synthetic_metrics(case, methods)
        np.savez(
            data_dir / f"{name}.npz",
            fs=np.asarray(case.fs),
            t=case.t,
            clean_target=case.clean_target,
            clean_normal=case.clean_normal,
            diagnostic_component=case.diagnostic_component,
            noise_component=case.noise_component,
            raw_noisy=case.raw_noisy,
            noisy=case.noisy,
            **{f"method_{k}": v for k, v in methods.items()},
            **{f"mask_{k}": v.astype(np.uint8) for k, v in case.masks.items()},
        )
        for method, vals in mets.items():
            all_rows.append({"scenario": name, "method": method, **vals})
        plot_methods = {
            "bandpass_only": methods["bandpass_only"],
            "dmr_ogs": methods["dmr_ogs"],
            "transient_guard": methods["transient_guard"],
        }
        save_synthetic_timeseries(case, plot_methods, fig_dir / f"02_{name}_timeseries.png")
        if name == "murmur_diamond_high_speech":
            save_simple_murmur_waveform(
                case,
                methods["dmr_ogs"],
                fig_dir / "00_simple_murmur_waveform.png",
            )
        save_synthetic_spectrogram_stack(case, plot_methods, fig_dir / f"03_{name}_spectrogram.png")
        mdf = pd.DataFrame([{"method": m, **v} for m, v in mets.items()])
        save_metric_bars(mdf, fig_dir / f"04_{name}_metric_bars.png", scenario=name)
        summary["experiments"][name] = {"meta": case.meta, "metrics": mets}

    metrics_df = pd.DataFrame(all_rows)
    metrics_df.to_csv(out_dir / "synthetic_experiment_metrics.csv", index=False)

    # Solver convergence starts from the same single-channel noisy PCG.
    case = make_synthetic_case(
        "murmur",
        "speech_motion",
        snr_db=-2.0,
        fs=args.fs,
        duration_s=args.duration_s,
        seed=505,
        murmur_config=MurmurConfig("holosystolic", "diamond", "high", "harsh", 3),
        murmur_profile_path=args.murmur_profile,
        preprocess_high_hz=args.preprocess_high_hz,
    )
    preclean = case.noisy
    dmr = dmr_ogs(preclean, lam_g=selected.lam_g, K=selected.K, eps=selected.eps, max_iter=selected.max_iter, tol=1e-6)
    admr = dmr_ogs_restart(preclean, lam_g=selected.lam_g, K=selected.K, eps=selected.eps, max_iter=selected.max_iter, tol=1e-6)
    fista = fista_ogs(preclean, lam_g=selected.lam_g, K=selected.K, eps=selected.eps, max_iter=selected.max_iter, L0=1.0, tol=1e-6)
    save_convergence_plot(
        {
            "DMR-PG": (dmr.iter_times, dmr.objective),
            "Accelerated DMR-PG": (admr.iter_times, admr.objective),
            "FISTA": (fista.iter_times, fista.objective),
        },
        fig_dir / "05_solver_convergence_synthetic.png",
    )
    summary["solver_convergence"] = {
        "dmr_pg_time_s": float(dmr.time_s),
        "accelerated_dmr_pg_time_s": float(admr.time_s),
        "fista_time_s": float(fista.time_s),
        "dmr_pg_final_objective": float(dmr.objective[-1]),
        "accelerated_dmr_pg_final_objective": float(admr.objective[-1]),
        "fista_final_objective": float(fista.objective[-1]),
    }

    with open(out_dir / "summary_final.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    lines = [
        "# Final synthetic experiment summary",
        "",
        "## Selected hyperparameters",
        "",
        f"- lambda_g = {selected.lam_g}",
        f"- K = {selected.K}",
        "",
        "The synthetic objective contains only data fidelity and the overlapping-group sparse derivative prior. There is no Huber or reference term.",
        "",
        "The selected point is chosen from the Pareto front using a weighted rule that balances SNR improvement, ground-truth murmur preservation, transient preservation, cycle consistency, and background error.",
        "",
        "All synthetic experiments are single-channel. No dev_2 or shoulder signal is used.",
        "",
        "## Main output files",
        "",
        "- `hyperparameter_grid.csv`",
        "- `selected_hyperparameters.csv`",
        "- `synthetic_experiment_metrics.csv`",
        "- `figures/01_hyperparameter_pareto.png`",
        "- `figures/03_murmur_diamond_high_speech_spectrogram.png`",
        "- `figures/03_murmur_plateau_low_walking_spectrogram.png`",
        "- `figures/03_murmur_decrescendo_medium_speech_spectrogram.png`",
        "- `figures/03_murmur_musical_mid_speech_spectrogram.png`",
        "- `figures/05_solver_convergence_synthetic.png`",
    ]
    (out_dir / "README_final_experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote final experiment results to {out_dir}")


if __name__ == "__main__":
    main()
