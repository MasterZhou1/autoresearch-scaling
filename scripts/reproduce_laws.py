#!/usr/bin/env python3
"""Reproduce the core Depth, Reach, and Width scaling laws from the Hugging Face release.

Reads `manifest/runs.parquet` and `manifest/experiments.parquet` from
`MasterZhou/autoresearch-scaling` (downloaded via `scripts/download_dataset.py`, or
fetched automatically with `--download`), or runs on a compact offline synthetic fixture
with `--demo`.

Usage:
    python scripts/reproduce_laws.py --download
    python scripts/reproduce_laws.py --data data/hf_dataset
    python scripts/reproduce_laws.py --demo
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis.fit_laws import (
    exact_best_of_n,
    fit_depth_exponential,
    fit_depth_log_linear,
    fit_depth_power_law,
    fit_width_hard_edge,
    fit_width_log_linear,
    gaussian_best_of_n,
    paired_branch_test,
    predict_depth,
    predict_width,
    round_mean_work_curve,
)


def _rows_by_run(exps: pd.DataFrame) -> dict[str, list[dict]]:
    """Group experiments DataFrame into sorted per-run round dicts with cumulative generated tokens."""
    grouped: dict[str, list[dict]] = {}
    for run_id, df in exps.sort_values(["run_id", "round"]).groupby("run_id", sort=True):
        cum_w = 0.0
        rows: list[dict] = []
        for rec in df.to_dict(orient="records"):
            gen = rec.get("generated_tokens")
            if gen is not None and not pd.isna(gen):
                cum_w += float(gen)
            best = rec.get("best_after")
            rows.append(
                {
                    "run": str(run_id),
                    "round": int(rec["round"]),
                    "best_after": float(best) if best is not None and not pd.isna(best) else np.nan,
                    "cum_generated_tokens": cum_w,
                }
            )
        grouped[str(run_id)] = rows
    return grouped


def reproduce_from_parquet(data_dir: Path) -> dict:
    """Run Depth, Reach, and Width analyses from manifest/runs.parquet and manifest/experiments.parquet."""
    runs = pd.read_parquet(data_dir / "manifest" / "runs.parquet")
    exps = pd.read_parquet(data_dir / "manifest" / "experiments.parquet")

    solo_ids = set(runs[(runs["stage"] == "p1-vliw") & (runs["mechanism"] == "independent")]["run_id"])
    team_ids = set(runs[(runs["stage"] == "p1-vliw") & (runs["mechanism"] == "shared_pool")]["run_id"])

    solo = _rows_by_run(exps[(exps["stage"] == "p1-vliw") & (exps["run_id"].isin(solo_ids))])
    shared_team = _rows_by_run(exps[(exps["stage"] == "p1-vliw") & (exps["run_id"].isin(team_ids))])
    plateau = _rows_by_run(exps[exps["stage"] == "plateau-stock"])
    branches = _rows_by_run(exps[exps["stage"] == "vliw-branch-322"])
    branch_starts = dict(
        zip(
            runs[runs["stage"] == "vliw-branch-322"]["run_id"],
            runs[runs["stage"] == "vliw-branch-322"]["start_score"],
        )
    )

    # --- 1. Depth: effective-work collapse & out-of-sample forecast ---
    w_solo_raw, l_solo_raw, w_solo_grid, l_solo_grid = round_mean_work_curve(solo, min_round=2, n_log_points=30)
    w_ref_raw, l_ref_raw, w_ref_grid, l_ref_grid = round_mean_work_curve(plateau, min_round=2, n_log_points=40)

    depth_solo_fit = fit_depth_power_law(w_solo_grid, l_solo_grid, lower_is_better=True)
    depth_refresh_fit = fit_depth_power_law(w_ref_grid, l_ref_grid, lower_is_better=True)
    depth_log_fit = fit_depth_log_linear(w_solo_grid, l_solo_grid, lower_is_better=True)
    depth_exp_fit = fit_depth_exponential(w_solo_grid, l_solo_grid, lower_is_better=True)

    stop_w = float(w_solo_raw[-1])
    solo_at_stop_w = float(l_solo_raw[-1])
    refresh_at_stop_w = float(np.interp(stop_w, w_ref_raw, l_ref_raw))
    solo_r120 = float(np.mean([rows[-1]["best_after"] for rows in solo.values()]))
    refresh_r120 = float(
        np.mean([next(r["best_after"] for r in rows if r["round"] == 120) for rows in plateau.values()])
    )

    horizon_w = 6.0e6
    actual_6m = float(np.interp(horizon_w, w_ref_raw, l_ref_raw))
    pred_pl_6m = float(predict_depth(depth_solo_fit, [horizon_w])[0])
    pred_log_6m = float(predict_depth(depth_log_fit, [horizon_w])[0])
    pred_exp_6m = float(predict_depth(depth_exp_fit, [horizon_w])[0])

    # --- 2. Reach: paired session-floor branches from 16 stalled r60 VLIW commits ---
    refresh_end, cont_end = [], []
    used_solo: set[str] = set()
    for b_id, b_rows in sorted(branches.items()):
        start_score = float(branch_starts[b_id])
        match_id = next(
            (
                s_id
                for s_id, s_rows in sorted(solo.items())
                if s_id not in used_solo and any(r["round"] == 60 and r["best_after"] == start_score for r in s_rows)
            ),
            None,
        )
        if match_id is not None:
            used_solo.add(match_id)
            s90 = next(r["best_after"] for r in solo[match_id] if r["round"] == 90)
            refresh_end.append(b_rows[-1]["best_after"])
            cont_end.append(s90)
    reach_test = paired_branch_test(refresh_end, cont_end, lower_is_better=True)

    # --- 3. Width: exact best-of-N hard-edge 1/N fit on 16 independent VLIW sessions ---
    solo_final = np.array([rows[-1]["best_after"] for rows in solo.values()], dtype=float)
    ns = np.array([1, 2, 4, 8, 16], dtype=int)
    ns_f, bon = exact_best_of_n(solo_final, ns, lower_is_better=True)
    w_recip = fit_width_hard_edge(ns_f, bon, lower_is_better=True, fixed_reciprocal=True)
    w_free = fit_width_hard_edge(ns_f, bon, lower_is_better=True, fixed_reciprocal=False)
    w_log = fit_width_log_linear(ns_f, bon, lower_is_better=True)
    w_gauss = gaussian_best_of_n(solo_final, ns, lower_is_better=True)

    # Compare 2-agent sharing teams (pt-a1/pt-a2 .. pt-f1/pt-f2) against exact independent best-of-2
    team_groups: dict[str, list[float]] = {}
    for rid, rows in shared_team.items():
        t_id = rid[:-1] if rid and rid[-1].isdigit() else rid
        team_groups.setdefault(t_id, []).append(float(rows[-1]["best_after"]))
    team_bests = [min(vals) for vals in team_groups.values()]

    return {
        "corpus": {"total_runs": int(len(runs)), "total_experiments": int(len(exps))},
        "depth": {
            "n_solo": len(solo),
            "n_refresh": len(plateau),
            "solo_r120": solo_r120,
            "refresh_r120": refresh_r120,
            "round_gap_pct": 100.0 * abs(solo_r120 - refresh_r120) / refresh_r120,
            "solo_at_stop_w": solo_at_stop_w,
            "refresh_at_stop_w": refresh_at_stop_w,
            "stop_w_millions": stop_w / 1e6,
            "work_gap_pct": 100.0 * abs(solo_at_stop_w - refresh_at_stop_w) / refresh_at_stop_w,
            "solo_fit": depth_solo_fit,
            "refresh_fit": depth_refresh_fit,
            "actual_6m": actual_6m,
            "pred_power_law_6m": pred_pl_6m,
            "pred_log_linear_6m": pred_log_6m,
            "pred_exponential_6m": pred_exp_6m,
            "forecast_err_pct": 100.0 * abs(pred_pl_6m - actual_6m) / actual_6m,
        },
        "reach": reach_test,
        "width": {
            "ns": ns.tolist(),
            "best_of_n": bon.tolist(),
            "reciprocal_fit": w_recip,
            "free_fit": w_free,
            "log_linear_fit": w_log,
            "gaussian_n16": float(w_gauss[-1]),
            "team_mean_best": float(np.mean(team_bests)) if team_bests else None,
            "indep_best_of_2": float(bon[1]),
        },
    }


def reproduce_demo() -> dict:
    """Offline synthetic fixture verifying all three scaling-law estimators."""
    rng = np.random.default_rng(42)

    w_fit = np.geomspace(1.5e5, 7.5e5, 20)
    true_floor, true_c, true_alpha = 1015.0, 1.2e8, 1.0
    y_fit = true_floor + true_c * np.power(w_fit, -true_alpha) + rng.normal(0.0, 1.5, size=len(w_fit))
    fit = fit_depth_power_law(w_fit, y_fit, lower_is_better=True)
    w_future = 6.0e6
    actual_future = true_floor + true_c * (w_future ** (-true_alpha))
    pred_future = float(predict_depth(fit, [w_future])[0])

    control = 1160.0 + rng.normal(0.0, 15.0, size=16)
    treatment = control - rng.uniform(15.0, 65.0, size=16)
    reach = paired_branch_test(treatment, control, lower_is_better=True)

    pool = rng.uniform(1060.0, 1240.0, size=32)
    ns = np.array([1, 2, 4, 8, 16], dtype=int)
    ns_f, bon = exact_best_of_n(pool, ns, lower_is_better=True)
    w_recip = fit_width_hard_edge(ns_f, bon, lower_is_better=True, fixed_reciprocal=True)
    w_log = fit_width_log_linear(ns_f, bon, lower_is_better=True)
    w_gauss = gaussian_best_of_n(pool, ns, lower_is_better=True)

    return {
        "depth": {
            "solo_fit": fit,
            "actual_6m": actual_future,
            "pred_power_law_6m": pred_future,
            "forecast_err_pct": 100.0 * abs(pred_future - actual_future) / actual_future,
        },
        "reach": reach,
        "width": {
            "ns": ns.tolist(),
            "best_of_n": bon.tolist(),
            "reciprocal_fit": w_recip,
            "log_linear_fit": w_log,
            "gaussian_n16": float(w_gauss[-1]),
        },
    }


def print_report(summary: dict, *, demo: bool = False) -> None:
    header = "Synthetic Demo Verification" if demo else "Hugging Face Release Reproduction (VLIW Claude Haiku 5.5)"
    print(f"=== {header} ===\n")
    if not demo and "corpus" in summary:
        c = summary["corpus"]
        print(f"Loaded manifest: {c['total_runs']:,} study runs, {c['total_experiments']:,} experiments\n")

    d = summary["depth"]
    sf = d["solo_fit"]
    print("1. Depth: Effective-Work Power Law  L(W) = L*_pi + c_W * W^(-alpha_W)")
    if not demo:
        print(
            f"   Round-120 split:  solo={d['solo_r120']:.1f} cyc vs refresh={d['refresh_r120']:.1f} cyc "
            f"(gap {d['round_gap_pct']:.1f}%)"
        )
        print(
            f"   Token-{d['stop_w_millions']:.2f}M align: solo={d['solo_at_stop_w']:.1f} cyc vs "
            f"refresh={d['refresh_at_stop_w']:.1f} cyc (gap {d['work_gap_pct']:.1f}%)"
        )
        rf = d["refresh_fit"]
        print(f"   Full refresh fit: L*_pi={rf.floor:.1f} cyc, alpha_W={rf.exponent:.2f} (R^2={rf.r2:.4f})")
    print(f"   Stopped-solo fit: L*_pi={sf.floor:.1f} cyc, alpha_W={sf.exponent:.2f} (R^2={sf.r2:.4f})")
    print(
        f"   8x forecast (6M tokens): power-law={d['pred_power_law_6m']:.1f} vs actual={d['actual_6m']:.1f} cyc "
        f"(error {d['forecast_err_pct']:.2f}%)"
    )
    if not demo:
        print(
            f"   Baselines at 6M tokens:  log-linear={d['pred_log_linear_6m']:.1f} cyc, "
            f"exponential={d['pred_exponential_6m']:.1f} cyc"
        )

    r = summary["reach"]
    print("\n2. Reach: Session-Floor Paired Branches (Identical Stalled Commits)")
    print(
        f"   Refresh vs continuation: +{r.mean_gain:.1f} +/- {r.se_gain:.1f} cyc saved "
        f"({r.wins}/{r.n} wins, exact sign-flip p = {r.p_value:.2e})"
    )

    w = summary["width"]
    wr = w["reciprocal_fit"]
    wl = w["log_linear_fit"]
    print("\n3. Width: Parallel Best-of-N Hard Edge  L(N) = L_edge + c_N / N")
    pairs = ", ".join(f"N={n}: {val:.1f}" for n, val in zip(w["ns"], w["best_of_n"]))
    print(f"   Exact best-of-N:  {pairs} cyc")
    print(
        f"   1/N hard-edge:    L_edge={wr.edge:.1f} cyc, c_N={wr.coeff:.1f} (RMSE={wr.rmse:.2f} cyc)"
    )
    print(f"   Log-linear base:  RMSE={wl.rmse:.2f} cyc | Gaussian at N=16: {w['gaussian_n16']:.1f} cyc")
    if not demo and w.get("team_mean_best") is not None:
        print(
            f"   Sharing pairs vs solo best-of-2: team={w['team_mean_best']:.1f} cyc vs "
            f"best-of-2={w['indep_best_of_2']:.1f} cyc"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce Depth, Reach, and Width scaling laws from MasterZhou/autoresearch-scaling."
    )
    parser.add_argument("--data", type=Path, default=Path("data/hf_dataset"), help="Downloaded dataset directory")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download Parquet manifests (~7 MB) from Hugging Face before running if not already present",
    )
    parser.add_argument(
        "--revision",
        default="v1.0",
        help="Hugging Face dataset revision/tag when using --download (default: v1.0)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run offline on a deterministic synthetic fixture without downloading data",
    )
    args = parser.parse_args(argv)

    if args.demo:
        print_report(reproduce_demo(), demo=True)
        return 0

    required = args.data / "manifest" / "experiments.parquet"
    if not required.is_file():
        if args.download:
            from scripts.download_dataset import download_dataset

            download_dataset(args.data, subset="manifest", revision=args.revision)
        else:
            parser.error(
                f"{required} not found. Run `python scripts/download_dataset.py --out {args.data}` "
                "or pass `--download` (or `--demo` for offline verification)."
            )

    print_report(reproduce_from_parquet(args.data), demo=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
