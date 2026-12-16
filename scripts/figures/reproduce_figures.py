#!/usr/bin/env python3
"""Reproduce publication-quality Depth, Reach, and Width scaling figures from the HF release.

Reads `manifest/runs.parquet` and `manifest/experiments.parquet` from
`MasterZhou/autoresearch-scaling` (rev `v1.0`) and writes three crisp vector PDF + PNG
figures covering the paper's three core scaling laws:

  1. `fig_depth_law.{pdf,png}`  — Rounds divergence vs. generated-token collapse & 8x forecast
  2. `fig_reach_floors.{pdf,png}` — Paired branches across Session, Idea, and Execution floors
  3. `fig_width_edge.{pdf,png}` — Parallel best-of-N 1/N hard-edge fit & sharing-team breakthrough

Usage:
    python scripts/figures/reproduce_figures.py --data data/hf_dataset --out outputs/figures
    python scripts/figures/reproduce_figures.py --download --out outputs/figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent.parent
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

PALETTE = {
    "solo": "#C86D2D",
    "refresh": "#1F5A8A",
    "fit": "#111827",
    "muted": "#6B7280",
    "bad": "#B91C1C",
    "good": "#0F766E",
    "grid": "#E5E7EB",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9CA3AF",
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=240)
    plt.close(fig)


def plot_depth_law(runs: pd.DataFrame, exps: pd.DataFrame, out_dir: Path) -> None:
    solo_ids = set(runs[(runs["stage"] == "p1-vliw") & (runs["mechanism"] == "independent")]["run_id"])
    solo = _rows_by_run(exps[(exps["stage"] == "p1-vliw") & (exps["run_id"].isin(solo_ids))])
    plateau = _rows_by_run(exps[exps["stage"] == "plateau-stock"])

    # Round-indexed means (rounds 1..120)
    rounds = np.arange(1, 121)
    solo_r_mat = np.array([[next((r["best_after"] for r in rows if r["round"] == t), np.nan) for t in rounds] for rows in solo.values()])
    ref_r_mat = np.array([[next((r["best_after"] for r in rows if r["round"] == t), np.nan) for t in rounds] for rows in plateau.values()])
    solo_r_mean = np.nanmean(solo_r_mat, axis=0)
    ref_r_mean = np.nanmean(ref_r_mat, axis=0)

    # Effective-work curves & fits
    w_solo_raw, l_solo_raw, w_solo_grid, l_solo_grid = round_mean_work_curve(solo, min_round=2, n_log_points=30)
    w_ref_raw, l_ref_raw, _, _ = round_mean_work_curve(plateau, min_round=2, n_log_points=40)

    pl_fit = fit_depth_power_law(w_solo_grid, l_solo_grid, lower_is_better=True)
    log_fit = fit_depth_log_linear(w_solo_grid, l_solo_grid, lower_is_better=True)
    exp_fit = fit_depth_exponential(w_solo_grid, l_solo_grid, lower_is_better=True)

    w_ext = np.geomspace(float(w_solo_grid[0]), 6.5e6, 160)
    pred_pl = predict_depth(pl_fit, w_ext)
    pred_log = predict_depth(log_fit, w_ext)
    pred_exp = predict_depth(exp_fit, w_ext)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)

    ax1.plot(rounds, solo_r_mean, color=PALETTE["solo"], lw=2.2, label=f"Single session (n={len(solo)})")
    ax1.plot(rounds, ref_r_mean, color=PALETTE["refresh"], lw=2.2, label=f"Stall refresh (n={len(plateau)})")
    ax1.set_title("(a) Rounds split single sessions from refreshes")
    ax1.set_xlabel("Optimization round")
    ax1.set_ylabel("VLIW kernel runtime (cycles, lower is faster)")
    ax1.set_ylim(950, 1560)
    ax1.legend(loc="upper right")

    ax2.plot(w_solo_raw / 1e6, l_solo_raw, color=PALETTE["solo"], lw=2.5, label="Single session (fit window <= 0.75M)")
    ax2.plot(w_ref_raw / 1e6, l_ref_raw, color=PALETTE["refresh"], lw=2.5, label="Stall refresh (unseen out-of-sample)")
    ax2.plot(w_ext / 1e6, pred_pl, "--", color=PALETTE["fit"], lw=1.8, label=f"Power law (L*={pl_fit.floor:.0f}, a={pl_fit.exponent:.2f})")
    ax2.plot(w_ext / 1e6, pred_log, ":", color=PALETTE["bad"], lw=1.6, label="Log-linear (overshoots)")
    ax2.plot(w_ext / 1e6, pred_exp, "-.", color=PALETTE["muted"], lw=1.5, label="Exponential (stalls early)")
    ax2.axvline(w_solo_raw[-1] / 1e6, color=PALETTE["muted"], lw=1.0, ls=":")
    ax2.set_xscale("log")
    ax2.set_xlim(0.18, 7.0)
    ax2.set_xticks([0.25, 0.5, 1.0, 2.0, 5.0])
    ax2.set_xticklabels(["0.25M", "0.5M", "1M", "2M", "5M"])
    ax2.set_title("(b) Generated tokens W collapse curves & forecast 8x ahead")
    ax2.set_xlabel("Cumulative generated tokens W (millions, log scale)")
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout()
    _save(fig, out_dir, "fig_depth_law")


def plot_reach_floors(runs: pd.DataFrame, exps: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.5, 3.8))

    # Panel A: Session floor (VLIW r60 matched 10-round gain: continue r70 vs worn summary r10 vs clean refresh r10)
    solo_vliw = exps[(exps["stage"] == "p1-vliw") & (exps["run_id"].isin(set(runs[(runs["stage"] == "p1-vliw") & (runs["mechanism"] == "independent")]["run_id"])))]
    br_vliw = runs[runs["stage"] == "vliw-branch-322"]
    br_exps = exps[exps["stage"] == "vliw-branch-322"]
    sb = runs[runs["stage"] == "summary-branch"]
    used: set[str] = set()
    ref_gains_10, cont_gains_10 = [], []
    for _, br in br_vliw.iterrows():
        s0 = float(br["start_score"])
        cand = solo_vliw[(solo_vliw["round"] == 60) & (solo_vliw["best_after"] == s0) & (~solo_vliw["run_id"].isin(used))]
        if len(cand) > 0:
            rid = str(cand.iloc[0]["run_id"])
            used.add(rid)
            r70 = float(solo_vliw[(solo_vliw["run_id"] == rid) & (solo_vliw["round"] == 70)]["best_after"].iloc[0])
            br_r10 = float(br_exps[(br_exps["run_id"] == br["run_id"]) & (br_exps["round"] == 10)]["best_after"].iloc[0])
            ref_gains_10.append(s0 - br_r10)
            cont_gains_10.append(s0 - r70)
    sb_gains = (sb["start_score"] - sb["best_search_score"]).to_numpy(dtype=float)

    vals_a = [np.mean(cont_gains_10), np.mean(sb_gains), np.mean(ref_gains_10)]
    labels_a = ["Continue\n(10 rds)", "Worn summary\n(10 rds)", "Clean refresh\n(10 rds)"]
    colors_a = [PALETTE["muted"], PALETTE["solo"], PALETTE["refresh"]]
    ax1.bar(labels_a, vals_a, color=colors_a, width=0.58)
    for i, v in enumerate(vals_a):
        ax1.text(i, v + 1.2, f"+{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_title("(a) Session floor (VLIW r60, 10 rds)")
    ax1.set_ylabel("Cycles saved from stalled commit")
    ax1.set_ylim(0, max(vals_a) * 1.22)

    # Panel B: Idea floor (Telemetry sealed bytes saved over placebo)
    th = runs[runs["stage"] == "telemetry-hint"]
    trev = runs[runs["stage"] == "telemetry-review"]
    p_map = {r["run_id"].replace("ti-", "")[:-1]: float(r["best_sealed_score"]) for _, r in th[th["run_id"].str.endswith("p")].iterrows()}
    h_map = {r["run_id"].replace("ti-", "")[:-1]: float(r["best_sealed_score"]) for _, r in th[th["run_id"].str.endswith("h")].iterrows()}
    hr_map = {r["run_id"].replace("tr-", ""): float(r["best_sealed_score"]) for _, r in trev[trev["run_id"].str.startswith("tr-")].iterrows()}
    or_map = {r["run_id"].replace("to-", ""): float(r["best_sealed_score"]) for _, r in trev[trev["run_id"].str.startswith("to-")].iterrows()}
    keys = sorted(set(p_map) & set(h_map) & set(hr_map) & set(or_map))
    g_hr = np.mean([p_map[k] - hr_map[k] for k in keys])
    g_hint = np.mean([p_map[k] - h_map[k] for k in keys])
    g_or = np.mean([p_map[k] - or_map[k] for k in keys])

    vals_b = [0.0, g_hr, g_hint, g_or]
    labels_b = ["Placebo\nrefresh", "Haiku\nreview", "1-line\nhint", "Opus\nreview"]
    colors_b = [PALETTE["muted"], PALETTE["refresh"], PALETTE["good"], "#4338CA"]
    ax2.bar(labels_b, vals_b, color=colors_b, width=0.6)
    for i, v in enumerate(vals_b):
        ax2.text(i, v + 12, f"+{v:.0f} B", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_title("(b) Idea floor (Telemetry codecs)")
    ax2.set_ylabel("Sealed bytes saved vs. placebo")
    ax2.set_ylim(0, max(vals_b) * 1.22)

    # Panel C: Execution floor (VLIW Haiku floor commits)
    cb_h = runs[(runs["stage"] == "ceiling-branch") & (runs["model"] == "claude-haiku-5-5")]
    cb_o = runs[(runs["stage"] == "ceiling-branch") & (runs["model"] == "claude-opus-5-5")]
    kt = runs[(runs["stage"] == "told-opus-kernel") & (runs["run_id"].str.startswith("kt-"))]
    sh = runs[runs["stage"] == "shell-ceiling-vliw"]
    ks = runs[runs["stage"] == "told-shell-kernel"]

    vals_c = [
        float((cb_h["start_score"] - cb_h["best_search_score"]).mean()),
        float((kt["start_score"] - kt["best_search_score"]).mean()),
        float((sh["start_score"] - sh["best_search_score"]).mean()),
        float((ks["start_score"] - ks["best_search_score"]).mean()),
        float((cb_o["start_score"] - cb_o["best_search_score"]).mean()),
    ]
    labels_c = ["Refresh", "Told\nOpus", "Live\nshell", "Shell+\nhints", "Opus\nupgrade"]
    colors_c = [PALETTE["muted"], PALETTE["muted"], PALETTE["solo"], PALETTE["refresh"], PALETTE["good"]]
    ax3.bar(labels_c, vals_c, color=colors_c, width=0.62)
    for i, v in enumerate(vals_c):
        ax3.text(i, v + 0.8, f"+{v:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax3.set_title("(c) Execution floor (VLIW 1,028 cyc)")
    ax3.set_ylabel("Cycles saved from floor commit")
    ax3.set_ylim(0, max(vals_c) * 1.22)

    fig.tight_layout()
    _save(fig, out_dir, "fig_reach_floors")


def plot_width_edge(runs: pd.DataFrame, exps: pd.DataFrame, out_dir: Path) -> None:
    solo_ids = set(runs[(runs["stage"] == "p1-vliw") & (runs["mechanism"] == "independent")]["run_id"])
    team_ids = set(runs[(runs["stage"] == "p1-vliw") & (runs["mechanism"] == "shared_pool")]["run_id"])
    solo_final = runs[(runs["stage"] == "p1-vliw") & (runs["run_id"].isin(solo_ids))]["best_search_score"].to_numpy(dtype=float)
    hold_final = runs[runs["stage"] == "width-holdout-vliw"]["best_search_score"].to_numpy(dtype=float)

    ns = np.array([1, 2, 4, 8, 16], dtype=int)
    ns_f, v_bon = exact_best_of_n(solo_final, ns, lower_is_better=True)
    v_rec = fit_width_hard_edge(ns_f, v_bon, lower_is_better=True, fixed_reciprocal=True)
    v_log = fit_width_log_linear(ns_f, v_bon, lower_is_better=True)
    v_gau = gaussian_best_of_n(solo_final, ns, lower_is_better=True)

    # 6 independent 2-agent sharing teams (pt-a1/pt-a2 .. pt-f1/pt-f2)
    t_df = runs[(runs["stage"] == "p1-vliw") & (runs["run_id"].isin(team_ids))]
    t_groups: dict[str, list[float]] = {}
    for _, row in t_df.iterrows():
        rid = str(row["run_id"])
        tid = rid[:-1] if rid and rid[-1].isdigit() else rid
        t_groups.setdefault(tid, []).append(float(row["best_search_score"]))
    team2_mean = float(np.mean([min(v) for v in t_groups.values()]))

    ns_f, h_bon = exact_best_of_n(hold_final, ns, lower_is_better=True)
    h_rec = fit_width_hard_edge(ns_f, h_bon, lower_is_better=True, fixed_reciprocal=True)
    h_log = fit_width_log_linear(ns_f, h_bon, lower_is_better=True)
    h_gau = gaussian_best_of_n(hold_final, ns, lower_is_better=True)

    n_dense = np.geomspace(1.0, 20.0, 120)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax1.scatter(ns, v_bon, color=PALETTE["refresh"], s=45, zorder=5, label="Exact independent best-of-N")
    ax1.plot(n_dense, predict_width(v_rec, n_dense), color=PALETTE["fit"], lw=2.0, label=f"1/N hard edge (L_edge={v_rec.edge:.0f}, RMSE {v_rec.rmse:.1f})")
    ax1.plot(n_dense, predict_width(v_log, n_dense), ":", color=PALETTE["bad"], lw=1.6, label=f"Log-linear (RMSE {v_log.rmse:.1f})")
    ax1.plot(ns, v_gau, "-.", color=PALETTE["muted"], lw=1.5, label="Gaussian extreme-value")
    ax1.axhline(v_rec.edge, color=PALETTE["refresh"], ls="--", lw=1.0, alpha=0.6)
    ax1.scatter([2], [team2_mean], color=PALETTE["good"], marker="D", s=65, zorder=6, label=f"2-agent sharing team ({team2_mean:.0f} cyc)")
    ax1.set_xscale("log")
    ax1.set_xticks(ns)
    ax1.set_xticklabels([str(n) for n in ns])
    ax1.set_title("(a) VLIW parallel best-of-N stalls on 1/N hard edge")
    ax1.set_xlabel("Parallel agents N (log scale)")
    ax1.set_ylabel("Best kernel runtime (cycles)")
    ax1.legend(loc="upper right", fontsize=8.2)

    ax2.scatter(ns, h_bon, color=PALETTE["refresh"], s=45, zorder=5, label="Held-out fresh 16 sessions (0/16 < 1,095)")
    ax2.plot(n_dense, predict_width(h_rec, n_dense), color=PALETTE["fit"], lw=2.0, label=f"1/N hard edge (L_edge={h_rec.edge:.0f}, RMSE {h_rec.rmse:.1f})")
    ax2.plot(n_dense, predict_width(h_log, n_dense), ":", color=PALETTE["bad"], lw=1.6, label=f"Log-linear (RMSE {h_log.rmse:.1f})")
    ax2.plot(ns, h_gau, "-.", color=PALETTE["muted"], lw=1.5, label="Gaussian extreme-value")
    ax2.axhline(h_rec.edge, color=PALETTE["refresh"], ls="--", lw=1.0, alpha=0.6)
    ax2.set_xscale("log")
    ax2.set_xticks(ns)
    ax2.set_xticklabels([str(n) for n in ns])
    ax2.set_title("(b) Held-out VLIW sessions confirm the same 1/N wall")
    ax2.set_xlabel("Parallel agents N (log scale)")
    ax2.set_ylabel("Best kernel runtime (cycles)")
    ax2.legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    _save(fig, out_dir, "fig_width_edge")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce core Depth, Reach, and Width figures from HF release.")
    parser.add_argument("--data", type=Path, default=Path("data/hf_dataset"), help="Downloaded HF dataset directory")
    parser.add_argument("--out", type=Path, default=Path("outputs/figures"), help="Output directory for PDF/PNG figures")
    parser.add_argument("--download", action="store_true", help="Download Parquet manifests (~7 MB) if missing")
    parser.add_argument("--revision", default="v1.0", help="HF dataset revision (default: v1.0)")
    args = parser.parse_args(argv)

    if not (args.data / "manifest" / "experiments.parquet").is_file():
        if args.download:
            from scripts.download_dataset import download_dataset

            download_dataset(args.data, subset="manifest", revision=args.revision)
        else:
            parser.error(
                f"{args.data / 'manifest' / 'experiments.parquet'} not found. "
                "Run `python scripts/download_dataset.py --out data/hf_dataset --subset manifest` or pass `--download`."
            )

    _style()
    runs = pd.read_parquet(args.data / "manifest" / "runs.parquet")
    exps = pd.read_parquet(args.data / "manifest" / "experiments.parquet")

    plot_depth_law(runs, exps, args.out)
    plot_reach_floors(runs, exps, args.out)
    plot_width_edge(runs, exps, args.out)
    print(f"Wrote fig_depth_law, fig_reach_floors, and fig_width_edge (PDF + PNG) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
