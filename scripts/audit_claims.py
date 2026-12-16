#!/usr/bin/env python3
"""Audit headline corpus, Depth, Reach, Evaluator Noise, and Width claims from the HF release.

Computes exact run counts, paired win ratios, exact two-sided sign-flip p-values, and
paired bootstrap confidence intervals from `manifest/runs.parquet` and
`manifest/experiments.parquet` in `MasterZhou/autoresearch-scaling` (rev `v1.0`),
together with `data/telemetry_common100.csv` (the 100-log common-suite rescore of
`telemetry-width` `best_code.py` on seeds `900001-900100`).

Usage:
    python scripts/audit_claims.py --data data/hf_dataset
    python scripts/audit_claims.py --download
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
    fit_width_hard_edge,
    fit_width_log_linear,
    paired_branch_test,
)


def paired_bootstrap_ci(
    diffs: np.ndarray,
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Non-parametric paired percentile bootstrap confidence interval for mean(diffs)."""
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def _format_paired(label: str, treatment: list[float], control: list[float], *, lower_is_better: bool, unit: str) -> str:
    res = paired_branch_test(treatment, control, lower_is_better=lower_is_better)
    t = np.asarray(treatment, dtype=float)
    c = np.asarray(control, dtype=float)
    diffs = (c - t) if lower_is_better else (t - c)
    lo, hi = paired_bootstrap_ci(diffs)
    return (
        f"  {label:<44s}  {res.mean_gain:+8.1f} {unit:<6s}  "
        f"95% CI [{lo:+7.1f}, {hi:+7.1f}]  wins={res.wins:2d}/{res.n:<2d}  p={res.p_value:.2e}"
    )


def _extract_paired_by_suffix(
    df_treat: pd.DataFrame,
    df_ctrl: pd.DataFrame,
    *,
    treat_strip: str,
    ctrl_strip: str,
    score_col: str = "best_sealed_score",
) -> tuple[list[float], list[float]]:
    t_map = {
        str(r["run_id"]).replace(treat_strip, "", 1).rstrip("hp"): float(r[score_col])
        for _, r in df_treat.iterrows()
    }
    c_map = {
        str(r["run_id"]).replace(ctrl_strip, "", 1).rstrip("hp"): float(r[score_col])
        for _, r in df_ctrl.iterrows()
    }
    keys = sorted(set(t_map) & set(c_map))
    return [t_map[k] for k in keys], [c_map[k] for k in keys]


def run_audit(data_dir: Path) -> None:
    runs = pd.read_parquet(data_dir / "manifest" / "runs.parquet")
    exps = pd.read_parquet(data_dir / "manifest" / "experiments.parquet")

    print("=== 1. Corpus Census (MasterZhou/autoresearch-scaling) ===")
    total_runs = len(runs)
    usable_runs = int(runs["usable"].sum())
    core = runs[runs["task"] != "nanochat"]
    nano = runs[runs["task"] == "nanochat"]
    print(f"  Total runs:   {total_runs:,} ({usable_runs:,} active, {total_runs - usable_runs} archived void/probe)")
    print(f"  Core tasks:   {len(core):,} runs (vliw={(core['task']=='vliw').sum()}, ahc014={(core['task']=='ahc014').sum()}, telemetry={(core['task']=='telemetry').sum()})")
    print(f"  nanochat:     {len(nano):,} runs | Total experiments: {len(exps):,}")
    gen_b = runs["total_generated_tokens"].fillna(0).sum() / 1e9
    cache_b = runs["total_cached_read_tokens"].fillna(0).sum() / 1e9
    spend = runs["total_cost_usd"].fillna(0).sum()
    print(f"  Tokens/spend: {gen_b:.2f}B generated, {cache_b:.2f}B cached prompt reads, USD {spend:,.2f} list spend\n")

    print("=== 2. Reach: Session Floor (Paired Clean Refresh vs. Continuation / Compaction) ===")
    # VLIW r60 paired refresh (vliw-branch-322 vs p1-vliw r90)
    solo_vliw = exps[(exps["stage"] == "p1-vliw") & (exps["run_id"].isin(set(runs[(runs["stage"] == "p1-vliw") & (runs["mechanism"] == "independent")]["run_id"])))]
    br_vliw = runs[runs["stage"] == "vliw-branch-322"].sort_values("run_id")
    used: set[str] = set()
    v_ref, v_cont = [], []
    for _, br in br_vliw.iterrows():
        s0 = float(br["start_score"])
        cand = solo_vliw[(solo_vliw["round"] == 60) & (solo_vliw["best_after"] == s0) & (~solo_vliw["run_id"].isin(used))]
        if len(cand) > 0:
            rid = str(cand.iloc[0]["run_id"])
            used.add(rid)
            r90 = float(solo_vliw[(solo_vliw["run_id"] == rid) & (solo_vliw["round"] == 90)]["best_after"].iloc[0])
            v_ref.append(float(br["best_search_score"]))
            v_cont.append(r90)
    print(_format_paired("VLIW Haiku r60 clean refresh vs continue", v_ref, v_cont, lower_is_better=True, unit="cyc"))

    # AHC014 r60 paired refresh (ahc014-branch-322 ab-<k> vs p1-ahc014 ad-<k> at r90)
    solo_ahc = exps[exps["stage"] == "p1-ahc014"]
    br_ahc = runs[runs["stage"] == "ahc014-branch-322"].sort_values("run_id")
    a_ref, a_cont = [], []
    for _, br in br_ahc.iterrows():
        idx = str(br["run_id"]).split("-", 1)[1]
        parent_id = f"ad-{idx}"
        r90_rows = solo_ahc[(solo_ahc["run_id"] == parent_id) & (solo_ahc["round"] == 90)]
        if len(r90_rows) > 0:
            a_ref.append(float(br["best_search_score"]))
            a_cont.append(float(r90_rows["best_after"].iloc[0]))
    print(_format_paired("AHC014 Haiku r60 clean refresh vs continue", a_ref, a_cont, lower_is_better=False, unit="pts"))

    # Sonnet VLIW r60 paired refresh (sonnet-reset-vliw branch_session vs session)
    sr = runs[runs["stage"] == "sonnet-reset-vliw"]
    sr_br = sr[sr["arm"] == "branch_session"].sort_values("run_id")
    sr_se = sr[sr["arm"] == "session"].sort_values("run_id")
    if len(sr_br) == len(sr_se) == 16:
        print(
            _format_paired(
                "VLIW Sonnet r60 clean refresh vs continue",
                sr_br["best_search_score"].tolist(),
                sr_se["best_search_score"].tolist(),
                lower_is_better=True,
                unit="cyc",
            )
        )

    # Worn summary vs clean refresh (summary-branch vs matched vliw-branch-322 10-round gain)
    sb = runs[runs["stage"] == "summary-branch"].sort_values("run_id")
    sb_gain = (sb["start_score"] - sb["best_search_score"]).mean()
    print(f"  VLIW worn-summary seeding (n={len(sb)}):             mean 10-round gain = {sb_gain:+.1f} cyc (vs clean refresh ~+36 cyc)\n")

    print("=== 3. Reach: Idea Floor (Telemetry Stuck Codecs, 64-Log Run-Sealed Metric) ===")
    print("  (Note: paper Table 3 re-scores every best_code.py on the 100-log common suite seeds 900001-900100.)")
    th = runs[runs["stage"] == "telemetry-hint"]
    th_h, th_p = _extract_paired_by_suffix(
        th[th["run_id"].str.endswith("h")],
        th[th["run_id"].str.endswith("p")],
        treat_strip="ti-",
        ctrl_strip="ti-",
        score_col="best_sealed_score",
    )
    print(_format_paired("Telemetry r30 1-sentence hint vs placebo", th_h, th_p, lower_is_better=True, unit="B/log"))

    t240 = runs[runs["stage"] == "telemetry-told240"]
    t240_h, t240_p = _extract_paired_by_suffix(
        t240[t240["run_id"].str.endswith("h")],
        t240[t240["run_id"].str.endswith("p")],
        treat_strip="tt-",
        ctrl_strip="tt-",
        score_col="best_sealed_score",
    )
    print(_format_paired("Telemetry r240 1-sentence hint vs placebo", t240_h, t240_p, lower_is_better=True, unit="B/log"))

    trev = runs[runs["stage"] == "telemetry-review"]
    tr_haiku, tr_p1 = _extract_paired_by_suffix(
        trev[trev["run_id"].str.startswith("tr-")],
        th[th["run_id"].str.endswith("p")],
        treat_strip="tr-",
        ctrl_strip="ti-",
        score_col="best_sealed_score",
    )
    tr_opus, tr_p2 = _extract_paired_by_suffix(
        trev[trev["run_id"].str.startswith("to-")],
        th[th["run_id"].str.endswith("p")],
        treat_strip="to-",
        ctrl_strip="ti-",
        score_col="best_sealed_score",
    )
    print(_format_paired("Telemetry standalone Haiku review vs placebo", tr_haiku, tr_p1, lower_is_better=True, unit="B/log"))
    print(_format_paired("Telemetry standalone Opus review vs placebo", tr_opus, tr_p2, lower_is_better=True, unit="B/log"))
    print()

    print("=== 4. Reach: Execution Floor (8 Stalled VLIW Haiku Floor Commits, 1,014-1,045 cyc) ===")
    tok = runs[runs["stage"] == "told-opus-kernel"]
    kt = tok[tok["run_id"].str.startswith("kt-")]
    kq = tok[tok["run_id"].str.startswith("kq-")]
    t_told, t_plac = _extract_paired_by_suffix(kt, kq, treat_strip="kt-", ctrl_strip="kq-", score_col="best_search_score")
    print(_format_paired("Haiku told Opus changes vs placebo", t_told, t_plac, lower_is_better=True, unit="cyc"))

    cb = runs[runs["stage"] == "ceiling-branch"]
    cb_h = cb[cb["model"] == "claude-haiku-5-5"].sort_values("run_id")
    cb_o = cb[cb["model"] == "claude-opus-5-5"].sort_values("run_id")
    print(
        _format_paired(
            "Opus upgrade vs Haiku every-round refresh",
            cb_o["best_search_score"].tolist(),
            cb_h["best_search_score"].tolist(),
            lower_is_better=True,
            unit="cyc",
        )
    )

    sh = runs[runs["stage"] == "shell-ceiling-vliw"].sort_values("run_id")
    ks = runs[runs["stage"] == "told-shell-kernel"].sort_values("run_id")
    print(
        _format_paired(
            "Haiku shell + Opus hints vs Haiku shell only",
            ks["best_search_score"].tolist(),
            sh["best_search_score"].tolist(),
            lower_is_better=True,
            unit="cyc",
        )
    )
    print(
        f"  Mean gains from floor start (1,028.0 cyc):   "
        f"refresh={(cb_h['start_score'] - cb_h['best_search_score']).mean():+.1f}, "
        f"shell={(sh['start_score'] - sh['best_search_score']).mean():+.1f}, "
        f"shell+hints={(ks['start_score'] - ks['best_search_score']).mean():+.1f}, "
        f"Opus={(cb_o['start_score'] - cb_o['best_search_score']).mean():+.1f} cyc\n"
    )

    print("=== 5. Evaluator Noise Degradation (VLIW noise-floor-kernel, n=8/arm) ===")
    print("  (Manifest `best_search_score` = best true candidate generated; `best_sealed_score` = true score of final noisy incumbent.")
    print("   Full noisy perceived search curves for Fig. 8a live in each run's `rounds.jsonl`.)")
    nf = runs[runs["stage"] == "noise-floor-kernel"].copy()
    nf["sigma"] = nf["run_id"].str.extract(r"nf(\d+)-").astype(int)
    base_sealed = float(nf[nf["sigma"] == 0]["best_sealed_score"].mean())
    for sig, grp in nf.groupby("sigma"):
        best_true_gen = grp["best_search_score"].mean()
        final_sealed = grp["best_sealed_score"].mean()
        print(
            f"  sigma={sig:2d} cyc (n={len(grp)}): best_true_gen={best_true_gen:7.1f} cyc | "
            f"final_incumbent_true={final_sealed:7.1f} cyc ({final_sealed - base_sealed:+5.1f} vs s=0) | "
            f"missed_within_run={final_sealed - best_true_gen:+5.1f} cyc"
        )
    print()

    print("=== 6. Width: Hard-Edge 1/N Fits & Held-Out Verification ===")
    vliw_hold = runs[runs["stage"] == "width-holdout-vliw"]["best_search_score"].to_numpy(dtype=float)
    # Combined 32-session S=30 VLIW pool (Table E1: 16 p1-vliw at r30 + 16 width-holdout-vliw)
    p1_ids = set(runs[(runs["stage"] == "p1-vliw") & (runs["mechanism"] == "independent")]["run_id"])
    p1_r30 = (
        exps[(exps["stage"] == "p1-vliw") & (exps["run_id"].isin(p1_ids)) & (exps["round"] <= 30)]
        .sort_values("round")
        .groupby("run_id")["best_after"]
        .last()
        .to_numpy(dtype=float)
    )
    vliw_32 = np.concatenate([p1_r30, vliw_hold])
    tel_w = runs[runs["stage"] == "telemetry-width"]["best_sealed_score"].to_numpy(dtype=float)
    ns = np.array([1, 2, 4, 8, 16], dtype=int)

    ns_32, v32_bon = exact_best_of_n(vliw_32, np.arange(1, 33, dtype=int), lower_is_better=True)
    v32_rec = fit_width_hard_edge(ns_32, v32_bon, lower_is_better=True, fixed_reciprocal=True)
    v32_log = fit_width_log_linear(ns_32, v32_bon, lower_is_better=True)
    print(
        f"  VLIW held-out 16 sessions: min={vliw_hold.min():.0f} cyc (0/16 < 1,095) | "
        f"combined 32-session 1/N edge={v32_rec.edge:.1f} (Table E1: 1,099.4; RMSE {v32_rec.rmse:.2f} vs log-lin {v32_log.rmse:.2f})"
    )

    ns_f, t_bon = exact_best_of_n(tel_w, ns, lower_is_better=True)
    t_rec = fit_width_hard_edge(ns_f, t_bon, lower_is_better=True, fixed_reciprocal=True)
    t_free = fit_width_hard_edge(ns_f, t_bon, lower_is_better=True, fixed_reciprocal=False)
    t_log = fit_width_log_linear(ns_f, t_bon, lower_is_better=True)
    print(
        f"  Telemetry 16 sessions (HF 64-log per-run sealed, 5 N pts): min={tel_w.min():.1f} B | "
        f"free edge={t_free.edge:.1f} B (alpha={t_free.alpha:.2f}, RMSE {t_free.rmse:.2f}) | "
        f"1/N edge={t_rec.edge:.1f} B (RMSE {t_rec.rmse:.2f} vs log-lin {t_log.rmse:.2f})"
    )
    tel_c100_path = REPO / "data" / "telemetry_common100.csv"
    tel_common_100 = pd.read_csv(tel_c100_path)["common100_sealed_bytes"].to_numpy(dtype=float)
    ns_all = np.arange(1, len(tel_common_100) + 1, dtype=int)
    ns_all_f, tc_bon = exact_best_of_n(tel_common_100, ns_all, lower_is_better=True)
    tc_free = fit_width_hard_edge(ns_all_f, tc_bon, lower_is_better=True, fixed_reciprocal=False)
    tc_log = fit_width_log_linear(ns_all_f, tc_bon, lower_is_better=True)
    print(
        f"  Telemetry 16 sessions (100-log common suite from data/telemetry_common100.csv, Table E1): min={tel_common_100.min():.1f} B | "
        f"free edge={tc_free.edge:.1f} B (alpha={tc_free.alpha:.2f}, RMSE {tc_free.rmse:.2f} vs log-lin {tc_log.rmse:.2f})"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit paper claims from MasterZhou/autoresearch-scaling.")
    parser.add_argument("--data", type=Path, default=Path("data/hf_dataset"), help="Downloaded HF dataset directory")
    parser.add_argument("--download", action="store_true", help="Download Parquet manifests (~7 MB) if missing")
    parser.add_argument("--revision", default="v1.0", help="HF dataset revision (default: v1.0)")
    args = parser.parse_args(argv)

    if not (args.data / "manifest" / "runs.parquet").is_file():
        if args.download:
            from scripts.download_dataset import download_dataset

            download_dataset(args.data, subset="manifest", revision=args.revision)
        else:
            parser.error(
                f"{args.data / 'manifest' / 'runs.parquet'} not found. "
                "Run `python scripts/download_dataset.py --out data/hf_dataset --subset manifest` or pass `--download`."
            )

    run_audit(args.data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
