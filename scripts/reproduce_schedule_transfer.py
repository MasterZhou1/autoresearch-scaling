#!/usr/bin/env python3
"""Reproduce Appendix B.3 Table B3: retrospective held-out schedule transfer.

Freezes all six models (free-alpha W power law, locked alpha=1 W power law,
microscopic PPML mean-drift ODE, W exponential, W log-linear, and round-clock
power law) strictly on stopped VLIW Haiku 5.5 single sessions (`p1-vliw`,
n=16, W in [250k, 630k]), then evaluates out-of-sample RMSE and endpoint errors
on unseen schedules directly from the Hugging Face `v1.0` Parquet manifests.

Usage:
    python scripts/reproduce_schedule_transfer.py --data data/hf_dataset
    python scripts/reproduce_schedule_transfer.py --download
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def mean_curve_on_W(df: pd.DataFrame, W_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vals = []
    for _, g in df.groupby("run_uid"):
        w = np.concatenate([[0.0], g["cumW"].to_numpy(float)])
        b0 = float(g["start_score"].iloc[0])
        b = np.concatenate([[b0], g["best"].to_numpy(float)])
        idx = np.clip(np.searchsorted(w, W_grid, side="right") - 1, 0, len(b) - 1)
        row = b[idx].astype(float)
        row[W_grid > w[-1]] = np.nan
        vals.append(row)
    M = np.vstack(vals)
    ok = np.sum(~np.isnan(M), axis=0) >= max(3, int(0.75 * len(vals)))
    return W_grid[ok], np.nanmean(M[:, ok], axis=0), np.sum(~np.isnan(M[:, ok]), axis=0)


def mean_curve_on_R(df: pd.DataFrame, R_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = []
    for _, g in df.groupby("run_uid"):
        r = np.concatenate([[0.0], g["round"].to_numpy(float)])
        b0 = float(g["start_score"].iloc[0])
        b = np.concatenate([[b0], g["best"].to_numpy(float)])
        idx = np.clip(np.searchsorted(r, R_grid, side="right") - 1, 0, len(b) - 1)
        row = b[idx].astype(float)
        row[R_grid > r[-1]] = np.nan
        vals.append(row)
    M = np.vstack(vals)
    ok = np.sum(~np.isnan(M), axis=0) >= max(3, int(0.75 * len(vals)))
    return R_grid[ok], np.nanmean(M[:, ok], axis=0)


def fit_power(x: np.ndarray, y: np.ndarray, fixed_alpha: float | None = None) -> tuple[float, float, float, float]:
    def loss(p: list[float]) -> float:
        alpha = fixed_alpha if fixed_alpha is not None else p[0]
        if alpha <= 0.05 or alpha > 3.5:
            return 1e12
        X = np.column_stack([np.ones_like(x), (x / 1e5) ** (-alpha)])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        if b[0] < 700 or b[0] > y.min() or b[1] <= 0:
            return 1e12
        return float(np.mean((X @ b - y) ** 2))

    if fixed_alpha is not None:
        alpha = fixed_alpha
    else:
        grid = np.linspace(0.1, 3.0, 291)
        vals = [loss([float(a)]) for a in grid]
        alpha = float(grid[int(np.argmin(vals))])
        res = minimize(loss, [alpha], method="Nelder-Mead")
        if res.fun < min(vals):
            alpha = float(res.x[0])
    X = np.column_stack([np.ones_like(x), (x / 1e5) ** (-alpha)])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    rmse = float(np.sqrt(np.mean((X @ b - y) ** 2)))
    return float(b[0]), float(b[1]), float(alpha), rmse


def fit_exp(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    def loss(p: list[float]) -> float:
        tau = math.exp(p[0])
        X = np.column_stack([np.ones_like(x), np.exp(-x / tau)])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        if b[0] < 700 or b[1] <= 0:
            return 1e12
        return float(np.mean((X @ b - y) ** 2))

    best = None
    for t0 in [5e4, 1.5e5, 4e5, 1e6]:
        res = minimize(loss, [math.log(t0)], method="Nelder-Mead")
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    tau = math.exp(float(best.x[0]))
    X = np.column_stack([np.ones_like(x), np.exp(-x / tau)])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(b[0]), float(b[1]), float(tau), float(np.sqrt(np.mean((X @ b - y) ** 2)))


def fit_log(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    X = np.column_stack([np.ones_like(x), np.log(x / 1e5)])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(b[0]), float(b[1]), float(np.sqrt(np.mean((X @ b - y) ** 2)))


def fit_micro_drift(df_rows: pd.DataFrame) -> tuple[float, float, float]:
    bb = df_rows["best_before"].to_numpy(float)
    gen = df_rows["gen"].to_numpy(float) / 1e5
    gain = df_rows["gain"].to_numpy(float)
    best = None
    for Ls in np.linspace(950, 1080, 27):
        g = np.maximum(bb - Ls, 1.0)
        for q in np.linspace(1.2, 3.0, 37):
            gq = gen * (g ** q)
            nu = gain.sum() / max(gq.sum(), 1e-12)
            mu = np.maximum(nu * gq, 1e-12)
            nll = float(np.sum(mu - gain * np.log(mu)))
            if best is None or nll < best[0]:
                best = (nll, float(Ls), float(q), float(nu))
    assert best is not None
    _, Ls, q, _ = best

    def obj(p: list[float]) -> float:
        Ls_, q_ = p
        if Ls_ < 850 or Ls_ > bb.min() - 1.0 or q_ <= 1.05 or q_ > 3.5:
            return 1e18
        g = np.maximum(bb - Ls_, 1.0)
        gq = gen * (g ** q_)
        nu_ = gain.sum() / max(gq.sum(), 1e-12)
        mu = np.maximum(nu_ * gq, 1e-12)
        return float(np.sum(mu - gain * np.log(mu)))

    res = minimize(obj, [Ls, q], method="Nelder-Mead")
    Ls_f, q_f = float(res.x[0]), float(res.x[1])
    g = np.maximum(bb - Ls_f, 1.0)
    nu_f = float(gain.sum() / np.sum(gen * (g ** q_f)))
    return Ls_f, q_f, nu_f


def run_transfer(data_dir: Path) -> None:
    runs = pd.read_parquet(data_dir / "manifest" / "runs.parquet")
    exps = pd.read_parquet(data_dir / "manifest" / "experiments.parquet")
    runs = runs[runs["usable"] == True].copy()

    E = exps.merge(runs[["run_uid", "effort", "arm", "start_score"]], on="run_uid", how="inner")
    V = E[(E["task"] == "vliw") & (E["model"] == "claude-haiku-5-5")].sort_values(["run_uid", "round"]).copy()
    V["gen"] = V["generated_tokens"].fillna(0.0)
    V["cumW"] = V.groupby("run_uid")["gen"].cumsum()
    V["best"] = V["best_after"].astype(float)

    train_df = V[(V["stage"] == "p1-vliw") & (V["arm"] == "session")].copy()
    W_tr, y_tr, n_tr = mean_curve_on_W(train_df, np.geomspace(250_000, 630_000, 35))
    R_tr, yR_tr = mean_curve_on_R(train_df, np.arange(4, 121, dtype=float))

    tr_rows = train_df.copy()
    tr_rows["best_before"] = tr_rows.groupby("run_uid")["best"].shift(1).fillna(tr_rows["start_score"])
    tr_rows["gain"] = np.maximum(0.0, tr_rows["best_before"] - tr_rows["best"])
    tr_post = tr_rows[
        (tr_rows["gen"] > 0)
        & (tr_rows["best_before"] < 2500)
        & (tr_rows["cumW"] >= 250_000)
        & (tr_rows["cumW"] <= 630_000)
    ].copy()

    Ls_pw, c_pw, a_pw, tr_rmse_pw = fit_power(W_tr, y_tr)
    Ls_st, c_st, _, tr_rmse_st = fit_power(W_tr, y_tr, fixed_alpha=1.0)
    Ls_ex, c_ex, tau_ex, tr_rmse_ex = fit_exp(W_tr, y_tr)
    a_lg, b_lg, tr_rmse_lg = fit_log(W_tr, y_tr)
    Ls_rd, c_rd, a_rd, tr_rmse_rd = fit_power(R_tr * 1e5, yR_tr)
    Ls_dr, q_dr, nu_dr = fit_micro_drift(tr_post)

    W_ref = W_tr[0] / 1e5
    g_ref = y_tr[0] - Ls_dr
    a_dr = 1.0 / (q_dr - 1.0)

    print("=== Frozen Training Parameters (p1-vliw single sessions, n=16, W in [250k, 630k]) ===")
    print(f"  Power-law (W, free alpha)   : L*={Ls_pw:.1f}, c={c_pw:.1f}, alpha={a_pw:.2f} | train RMSE={tr_rmse_pw:.1f}")
    print(f"  Locked alpha=1 (W)          : L*={Ls_st:.1f}, c={c_st:.1f}, alpha=1.00 | train RMSE={tr_rmse_st:.1f}")
    print(f"  Micro-drift ODE (p1 rounds) : L*={Ls_dr:.1f}, q={q_dr:.2f} -> alpha={a_dr:.2f}, nu={nu_dr:.3e} (n_rounds={len(tr_post)})")
    print(f"  Exponential (W)             : L*={Ls_ex:.1f}, c={c_ex:.1f}, tau={tau_ex/1e3:.0f}k | train RMSE={tr_rmse_ex:.1f}")
    print(f"  Log-linear (W)              : a={a_lg:.1f}, b={b_lg:.1f} | train RMSE={tr_rmse_lg:.1f}")
    print(f"  Round-clock power law       : L*={Ls_rd:.1f}, c={c_rd:.1f}, alpha={a_rd:.2f} | train RMSE={tr_rmse_rd:.1f}\n")

    def pred_pw(W: np.ndarray) -> np.ndarray:
        return Ls_pw + c_pw * (W / 1e5) ** (-a_pw)

    def pred_st(W: np.ndarray) -> np.ndarray:
        return Ls_st + c_st * (W / 1e5) ** (-1.0)

    def pred_dr(W: np.ndarray) -> np.ndarray:
        dW = np.maximum(W / 1e5 - W_ref, 0.0)
        return Ls_dr + g_ref * (1.0 + (q_dr - 1.0) * nu_dr * (g_ref ** (q_dr - 1.0)) * dW) ** (-a_dr)

    def pred_ex(W: np.ndarray) -> np.ndarray:
        return Ls_ex + c_ex * np.exp(-W / tau_ex)

    def pred_lg(W: np.ndarray) -> np.ndarray:
        return a_lg + b_lg * np.log(W / 1e5)

    def pred_rd(R: np.ndarray) -> np.ndarray:
        return Ls_rd + c_rd * (R ** (-a_rd))

    test_cohorts = [
        ("Stall refresh (plateau-stock, 220 rds)", (V["stage"] == "plateau-stock") & (V["arm"] == "plateau_refresh")),
        ("Every-round refresh (stateless-stock)", (V["stage"] == "stateless-stock") & (V["arm"] == "refresh_every_1")),
        ("Effort high (effort-high-vliw, 60 rds)", (V["stage"] == "effort-high-vliw") & (V["arm"] == "session")),
        ("Held-out session (width-holdout, 30 rds)", (V["stage"] == "width-holdout-vliw") & (V["arm"] == "session")),
        ("Held-out session (depth-width, 30 rds)", (V["stage"] == "depth-width-vliw") & (V["arm"] == "session")),
        ("Held-out session (agents-sweep, 120 rds)", (V["stage"] == "agents-sweep-vliw") & (V["arm"] == "session")),
        ("Held-out session (verdict-audit, 60 rds)", (V["stage"] == "verdict-audit-vliw") & (V["arm"] == "verdict_audit_session")),
    ]

    print("=== Retrospective Held-Out Schedule Transfer (Table B3; RMSE in cycles, endpoint error in parens) ===")
    hdr = f"{'Unseen Schedule':42s} | {'n':>2s} | {'MaxW':>6s} | {'ObsEnd':>6s} | {'MicroODE':>12s} | {'Pow(W)':>12s} | {'a=1(W)':>12s} | {'Exp(W)':>12s} | {'Log(W)':>12s} | {'Pow(R)':>12s}"
    print(hdr)
    print("-" * len(hdr))
    for name, mask in test_cohorts:
        sub_df = V[mask]
        n_u = int(sub_df["run_uid"].nunique())
        maxW_all = float(sub_df.groupby("run_uid")["cumW"].max().quantile(0.25))
        Wt, yt, _ = mean_curve_on_W(sub_df, np.geomspace(250_000, maxW_all, 35))
        maxR_all = int(sub_df.groupby("run_uid")["round"].max().quantile(0.25))
        Rt, yRt = mean_curve_on_R(sub_df, np.arange(4, maxR_all + 1, dtype=float))

        def fmt(pred: np.ndarray, obs: np.ndarray) -> str:
            rmse = float(np.sqrt(np.mean((pred - obs) ** 2)))
            eerr = float(pred[-1] - obs[-1])
            return f"{rmse:5.1f}({eerr:+4.0f})"

        print(
            f"{name:42s} | {n_u:2d} | {Wt[-1]/1e3:5.0f}k | {yt[-1]:6.1f} | "
            f"{fmt(pred_dr(Wt), yt):>12s} | {fmt(pred_pw(Wt), yt):>12s} | {fmt(pred_st(Wt), yt):>12s} | "
            f"{fmt(pred_ex(Wt), yt):>12s} | {fmt(pred_lg(Wt), yt):>12s} | {fmt(pred_rd(Rt), yRt):>12s}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce Table B3 held-out schedule transfer from HF manifests.")
    parser.add_argument("--data", type=Path, default=Path("data/hf_dataset"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--revision", default="v1.0")
    args = parser.parse_args(argv)
    if not (args.data / "manifest" / "runs.parquet").is_file():
        if args.download:
            from scripts.download_dataset import download_dataset
            download_dataset(args.data, subset="manifest", revision=args.revision)
        else:
            parser.error(f"{args.data / 'manifest' / 'runs.parquet'} not found. Pass --download or run scripts/download_dataset.py.")
    run_transfer(args.data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
