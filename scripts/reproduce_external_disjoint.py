#!/usr/bin/env python3
"""Reproduce Section 7.2 / Appendix G.2 external disjoint 18-cell width holdouts.

Evaluates 16-pilot bounded hard-edge, Gaussian, log-linear, and pilot-best
carry-forward forecasts against disjoint pools of 80-90 unseen solo agents across
the 18 12-hour public benchmark cells of Wang et al. (2026) (`1,803` agents,
CC BY 4.0, pinned in `data/wang_solo_scores.csv`), plus the within-batch
parallel-gain check (`36d/49`, Table G5).

Usage:
    python scripts/reproduce_external_disjoint.py
    python scripts/reproduce_external_disjoint.py --splits 2000
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis.fit_laws import exact_best_of_n

_GAUSS_CACHE: dict[int, float] = {}


def gaussian_expected_max(n: int) -> float:
    """Exact E[max_{1..n} Z_i] for standard normal Z_i via Gauss-Legendre quadrature."""
    if n <= 1:
        return 0.0
    if n not in _GAUSS_CACHE:
        z = np.linspace(-6.0, 8.0, 4001)
        pdf = norm.pdf(z)
        cdf = norm.cdf(z)
        integrand = n * z * pdf * (cdf ** (n - 1))
        _GAUSS_CACHE[n] = float(np.trapezoid(integrand, z) if hasattr(np, "trapezoid") else np.trapz(integrand, z))
    return _GAUSS_CACHE[n]


def load_pools(csv_path: Path) -> dict[tuple[str, str], np.ndarray]:
    pools: dict[tuple[str, str], list[float]] = defaultdict(list)
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pools[(row["model"], row["task"])].append(float(row["score"]))
    out = {k: np.asarray(v, dtype=float) for k, v in sorted(pools.items())}
    total = sum(len(v) for v in out.values())
    if len(out) != 18 or total != 1803:
        raise ValueError(f"Expected 18 cells / 1,803 scores; found {len(out)} / {total}.")
    return out


def fit_bounded_max(ns: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    """Fit E[max_N] = L_edge - c * N^(-alpha) for higher-is-better scores."""
    ymax = float(np.max(ys))
    span = max(ymax - float(np.min(ys)), 1e-6)

    def obj(p: list[float]) -> float:
        alpha = float(p[0])
        if alpha < 0.01 or alpha > 3.0:
            return 1e18
        X = np.column_stack([np.ones_like(ns), -(ns ** (-alpha))])
        b, *_ = np.linalg.lstsq(X, ys, rcond=None)
        if b[1] <= 0 or b[0] < ymax - 1e-9 or b[0] > ymax + 20.0 * span:
            return 1e18
        return float(np.mean((X @ b - ys) ** 2))

    grid = np.concatenate([np.linspace(0.01, 0.25, 25), np.linspace(0.3, 2.5, 45)])
    vals = [obj([float(a)]) for a in grid]
    best_a = float(grid[int(np.argmin(vals))])
    res = minimize(obj, [best_a], method="Nelder-Mead")
    alpha = float(res.x[0]) if res.fun < min(vals) else best_a
    X = np.column_stack([np.ones_like(ns), -(ns ** (-alpha))])
    b, *_ = np.linalg.lstsq(X, ys, rcond=None)
    if b[1] <= 0 or b[0] < ymax:
        return ymax, 0.0, 1.0
    return float(b[0]), float(b[1]), float(alpha)


def run_disjoint_audit(csv_path: Path, n_splits: int = 400, seed: int = 20261209) -> None:
    pools = load_pools(csv_path)
    rng = np.random.default_rng(seed)
    pilot_ns = np.arange(1, 17, dtype=int)

    cell_meds: dict[str, list[float]] = defaultdict(list)
    cell_alpha: dict[tuple[str, str], float] = {}
    gain_errs_rec: list[float] = []
    gain_errs_cf: list[float] = []

    print(f"Loaded {len(pools)} cells, {sum(len(v) for v in pools.values()):,} solo scores from {csv_path.name}")
    print(f"Running {n_splits} disjoint 16-pilot -> remaining-pool splits per cell...\n")
    print(f"{'Model / Task':32s} | {'M':>3s} | {'a_N':>4s} | {'Bounded':>8s} | {'Gauss':>8s} | {'LogLin':>8s} | {'PilotMax':>8s}")
    print("-" * 86)

    for (model, task), scores in pools.items():
        M = len(scores)
        full_ns = np.arange(1, M + 1, dtype=int)
        _, full_bon = exact_best_of_n(scores, full_ns, lower_is_better=False)
        _, _, a_full = fit_bounded_max(full_ns.astype(float), full_bon)
        cell_alpha[(model, task)] = a_full

        # Within-batch parallel gain check: N=8->16 pilot gain d predicts N=16->48 gain 36d/49
        _, bon_8_16_48 = exact_best_of_n(scores, [8, 16, 48], lower_is_better=False)
        d_8_16 = bon_8_16_48[1] - bon_8_16_48[0]
        true_16_48 = bon_8_16_48[2] - bon_8_16_48[1]
        pred_16_48 = (36.0 / 49.0) * d_8_16
        gain_errs_rec.append(abs(pred_16_48 - true_16_48))
        gain_errs_cf.append(abs(0.0 - true_16_48))

        errs: dict[str, list[float]] = defaultdict(list)
        for _ in range(n_splits):
            perm = rng.permutation(M)
            pilot = scores[perm[:16]]
            hold = scores[perm[16:]]
            K = len(hold)
            target = float(np.max(hold))
            denom = max(float(np.max(scores)) - float(np.mean(scores)), 1e-6)

            ns_f, p_bon = exact_best_of_n(pilot, pilot_ns, lower_is_better=False)
            # 1. Bounded hard-edge
            L_edge, c_n, a_n = fit_bounded_max(ns_f, p_bon)
            pred_b = L_edge - c_n * (K ** (-a_n))
            # 2. Gaussian moment extrapolation
            mu_p = float(np.mean(pilot))
            sd_p = float(np.std(pilot, ddof=1))
            pred_g = mu_p + sd_p * gaussian_expected_max(K)
            # 3. Log-linear in ln(N)
            X_ll = np.column_stack([np.ones_like(ns_f), np.log(ns_f)])
            b_ll, *_ = np.linalg.lstsq(X_ll, p_bon, rcond=None)
            pred_l = float(b_ll[0] + b_ll[1] * math.log(K))
            # 4. Pilot-best carry-forward
            pred_cf = float(np.max(pilot))

            errs["bounded"].append(abs(pred_b - target) / denom * 100.0)
            errs["gaussian"].append(abs(pred_g - target) / denom * 100.0)
            errs["log_linear"].append(abs(pred_l - target) / denom * 100.0)
            errs["pilot_best"].append(abs(pred_cf - target) / denom * 100.0)

        m_b = float(np.median(errs["bounded"]))
        m_g = float(np.median(errs["gaussian"]))
        m_l = float(np.median(errs["log_linear"]))
        m_c = float(np.median(errs["pilot_best"]))
        cell_meds["bounded"].append(m_b)
        cell_meds["gaussian"].append(m_g)
        cell_meds["log_linear"].append(m_l)
        cell_meds["pilot_best"].append(m_c)
        short = f"{model.split('-')[0]}/{task}"
        print(f"{short:32s} | {M:3d} | {a_full:4.2f} | {m_b:7.1f}% | {m_g:7.1f}% | {m_l:7.1f}% | {m_c:7.1f}%")

    print("-" * 86)
    print(
        f"{'18-cell median normalized error':32s} |     |      | "
        f"{np.median(cell_meds['bounded']):7.1f}% | {np.median(cell_meds['gaussian']):7.1f}% | "
        f"{np.median(cell_meds['log_linear']):7.1f}% | {np.median(cell_meds['pilot_best']):7.1f}%"
    )
    wins_gain = sum(r < c for r, c in zip(gain_errs_rec, gain_errs_cf))
    print(f"\nWithin-batch parallel gain N=16->48 (fixed 1/N formula 36d/49 vs zero-gain carry-forward): {wins_gain}/18 cells won")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce 18-cell Wang et al. disjoint width holdouts (Appendix G.2).")
    parser.add_argument("--csv", type=Path, default=REPO / "data" / "wang_solo_scores.csv")
    parser.add_argument("--splits", type=int, default=400, help="Disjoint splits per cell (paper uses 2000)")
    args = parser.parse_args(argv)
    run_disjoint_audit(args.csv, n_splits=args.splits)
    return 0


if __name__ == "__main__":
    sys.exit(main())
