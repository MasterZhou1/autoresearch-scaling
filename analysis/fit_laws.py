"""Standalone scaling-law fitting routines for Depth, Reach, and Width.

Implements the three scaling equations from *Scaling Laws for Autoresearch Agents*:

1. Depth (effective-work power law):
       L(W) = L_star + c_W * W^(-alpha_W)
   alongside log-linear (a - b * ln W) and saturating exponential (L_star + c * exp(-lam * W))
   baselines, plus single-experiment slowdown exponents (beta, gamma) -> alpha_W = 1 / (beta + gamma - 1).

2. Reach (limiting floors via paired branches from identical stalled commits):
   exact two-sided sign-flip permutation tests over paired treatment-minus-control gains,
   and the session-stop classifier (unchanged submissions in >= 3 of 5 consecutive rounds).

3. Width (hard-edge scaling in parallel agents):
   exact order-statistic best-of-N curves over all C(M, N) subsets in O(M log M),
   and hard-edge fits L(N) = L_edge + c_N * N^(-alpha_N) (both reciprocal 1/N and free alpha_N),
   contrasted with log-linear (a - b * ln N) and Gaussian baselines.

All equations are written in lower-is-better orientation; pass `lower_is_better=False` for
higher-is-better benchmarks to negate internally and return parameters on the native metric scale.
"""
from __future__ import annotations

import collections
import functools
import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import least_squares


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DepthFit:
    """Fitted depth scaling curve on the native metric scale."""

    model: str                # 'power_law', 'exponential', or 'log_linear'
    floor: float | None       # L*_pi for power_law/exponential; None for log_linear
    coeff: float              # c_W (power/exp) or slope b (log_linear)
    exponent: float           # alpha_W (power), rate lambda (exp), or intercept a (log_linear)
    rmse: float
    r2: float
    lower_is_better: bool = True


@dataclass(frozen=True)
class SingleExperimentExponents:
    """Single-experiment slowdown exponents linking micro dynamics to depth slope alpha_W."""

    beta: float               # win-rate exponent: P(win) ~ g^beta
    gamma: float              # conditional-gain exponent: E[delta | win] ~ g^gamma
    kappa: float              # double-slowdown parameter: kappa = beta + gamma - 1
    alpha_w: float            # predicted depth exponent: alpha_W = 1 / kappa


@dataclass(frozen=True)
class PairedBranchResult:
    """Summary of paired causal branches from identical stalled commits."""

    n: int
    wins: int
    ties: int
    losses: int
    mean_gain: float
    se_gain: float
    median_gain: float
    p_value: float            # exact two-sided sign-flip p-value (Monte Carlo if n > 20)


@dataclass(frozen=True)
class WidthFit:
    """Fitted parallel best-of-N scaling curve on the native metric scale."""

    model: str                # 'hard_edge_1_over_n', 'hard_edge_free', or 'log_linear'
    edge: float | None        # L_edge for bounded fits; None for log_linear
    coeff: float              # c_N (bounded) or slope b (log_linear)
    alpha: float              # alpha_N (bounded) or intercept a (log_linear)
    rmse: float
    lower_is_better: bool = True


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _orient(values: np.ndarray, lower_is_better: bool) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr if lower_is_better else -arr


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0


@functools.lru_cache(maxsize=64)
def expected_max_standard_normal(n: int) -> float:
    """Compute E[max(Z_1, ..., Z_n)] for i.i.d. N(0, 1) via fine quadrature."""
    if n <= 1:
        return 0.0
    xs = np.linspace(-10.0, 10.0, 20001)
    dx = xs[1] - xs[0]
    phi = np.exp(-0.5 * xs * xs) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + np.vectorize(math.erf)(xs / math.sqrt(2.0)))
    return float(np.sum(xs * n * phi * np.power(cdf, n - 1)) * dx)


# ---------------------------------------------------------------------------
# 1. Depth: effective-work power law
# ---------------------------------------------------------------------------

def fit_depth_power_law(
    work: Sequence[float],
    metric: Sequence[float],
    *,
    lower_is_better: bool = True,
    floor_bounds: tuple[float, float] | None = None,
    alpha_bounds: tuple[float, float] = (0.05, 5.0),
) -> DepthFit:
    """Fit L(W) = L*_pi + c_W * W^(-alpha_W) by multi-start bounded nonlinear least squares.

    For each candidate exponent alpha_W and floor L*_pi, c_W is positive; work values are
    internally normalized by their geometric mean for numerical conditioning and rescaled back
    so `predict_depth` evaluates directly on raw `W`.
    """
    w = np.asarray(work, dtype=float)
    y = _orient(metric, lower_is_better)
    mask = np.isfinite(w) & np.isfinite(y) & (w > 0)
    w, y = w[mask], y[mask]
    if len(w) < 3:
        raise ValueError("fit_depth_power_law requires at least 3 positive finite points")

    w_scale = float(np.exp(np.mean(np.log(w))))
    w_norm = w / w_scale
    y_min, y_max = float(np.min(y)), float(np.max(y))
    span = max(y_max - y_min, 1e-6)

    if floor_bounds is not None:
        lo_in, hi_in = floor_bounds
        f_lo, f_hi = (lo_in, hi_in) if lower_is_better else (-hi_in, -lo_in)
    else:
        f_lo = y_min - 5.0 * span
        f_hi = y_min - 1e-6 * span
    if f_lo >= f_hi:
        f_lo = f_hi - max(abs(f_hi) * 0.5, 1.0)

    a_lo, a_hi = alpha_bounds
    best_res = None
    for alpha_init in (0.3, 0.7, 1.0, 1.5, 2.5):
        alpha0 = float(np.clip(alpha_init, a_lo + 1e-3, a_hi - 1e-3))
        for frac in (0.05, 0.2, 0.5):
            floor0 = float(np.clip(y_min - frac * span, f_lo + 1e-9, f_hi - 1e-9))
            basis = np.power(w_norm, -alpha0)
            c0 = max(float(np.dot(y - floor0, basis) / max(np.dot(basis, basis), 1e-12)), 1e-6)

            def residuals(params: np.ndarray) -> np.ndarray:
                fl, coeff_n, alp = params
                return (fl + coeff_n * np.power(w_norm, -alp)) - y

            res = least_squares(
                residuals,
                x0=np.array([floor0, c0, alpha0], dtype=float),
                bounds=([f_lo, 0.0, a_lo], [f_hi, np.inf, a_hi]),
                max_nfev=4000,
            )
            if best_res is None or res.cost < best_res.cost:
                best_res = res

    fl_opt, c_norm, alpha_opt = best_res.x
    coeff_raw = float(c_norm * (w_scale ** alpha_opt))
    pred = fl_opt + coeff_raw * np.power(w, -alpha_opt)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    r2 = _r2(y, pred)

    sign = 1.0 if lower_is_better else -1.0
    return DepthFit(
        model="power_law",
        floor=float(sign * fl_opt),
        coeff=coeff_raw,
        exponent=float(alpha_opt),
        rmse=rmse,
        r2=r2,
        lower_is_better=lower_is_better,
    )


def fit_depth_log_linear(
    work: Sequence[float],
    metric: Sequence[float],
    *,
    lower_is_better: bool = True,
) -> DepthFit:
    """Fit unbounded log-linear baseline L(W) = a - b * ln(W) (or a + b * ln(W) if higher is better)."""
    w = np.asarray(work, dtype=float)
    y = _orient(metric, lower_is_better)
    mask = np.isfinite(w) & np.isfinite(y) & (w > 0)
    w, y = w[mask], y[mask]
    if len(w) < 2:
        raise ValueError("fit_depth_log_linear requires at least 2 positive finite points")

    lx = np.log(w)
    design = np.column_stack([np.ones_like(lx), -lx])
    params, *_ = np.linalg.lstsq(design, y, rcond=None)
    intercept, slope = float(params[0]), float(params[1])
    pred = intercept - slope * lx
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    r2 = _r2(y, pred)
    sign = 1.0 if lower_is_better else -1.0
    return DepthFit(
        model="log_linear",
        floor=None,
        coeff=slope,
        exponent=float(sign * intercept),
        rmse=rmse,
        r2=r2,
        lower_is_better=lower_is_better,
    )


def fit_depth_exponential(
    work: Sequence[float],
    metric: Sequence[float],
    *,
    lower_is_better: bool = True,
) -> DepthFit:
    """Fit saturating exponential baseline L(W) = L* + c * exp(-lambda * W) (kappa = 0 limit)."""
    w = np.asarray(work, dtype=float)
    y = _orient(metric, lower_is_better)
    mask = np.isfinite(w) & np.isfinite(y) & (w > 0)
    w, y = w[mask], y[mask]
    if len(w) < 3:
        raise ValueError("fit_depth_exponential requires at least 3 positive finite points")

    w_scale = float(np.mean(w))
    w_norm = w / w_scale
    y_min, y_max = float(np.min(y)), float(np.max(y))
    span = max(y_max - y_min, 1e-6)
    f_lo, f_hi = y_min - 5.0 * span, y_min - 1e-6 * span

    best_res = None
    for lam0 in (0.2, 1.0, 3.0):
        floor0 = y_min - 0.1 * span
        c0 = max(y_max - floor0, 1e-6)

        def residuals(params: np.ndarray) -> np.ndarray:
            fl, coeff, lam = params
            return (fl + coeff * np.exp(-lam * w_norm)) - y

        res = least_squares(
            residuals,
            x0=np.array([floor0, c0, lam0], dtype=float),
            bounds=([f_lo, 0.0, 1e-6], [f_hi, np.inf, 100.0]),
            max_nfev=4000,
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    fl_opt, coeff_opt, lam_norm = best_res.x
    lam_raw = float(lam_norm / w_scale)
    pred = fl_opt + coeff_opt * np.exp(-lam_raw * w)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    r2 = _r2(y, pred)
    sign = 1.0 if lower_is_better else -1.0
    return DepthFit(
        model="exponential",
        floor=float(sign * fl_opt),
        coeff=float(coeff_opt),
        exponent=lam_raw,
        rmse=rmse,
        r2=r2,
        lower_is_better=lower_is_better,
    )


def predict_depth(fit: DepthFit, work: Sequence[float] | np.ndarray) -> np.ndarray:
    """Evaluate a fitted depth curve at work values `work` on the native metric scale."""
    w = np.asarray(work, dtype=float)
    sign = 1.0 if fit.lower_is_better else -1.0
    if fit.model == "power_law":
        assert fit.floor is not None
        return fit.floor + sign * fit.coeff * np.power(w, -fit.exponent)
    if fit.model == "exponential":
        assert fit.floor is not None
        return fit.floor + sign * fit.coeff * np.exp(-fit.exponent * w)
    if fit.model == "log_linear":
        return fit.exponent - sign * fit.coeff * np.log(w)
    raise ValueError(f"Unknown depth model: {fit.model!r}")


def align_work_curves(
    trajectories: Sequence[tuple[Sequence[float], Sequence[float]]],
    grid: Sequence[float],
    *,
    lower_is_better: bool = True,
) -> dict[str, np.ndarray]:
    """Align best-so-far curves onto a shared cumulative effective-work grid `W`.

    Each trajectory is `(cumulative_work, best_so_far_metric)`. At each grid point `w`,
    every run with `min(W) <= w <= max(W)` contributes its latest achieved best at or
    before `w` (right-continuous step interpolation with no look-ahead).
    """
    g = np.asarray(grid, dtype=float)
    means = np.full(len(g), np.nan)
    ses = np.full(len(g), np.nan)
    counts = np.zeros(len(g), dtype=int)

    cleaned = []
    for ws, ms in trajectories:
        w = np.asarray(ws, dtype=float)
        m = np.asarray(ms, dtype=float)
        ok = np.isfinite(w) & np.isfinite(m) & (w > 0)
        w, m = w[ok], m[ok]
        if len(w) == 0:
            continue
        order = np.argsort(w, kind="mergesort")
        w, m = w[order], m[order]
        best = np.minimum.accumulate(m) if lower_is_better else np.maximum.accumulate(m)
        cleaned.append((w, best))

    for i, w_target in enumerate(g):
        vals = []
        for w, best in cleaned:
            if w_target < w[0] or w_target > w[-1]:
                continue
            idx = int(np.searchsorted(w, w_target, side="right")) - 1
            vals.append(float(best[max(idx, 0)]))
        counts[i] = len(vals)
        if vals:
            means[i] = float(np.mean(vals))
            if len(vals) >= 2:
                ses[i] = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))

    return {"grid": g, "mean": means, "se": ses, "count": counts}


def round_mean_work_curve(
    runs: dict[str, list[dict]],
    *,
    min_round: int = 2,
    n_log_points: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute survivorship-free round-by-round mean `(W(r), L(r))` and log-W resampled curve.

    Using only rounds present in every run in `runs` prevents early survivorship bias, while
    resampling onto a geometric grid in `W` avoids over-weighting stalled late rounds that
    cluster at a single stop token count.
    """
    n_runs = len(runs)
    if n_runs == 0:
        raise ValueError("runs must be non-empty")
    max_common = min(max(r["round"] for r in rows) for rows in runs.values())
    w_by_r, l_by_r = [], []
    for rnd in range(min_round, max_common + 1):
        ws, ls = [], []
        for rows in runs.values():
            rec = next((x for x in rows if x["round"] == rnd), None)
            if rec is not None and rec.get("best_after") is not None and rec.get("cum_generated_tokens", 0) > 0:
                ws.append(float(rec["cum_generated_tokens"]))
                ls.append(float(rec["best_after"]))
        if len(ws) == n_runs:
            w_by_r.append(float(np.mean(ws)))
            l_by_r.append(float(np.mean(ls)))
    if len(w_by_r) < 3:
        raise ValueError("Need at least 3 common rounds with positive generated tokens")
    w_raw = np.asarray(w_by_r, dtype=float)
    l_raw = np.asarray(l_by_r, dtype=float)
    w_grid = np.geomspace(w_raw[0], w_raw[-1], n_log_points)
    l_grid = np.interp(w_grid, w_raw, l_raw)
    return w_raw, l_raw, w_grid, l_grid


def fit_single_experiment_exponents(
    gap: Sequence[float],
    won: Sequence[bool | int],
    step_gain: Sequence[float],
    *,
    n_bins: int = 8,
) -> SingleExperimentExponents:
    """Estimate single-experiment exponents beta and gamma from per-round records.

    Fits log(win_rate) ~ beta * log(gap) across quantile bins of positive `gap`, and
    log(step_gain) ~ gamma * log(gap) across winning rounds (`won` and `step_gain > 0`).
    Returns kappa = beta + gamma - 1 and predicted depth exponent alpha_W = 1 / kappa.
    """
    g = np.asarray(gap, dtype=float)
    w = np.asarray(won, dtype=float)
    dg = np.asarray(step_gain, dtype=float)
    valid = np.isfinite(g) & (g > 0) & np.isfinite(w)
    g, w, dg = g[valid], w[valid], dg[valid]
    if len(g) < max(n_bins * 2, 10):
        raise ValueError("Not enough positive-gap rounds to estimate beta and gamma")

    # Bin by log(gap) quantiles to estimate win-rate slope beta
    edges = np.quantile(g, np.linspace(0.0, 1.0, n_bins + 1))
    bin_x, bin_y = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (g >= lo) & (g <= hi if hi == edges[-1] else g < hi)
        if not np.any(sel):
            continue
        p_win = float(np.mean(w[sel]))
        if p_win > 0:
            bin_x.append(float(np.mean(np.log(g[sel]))))
            bin_y.append(math.log(p_win))
    if len(bin_x) < 2:
        raise ValueError("Need at least two bins with positive win rate to estimate beta")
    beta = float(np.polyfit(bin_x, bin_y, 1)[0])

    # Conditional winning step size slope gamma
    win_mask = (w > 0.5) & np.isfinite(dg) & (dg > 0)
    if int(np.sum(win_mask)) < 3:
        raise ValueError("Need at least 3 positive winning steps to estimate gamma")
    gamma = float(np.polyfit(np.log(g[win_mask]), np.log(dg[win_mask]), 1)[0])

    kappa = beta + gamma - 1.0
    alpha_w = (1.0 / kappa) if kappa > 0 else float("inf")
    return SingleExperimentExponents(beta=beta, gamma=gamma, kappa=kappa, alpha_w=alpha_w)


# ---------------------------------------------------------------------------
# 2. Reach: session-stop detection and paired causal branch test
# ---------------------------------------------------------------------------

def session_stopped_round(changed_flags: Sequence[bool], *, window: int = 5, threshold: int = 3) -> int | None:
    """Return the 1-based round when a session first submits unchanged code in >= `threshold` of `window` rounds."""
    unchanged = [0 if flag else 1 for flag in changed_flags]
    if len(unchanged) < window:
        return None
    running = sum(unchanged[:window])
    if running >= threshold:
        return window
    for idx in range(window, len(unchanged)):
        running += unchanged[idx] - unchanged[idx - window]
        if running >= threshold:
            return idx + 1
    return None


def paired_branch_test(
    treatment: Sequence[float],
    control: Sequence[float],
    *,
    lower_is_better: bool = True,
    mc_draws: int = 100_000,
    seed: int = 0,
) -> PairedBranchResult:
    """Paired causal branch comparison from identical stalled commits with exact sign-flip p-value.

    A positive gain means `treatment` beat `control` (lower score when `lower_is_better=True`,
    higher score when `lower_is_better=False`).
    """
    t = np.asarray(treatment, dtype=float)
    c = np.asarray(control, dtype=float)
    if t.shape != c.shape or t.ndim != 1 or len(t) == 0:
        raise ValueError("treatment and control must be 1D arrays of the same non-zero length")

    gains = (c - t) if lower_is_better else (t - c)
    n = len(gains)
    wins = int(np.sum(gains > 0))
    ties = int(np.sum(gains == 0))
    losses = int(np.sum(gains < 0))
    mean_gain = float(np.mean(gains))
    se_gain = float(np.std(gains, ddof=1) / math.sqrt(n)) if n >= 2 else 0.0
    median_gain = float(np.median(gains))

    obs = abs(float(np.sum(gains)))
    if n <= 20:
        # Exact enumeration over all 2^n sign flips
        signs = ((np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1) * 2.0 - 1.0
        totals = np.abs(signs @ gains)
        p_val = float(np.mean(totals >= obs - 1e-12))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice((-1.0, 1.0), size=(mc_draws, n))
        totals = np.abs(signs @ gains)
        p_val = float((np.sum(totals >= obs - 1e-12) + 1) / (mc_draws + 1))

    return PairedBranchResult(
        n=n,
        wins=wins,
        ties=ties,
        losses=losses,
        mean_gain=mean_gain,
        se_gain=se_gain,
        median_gain=median_gain,
        p_value=p_val,
    )


# ---------------------------------------------------------------------------
# 3. Width: exact best-of-N and 1/N hard-edge scaling
# ---------------------------------------------------------------------------

def exact_best_of_n(
    scores: Sequence[float],
    n_values: Sequence[int] | None = None,
    *,
    lower_is_better: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact expected best-of-N across all C(M, N) subsets of M independent runs in O(M log M).

    Sorting runs best-to-worst as x_(0), ..., x_(M-1), the exact probability that x_(r) is the
    best element in a uniformly drawn N-subset is C(M - 1 - r, N - 1) / C(M, N).
    """
    arr = np.asarray(scores, dtype=float)
    arr = arr[np.isfinite(arr)]
    m = len(arr)
    if m == 0:
        raise ValueError("exact_best_of_n requires at least one finite score")
    ordered = np.sort(arr) if lower_is_better else np.sort(arr)[::-1]
    ns = np.arange(1, m + 1, dtype=int) if n_values is None else np.asarray(n_values, dtype=int)
    if np.any(ns < 1) or np.any(ns > m):
        raise ValueError(f"All N values must satisfy 1 <= N <= {m}")

    out = np.empty(len(ns), dtype=float)
    for idx, n in enumerate(ns):
        n_int = int(n)
        denom = math.comb(m, n_int)
        weights = np.array(
            [math.comb(m - 1 - r, n_int - 1) / denom if m - 1 - r >= n_int - 1 else 0.0 for r in range(m)],
            dtype=float,
        )
        out[idx] = float(np.dot(weights, ordered))
    return ns.astype(float), out


def gaussian_best_of_n(
    scores: Sequence[float],
    n_values: Sequence[int],
    *,
    lower_is_better: bool = True,
) -> np.ndarray:
    """Naive unbounded Gaussian best-of-N baseline: mu - sigma * E[max_{1..N} Z_i]."""
    arr = np.asarray(scores, dtype=float)
    arr = arr[np.isfinite(arr)]
    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    sign = -1.0 if lower_is_better else 1.0
    return np.array([mu + sign * sigma * expected_max_standard_normal(int(n)) for n in n_values], dtype=float)


def fit_width_hard_edge(
    n_values: Sequence[float],
    best_scores: Sequence[float],
    *,
    lower_is_better: bool = True,
    fixed_reciprocal: bool = True,
    alpha_bounds: tuple[float, float] = (0.1, 4.0),
) -> WidthFit:
    """Fit L(N) = L_edge + c_N * N^(-alpha_N) to parallel best-of-N means.

    With `fixed_reciprocal=True` (default), fixes alpha_N = 1 (the canonical 1/N hard-edge
    law for bounded single-run distributions with positive density at the edge).
    """
    ns = np.asarray(n_values, dtype=float)
    y = _orient(best_scores, lower_is_better)
    if len(ns) < 3:
        raise ValueError("fit_width_hard_edge requires at least 3 N values")

    sign = 1.0 if lower_is_better else -1.0
    if fixed_reciprocal:
        inv_n = 1.0 / ns
        design = np.column_stack([np.ones_like(inv_n), inv_n])
        params, *_ = np.linalg.lstsq(design, y, rcond=None)
        edge, coeff = float(params[0]), max(float(params[1]), 0.0)
        if params[1] < 0:
            edge = float(np.mean(y))
        pred = edge + coeff * inv_n
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        return WidthFit(
            model="hard_edge_1_over_n",
            edge=float(sign * edge),
            coeff=coeff,
            alpha=1.0,
            rmse=rmse,
            lower_is_better=lower_is_better,
        )

    y_min, y_max = float(np.min(y)), float(np.max(y))
    span = max(y_max - y_min, 1e-6)
    e_lo, e_hi = y_min - 5.0 * span, y_min
    a_lo, a_hi = alpha_bounds
    best_res = None
    for a0 in (0.5, 1.0, 1.5):
        edge0 = y_min - 0.1 * span
        c0 = max(y_max - edge0, 1e-6)

        def residuals(params: np.ndarray) -> np.ndarray:
            ed, coeff, alp = params
            return (ed + coeff * np.power(ns, -alp)) - y

        res = least_squares(
            residuals,
            x0=np.array([edge0, c0, float(np.clip(a0, a_lo + 1e-3, a_hi - 1e-3))], dtype=float),
            bounds=([e_lo, 0.0, a_lo], [e_hi, np.inf, a_hi]),
            max_nfev=4000,
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    edge_opt, coeff_opt, alpha_opt = best_res.x
    pred = edge_opt + coeff_opt * np.power(ns, -alpha_opt)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    return WidthFit(
        model="hard_edge_free",
        edge=float(sign * edge_opt),
        coeff=float(coeff_opt),
        alpha=float(alpha_opt),
        rmse=rmse,
        lower_is_better=lower_is_better,
    )


def fit_width_log_linear(
    n_values: Sequence[float],
    best_scores: Sequence[float],
    *,
    lower_is_better: bool = True,
) -> WidthFit:
    """Fit unbounded log-linear parallel baseline L(N) = a - b * ln(N)."""
    ns = np.asarray(n_values, dtype=float)
    y = _orient(best_scores, lower_is_better)
    ln_n = np.log(ns)
    design = np.column_stack([np.ones_like(ln_n), -ln_n])
    params, *_ = np.linalg.lstsq(design, y, rcond=None)
    intercept, slope = float(params[0]), float(params[1])
    pred = intercept - slope * ln_n
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    sign = 1.0 if lower_is_better else -1.0
    return WidthFit(
        model="log_linear",
        edge=None,
        coeff=slope,
        alpha=float(sign * intercept),
        rmse=rmse,
        lower_is_better=lower_is_better,
    )


def predict_width(fit: WidthFit, n_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Evaluate a fitted width curve at parallel counts `n_values` on the native metric scale."""
    ns = np.asarray(n_values, dtype=float)
    sign = 1.0 if fit.lower_is_better else -1.0
    if fit.model in ("hard_edge_1_over_n", "hard_edge_free"):
        assert fit.edge is not None
        return fit.edge + sign * fit.coeff * np.power(ns, -fit.alpha)
    if fit.model == "log_linear":
        return fit.alpha - sign * fit.coeff * np.log(ns)
    raise ValueError(f"Unknown width model: {fit.model!r}")


# ---------------------------------------------------------------------------
# Trajectory digest reader (Hugging Face release format)
# ---------------------------------------------------------------------------

def load_digest(path: Path | str) -> dict[str, list[dict]]:
    """Load a compressed `.jsonl.gz` (or `.jsonl`) trajectory digest grouped by run id.

    Each row is sorted by `round` and augmented with `cum_generated_tokens`, the cumulative
    effective work W metered by generated output tokens (which include thinking tokens in
    Claude Code transcripts).
    """
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    by_run: dict[str, list[dict]] = collections.defaultdict(list)
    with opener(p, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                by_run[row["run"]].append(row)

    for run_id, rows in by_run.items():
        rows.sort(key=lambda r: r["round"])
        cum_w = 0
        for row in rows:
            if row["round"] > 0:
                tok = row.get("output")
                if tok is None:
                    tok = row.get("output_tokens") or 0
                cum_w += int(tok)
            row["cum_generated_tokens"] = cum_w
    return dict(by_run)
