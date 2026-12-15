"""Unit tests for Depth, Reach, and Width scaling-law estimators and reproduction scripts."""
from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis.fit_laws import (
    align_work_curves,
    exact_best_of_n,
    fit_depth_exponential,
    fit_depth_log_linear,
    fit_depth_power_law,
    fit_single_experiment_exponents,
    fit_width_hard_edge,
    fit_width_log_linear,
    gaussian_best_of_n,
    load_digest,
    paired_branch_test,
    predict_depth,
    predict_width,
    round_mean_work_curve,
    session_stopped_round,
)
from conftest import PYTHON, REPO
from scripts.download_dataset import load_manifest, verify_files


def test_depth_power_law_recovers_parameters_and_forecasts():
    w = np.geomspace(1e5, 8e5, 25)
    true_floor, true_c, true_alpha = 1015.0, 1.5e8, 1.0
    y = true_floor + true_c * np.power(w, -true_alpha)

    fit = fit_depth_power_law(w, y, lower_is_better=True)
    assert fit.model == "power_law"
    assert fit.floor == pytest.approx(true_floor, abs=1.0)
    assert fit.exponent == pytest.approx(true_alpha, abs=0.02)
    assert fit.r2 > 0.9999

    horizon = 6.4e6  # 8x beyond fit window
    expected = true_floor + true_c * (horizon ** (-true_alpha))
    pred = float(predict_depth(fit, [horizon])[0])
    assert abs(pred - expected) / expected < 0.002


def test_depth_power_law_supports_higher_is_better():
    w = np.geomspace(1e5, 1e6, 20)
    y = 850.0 - 3.0e7 * np.power(w, -0.9)
    fit = fit_depth_power_law(w, y, lower_is_better=False)
    assert fit.floor == pytest.approx(850.0, abs=2.0)
    assert fit.exponent == pytest.approx(0.9, abs=0.05)
    pred = predict_depth(fit, w)
    assert np.max(np.abs(pred - y)) < 0.5


def test_depth_baselines_fit_and_predict():
    w = np.geomspace(1e5, 1e6, 15)
    y_log = 2500.0 - 120.0 * np.log(w)
    fit_log = fit_depth_log_linear(w, y_log, lower_is_better=True)
    assert fit_log.floor is None
    assert fit_log.rmse < 1e-8
    assert np.allclose(predict_depth(fit_log, w), y_log)

    y_exp = 1000.0 + 500.0 * np.exp(-2e-6 * w)
    fit_exp = fit_depth_exponential(w, y_exp, lower_is_better=True)
    assert fit_exp.floor == pytest.approx(1000.0, abs=2.0)
    assert fit_exp.rmse < 1e-2


def test_single_experiment_exponents_beta_gamma_relation():
    rng = np.random.default_rng(7)
    n = 4000
    gaps = np.exp(rng.uniform(np.log(5.0), np.log(500.0), size=n))
    p_win = np.clip(0.001 * (gaps ** 1.0), 0.0, 0.95)
    won = rng.random(n) < p_win
    steps = np.where(won, 0.25 * (gaps ** 0.75) * rng.uniform(0.9, 1.1, size=n), 0.0)

    est = fit_single_experiment_exponents(gaps, won, steps, n_bins=8)
    assert est.beta == pytest.approx(1.0, abs=0.15)
    assert est.gamma == pytest.approx(0.75, abs=0.08)
    assert est.kappa == pytest.approx(est.beta + est.gamma - 1.0)
    assert est.alpha_w == pytest.approx(1.0 / est.kappa)


def test_align_work_curves_and_round_mean():
    trajs = [
        ([100, 200, 400], [1500, 1200, 1100]),
        ([100, 300, 500], [1600, 1300, 1050]),
    ]
    res = align_work_curves(trajs, [100, 250, 400], lower_is_better=True)
    assert res["count"].tolist() == [2, 2, 2]
    assert res["mean"].tolist() == pytest.approx([1550.0, 1400.0, 1200.0])

    runs = {
        "r1": [
            {"round": 1, "best_after": 1500, "cum_generated_tokens": 100},
            {"round": 2, "best_after": 1200, "cum_generated_tokens": 200},
            {"round": 3, "best_after": 1100, "cum_generated_tokens": 400},
            {"round": 4, "best_after": 1050, "cum_generated_tokens": 800},
        ],
        "r2": [
            {"round": 1, "best_after": 1600, "cum_generated_tokens": 120},
            {"round": 2, "best_after": 1300, "cum_generated_tokens": 240},
            {"round": 3, "best_after": 1150, "cum_generated_tokens": 440},
            {"round": 4, "best_after": 1100, "cum_generated_tokens": 840},
        ],
    }
    w_raw, l_raw, w_grid, l_grid = round_mean_work_curve(runs, min_round=2, n_log_points=10)
    assert len(w_raw) == 3
    assert l_raw[0] == pytest.approx(1250.0)
    assert len(w_grid) == 10 and np.all(np.diff(l_grid) <= 1e-12)


def test_reach_paired_branch_exact_sign_flip_and_stop_round():
    # 16/16 positive differences -> exact two-sided sign-flip p = 2 / 2^16 = 3.0517578e-5
    control = np.full(16, 1200.0)
    treatment = control - np.full(16, 40.5)
    res = paired_branch_test(treatment, control, lower_is_better=True)
    assert res.n == 16 and res.wins == 16 and res.losses == 0 and res.ties == 0
    assert res.mean_gain == pytest.approx(40.5)
    assert res.p_value == pytest.approx(2.0 / (2 ** 16), rel=1e-9)

    assert session_stopped_round([True, True, False, True, False, False]) == 6
    assert session_stopped_round([True, True, True, True, False, False]) is None


def test_width_exact_best_of_n_matches_brute_force_and_1_over_n_fit():
    scores = [1101.0, 1110.0, 1125.0, 1140.0, 1180.0, 1220.0]
    ns, bon = exact_best_of_n(scores, [1, 2, 3, 4, 6], lower_is_better=True)
    for n, val in zip(ns.astype(int), bon):
        brute = np.mean([min(sub) for sub in itertools.combinations(scores, n)])
        assert val == pytest.approx(brute, rel=1e-12)

    # Synthetic exact 1/N bounded curve
    ns_fit = np.array([1, 2, 4, 8, 16], dtype=float)
    y = 1095.0 + 64.0 / ns_fit
    fit_recip = fit_width_hard_edge(ns_fit, y, lower_is_better=True, fixed_reciprocal=True)
    assert fit_recip.edge == pytest.approx(1095.0, abs=1e-6)
    assert fit_recip.coeff == pytest.approx(64.0, abs=1e-6)
    assert fit_recip.rmse < 1e-8
    assert predict_width(fit_recip, [32])[0] == pytest.approx(1097.0, abs=1e-6)

    fit_free = fit_width_hard_edge(ns_fit, y, lower_is_better=True, fixed_reciprocal=False)
    assert fit_free.alpha == pytest.approx(1.0, abs=1e-3)

    fit_log = fit_width_log_linear(ns_fit, y, lower_is_better=True)
    assert fit_log.rmse > fit_recip.rmse

    gauss = gaussian_best_of_n(scores, [1, 4, 16], lower_is_better=True)
    assert gauss[0] == pytest.approx(np.mean(scores)) and gauss[2] < gauss[1] < gauss[0]


def test_load_digest_and_manifest_verification(tmp_path: Path):
    digest_path = tmp_path / "sample.jsonl.gz"
    rows = [
        {"run": "r1", "round": 0, "best_after": 147734, "output": None},
        {"run": "r1", "round": 1, "best_after": 1800, "output": 100000},
        {"run": "r1", "round": 2, "best_after": 1500, "output": 50000},
    ]
    with gzip.open(digest_path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    loaded = load_digest(digest_path)
    assert [r["cum_generated_tokens"] for r in loaded["r1"]] == [0, 100000, 150000]

    raw = digest_path.read_bytes()
    manifest_path = tmp_path / "manifest.tsv"
    manifest_path.write_text(
        f"path\tbytes\tsha256\nsample.jsonl.gz\t{len(raw)}\t{hashlib.sha256(raw).hexdigest()}\n",
        encoding="utf-8",
    )
    manifest = load_manifest(manifest_path)
    assert verify_files(tmp_path, ["sample.jsonl.gz"], manifest) == 1


def test_reproduce_laws_cli_demo():
    proc = subprocess.run(
        [PYTHON, str(REPO / "scripts" / "reproduce_laws.py"), "--demo"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Depth: Effective-Work Power Law" in proc.stdout
    assert "Reach: Session-Floor Paired Branches" in proc.stdout
    assert "Width: Parallel Best-of-N Hard Edge" in proc.stdout
