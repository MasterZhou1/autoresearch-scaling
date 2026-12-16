"""Offline unit tests for audit_claims.py and figures/reproduce_figures.py helpers."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_audit_claims_helpers():
    mod = _load_module("scripts/audit_claims.py", "audit_claims")
    lo, hi = mod.paired_bootstrap_ci(np.array([10.0, 20.0, 30.0, 40.0]), n_boot=500, seed=7)
    assert lo < 25.0 < hi

    df_t = pd.DataFrame([{"run_id": "ti-1h", "best_sealed_score": 6600.0}, {"run_id": "ti-2h", "best_sealed_score": 6700.0}])
    df_c = pd.DataFrame([{"run_id": "ti-1p", "best_sealed_score": 7000.0}, {"run_id": "ti-2p", "best_sealed_score": 7100.0}])
    t_vals, c_vals = mod._extract_paired_by_suffix(df_t, df_c, treat_strip="ti-", ctrl_strip="ti-")
    assert t_vals == [6600.0, 6700.0]
    assert c_vals == [7000.0, 7100.0]


def test_reproduce_figures_module_and_docs():
    mod = _load_module("scripts/figures/reproduce_figures.py", "reproduce_figures")
    assert callable(mod.plot_depth_law)
    assert callable(mod.plot_reach_floors)
    assert callable(mod.plot_width_edge)
    assert (REPO / "docs" / "claim-evidence-map.md").is_file()
    assert (REPO / "docs" / "prompts.md").is_file()
