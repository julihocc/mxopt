"""Tests for cross-solver verification, scenario generation, reporting, and repo audits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mxopt.audit import audit_repository, check_bibtex_integrity, check_forbidden_terms
from mxopt.reporting import export_booktabs_table
from mxopt.scenarios import (
    generate_lognormal_shock_scenarios,
    ledoit_wolf_shrinkage,
    partition_capacity_clusters,
)
from mxopt.solvers import verify_solver_agreement


def test_verify_solver_agreement() -> None:
    ok = verify_solver_agreement({"scipy": 97.4818, "pyomo": 97.48181, "ortools": 97.48179}, tol=1e-4)
    assert ok["max_diff"] < 1e-4

    with pytest.raises(AssertionError, match="Solver discrepancy"):
        verify_solver_agreement({"scipy": 97.48, "pyomo": 96.0}, tol=1e-4)


def test_scenarios_and_clustering() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(0.01, 0.05, size=(20, 4))
    cov = ledoit_wolf_shrinkage(x, shrink=0.25)
    assert cov.shape == (4, 4)

    mu_q = x.mean(axis=0)
    caps = {"caps_corr": np.array([10.0, 12.0, 14.0, 16.0])}
    scens = generate_lognormal_shock_scenarios(mu_q, cov, caps, n_scen=10, seed=202702)
    assert len(scens) == 10
    assert sum(s["prob"] for s in scens) == pytest.approx(1.0)

    clusters, cl_probs = partition_capacity_clusters([sum(s["caps_corr"]) for s in scens], [s["prob"] for s in scens], 3)
    assert len(clusters) == 3
    assert sum(cl_probs) == pytest.approx(1.0)


def test_reporting_and_audit(tmp_path: Path) -> None:
    tex_tab = export_booktabs_table(
        headers=["A", "B"],
        rows=[["x", "1.0"]],
        col_spec="lr",
        output_path=tmp_path / "tab.tex",
    )
    assert "\\toprule" in tex_tab
    assert (tmp_path / "tab.tex").exists()

    (tmp_path / "README.md").write_text("Transparencia sobre inteligencia artificial.", encoding="utf-8")
    (tmp_path / "ref.bib").write_text("@article{key1, title={Test}}", encoding="utf-8")
    (tmp_path / "paper.tex").write_text("See \\cite{key1}.", encoding="utf-8")

    assert audit_repository(
        tmp_path,
        expected_files=["README.md", "tab.tex"],
        tex_files=[tmp_path / "paper.tex"],
        bib_path=tmp_path / "ref.bib",
    ) == []
    assert check_bibtex_integrity([tmp_path / "paper.tex"], tmp_path / "ref.bib", check_orphans=True) == []
    assert check_forbidden_terms([tmp_path / "paper.tex"], ["secret_leak"]) == []
