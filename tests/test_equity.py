"""Tests for exact Ogryczak-Sliwinski Lorenz k-sum linearization and Gini bounds."""

import numpy as np
import pyomo.environ as pyo
import pytest

from mxopt.equity import (
    add_gini_bound_constraints,
    add_lorenz_k_sums,
    exact_gini,
    lorenz_gini_welfare_expr,
)
from mxopt.solvers import solve_pyomo_highs


def test_lorenz_gini_welfare_and_bound_exactness() -> None:
    u_vec = np.array([1.0, 2.0, 5.0, 8.0])
    g_expected = exact_gini(u_vec)
    w_expected = float(u_vec.mean()) * (1.0 - g_expected)

    mod = pyo.ConcreteModel()
    mod.S = pyo.RangeSet(0, 0)
    mod.B = pyo.RangeSet(0, 3)
    mod.u = pyo.Var(mod.S, mod.B, domain=pyo.NonNegativeReals)
    for i, val in enumerate(u_vec):
        mod.u[0, i].fix(float(val))

    ctx = add_lorenz_k_sums(mod, mod.u, mod.S, mod.B)
    mod.obj = pyo.Objective(expr=lorenz_gini_welfare_expr(ctx, 0), sense=pyo.maximize)
    solve_pyomo_highs(mod, mip_gap=1e-6)
    assert float(pyo.value(mod.obj)) == pytest.approx(w_expected, abs=1e-6)


def test_gini_bound_constraint_enforces_cap() -> None:
    mod = pyo.ConcreteModel()
    mod.S = pyo.RangeSet(0, 0)
    mod.B = pyo.RangeSet(0, 2)
    mod.u = pyo.Var(mod.S, mod.B, bounds=(0.0, 10.0))
    mod.c_sum = pyo.Constraint(expr=sum(mod.u[0, i] for i in mod.B) <= 12.0)

    weights = [3.0, 1.0, 1.0]
    ctx = add_lorenz_k_sums(mod, mod.u, mod.S, mod.B)
    add_gini_bound_constraints(mod, ctx, mod.u, mod.S, gini_max=0.10)
    mod.obj = pyo.Objective(expr=sum(weights[i] * mod.u[0, i] for i in mod.B), sense=pyo.maximize)

    solve_pyomo_highs(mod, mip_gap=1e-6)
    u_sol = np.array([float(pyo.value(mod.u[0, i])) for i in mod.B])
    assert exact_gini(u_sol) <= 0.10 + 1e-6
