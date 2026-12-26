"""Pyomo APPSI HiGHS solver wrapper, cross-solver agreement checks, and dual extraction."""

from __future__ import annotations

from typing import Any, Sequence

import pyomo.environ as pyo


def solve_pyomo_highs(
    mod: pyo.ConcreteModel,
    mip_gap: float = 5e-3,
    time_limit: float = 40.0,
    load_solution: bool = True,
) -> Any:
    """Solve a Pyomo model with APPSI HiGHS, keeping feasible incumbents on time limits."""
    from pyomo.contrib import appsi

    opt = appsi.solvers.Highs()
    opt.config.load_solution = False
    opt.highs_options["mip_rel_gap"] = float(mip_gap)
    opt.highs_options["time_limit"] = float(time_limit)
    res = opt.solve(mod)
    if res.best_feasible_objective is None and res.termination_condition != appsi.base.TerminationCondition.optimal:
        raise RuntimeError(f"HiGHS termination: {res.termination_condition}")
    if load_solution:
        opt.load_vars()
    return res


def verify_solver_agreement(results: dict[str, float], tol: float = 1e-4) -> dict[str, Any]:
    """Verify objective values across independent solvers agree within `tol`."""
    if len(results) < 2:
        raise ValueError("Need at least two solver results to verify agreement.")
    items = list(results.items())
    ref_name, ref_val = items[0]
    max_diff = 0.0
    for name, val in items[1:]:
        diff = abs(float(ref_val) - float(val))
        max_diff = max(max_diff, diff)
        if diff >= tol:
            raise AssertionError(
                f"Solver discrepancy between '{ref_name}' ({ref_val:.6f}) and '{name}' ({val:.6f}): "
                f"|diff| = {diff:.6e} >= {tol}"
            )
    return {"reference": ref_name, "objective": float(ref_val), "max_diff": max_diff, "tol": tol}


def extract_lp_shadow_prices(
    scipy_res: Any,
    constraint_names: Sequence[str],
    tol: float = 1e-6,
) -> list[dict[str, Any]]:
    """Extract binding or non-zero shadow prices from a SciPy HiGHS `linprog` result."""
    duales = -scipy_res.ineqlin.marginals
    residuals = scipy_res.ineqlin.residual
    out: list[dict[str, Any]] = []
    for idx, name in enumerate(constraint_names):
        ps = float(duales[idx])
        slack = float(residuals[idx])
        if abs(ps) > tol or abs(slack) < 1e-5:
            out.append(
                {
                    "constraint": str(name),
                    "shadow_price": round(ps, 6),
                    "slack": round(slack, 6),
                }
            )
    return out
