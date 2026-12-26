"""Exact Ogryczak-Sliwinski Lorenz k-sum linearization and Gini spatial equity helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyomo.environ as pyo


def exact_gini(u: np.ndarray) -> float:
    """Compute exact Gini coefficient G(u) = sum_{i<j} |u_i - u_j| / (n * sum u_i)."""
    arr = np.asarray(u, dtype=float)
    n = len(arr)
    tot = float(np.sum(arr))
    if n == 0 or tot <= 1e-12:
        return 0.0
    diff_sum = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            diff_sum += abs(float(arr[i]) - float(arr[j]))
    return diff_sum / (n * tot)


def add_lorenz_k_sums(
    model: pyo.ConcreteModel,
    u_var: Any,
    scenarios: Any,
    entities: Any,
    prefix: str = "lorenz",
) -> dict[str, Any]:
    """Attach Ogryczak-Sliwinski Lorenz auxiliary variables and constraints to a Pyomo model."""
    entity_list = list(entities)
    n_b = len(entity_list)
    m_set = pyo.RangeSet(1, n_b)
    setattr(model, f"{prefix}_M", m_set)

    theta = pyo.Var(scenarios, m_set, domain=pyo.Reals)
    d_var = pyo.Var(scenarios, m_set, entities, domain=pyo.NonNegativeReals)
    setattr(model, f"{prefix}_theta", theta)
    setattr(model, f"{prefix}_d", d_var)

    def _rule(_mod: pyo.ConcreteModel, s: Any, mm: int, i: Any) -> Any:
        return theta[s, mm] - d_var[s, mm, i] <= u_var[s, i]

    con = pyo.Constraint(scenarios, m_set, entities, rule=_rule)
    setattr(model, f"{prefix}_c", con)
    return {"M": m_set, "theta": theta, "d": d_var, "entities": entity_list}


def lorenz_k_sum_expr(lorenz_ctx: dict[str, Any], s: Any, mm: int) -> Any:
    """Return the m-th Lorenz k-sum (sum of the m smallest outcomes) in scenario s."""
    theta = lorenz_ctx["theta"]
    d_var = lorenz_ctx["d"]
    entities = lorenz_ctx["entities"]
    return mm * theta[s, mm] - sum(d_var[s, mm, i] for i in entities)


def lorenz_gini_welfare_expr(lorenz_ctx: dict[str, Any], s: Any) -> Any:
    """Return exact Gini social welfare W_G(u) = mu(u) * (1 - G(u)) in scenario s."""
    entities = lorenz_ctx["entities"]
    n_b = len(entities)
    n_f = float(n_b)
    return sum((2.0 / (n_f * n_f)) * lorenz_k_sum_expr(lorenz_ctx, s, mm) for mm in range(1, n_b)) + (
        1.0 / (n_f * n_f)
    ) * lorenz_k_sum_expr(lorenz_ctx, s, n_b)


def add_gini_bound_constraints(
    model: pyo.ConcreteModel,
    lorenz_ctx: dict[str, Any],
    u_var: Any,
    scenarios: Any,
    gini_max: float,
    name: str = "c_gini_eps",
) -> pyo.Constraint:
    """Enforce exact G(u_s) <= gini_max via W_G(u_s) >= (1 - gini_max) * mean(u_s)."""
    entities = lorenz_ctx["entities"]
    n_f = float(len(entities))
    con = pyo.Constraint(
        scenarios,
        rule=lambda _m, s: lorenz_gini_welfare_expr(lorenz_ctx, s)
        >= (1.0 - float(gini_max)) * (1.0 / n_f) * sum(u_var[s, i] for i in entities),
    )
    setattr(model, name, con)
    return con
