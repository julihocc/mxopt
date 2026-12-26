"""Exact Lorenz-Gini spatial equity linearizations and post-hoc metrics."""

from mxopt.equity.lorenz import (
    add_gini_bound_constraints,
    add_lorenz_k_sums,
    exact_gini,
    lorenz_gini_welfare_expr,
    lorenz_k_sum_expr,
)

__all__ = [
    "add_gini_bound_constraints",
    "add_lorenz_k_sums",
    "exact_gini",
    "lorenz_gini_welfare_expr",
    "lorenz_k_sum_expr",
]
