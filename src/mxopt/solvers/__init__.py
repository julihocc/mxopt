"""Multi-solver execution, cross-verification, and LP dual extraction."""

from mxopt.solvers.verification import (
    extract_lp_shadow_prices,
    solve_pyomo_highs,
    verify_solver_agreement,
)

__all__ = [
    "extract_lp_shadow_prices",
    "solve_pyomo_highs",
    "verify_solver_agreement",
]
