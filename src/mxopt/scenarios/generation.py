"""Stochastic scenario generation with Ledoit-Wolf shrinkage and quantile clustering."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def ledoit_wolf_shrinkage(x: np.ndarray, shrink: float = 0.25) -> np.ndarray:
    """Compute diagonal-target shrunk covariance matrix for empirical growth rates."""
    t, p = x.shape
    x_centered = x - x.mean(axis=0, keepdims=True)
    sample_cov = (x_centered.T @ x_centered) / max(t - 1, 1)
    diag_target = np.diag(np.diag(sample_cov))
    cov = (1.0 - shrink) * sample_cov + shrink * diag_target
    return cov + 1e-6 * np.eye(p)


def generate_lognormal_shock_scenarios(
    mu_q: np.ndarray,
    cov_q: np.ndarray,
    base_caps_by_regime: dict[str, np.ndarray],
    n_scen: int,
    seed: int,
    horizon_periods: float = 4.0,
    stress_frac: float = 0.20,
    stress_shift: float = -0.18,
    stress_cov_mult: float = 1.35,
    clip_mult: tuple[float, float] = (0.60, 1.45),
    clip_cap: tuple[float, float] = (6.0, 38.0),
) -> list[dict[str, Any]]:
    """Generate equiprobable multivariate lognormal shock scenarios (normal + macro stress)."""
    rng = np.random.default_rng(seed)
    n_stress = max(1, int(round(stress_frac * n_scen)))
    n_norm = n_scen - n_stress

    mu_ann = horizon_periods * mu_q
    cov_ann = horizon_periods * cov_q
    draws_norm = rng.multivariate_normal(mu_ann, cov_ann, size=n_norm)
    mu_stress = mu_ann + stress_shift
    draws_stress = rng.multivariate_normal(mu_stress, stress_cov_mult * cov_ann, size=n_stress)

    all_draws = np.vstack([draws_norm, draws_stress])
    mults = np.clip(np.exp(all_draws), clip_mult[0], clip_mult[1])

    scenarios: list[dict[str, Any]] = []
    prob = 1.0 / float(n_scen)
    for idx in range(n_scen):
        m_vec = mults[idx]
        entry: dict[str, Any] = {
            "omega": idx,
            "prob": prob,
            "is_stress": bool(idx >= n_norm),
            "mults": [round(float(v), 6) for v in m_vec],
        }
        for key, base_vec in base_caps_by_regime.items():
            caps = np.clip(base_vec * m_vec, clip_cap[0], clip_cap[1]).round(4)
            entry[key] = [float(v) for v in caps]
        scenarios.append(entry)
    return scenarios


def partition_capacity_clusters(
    scenario_totals: Sequence[float],
    probs: Sequence[float],
    n_clusters: int = 3,
) -> tuple[list[list[int]], list[float]]:
    """Partition scenarios into capacity-quantile clusters for Partial Benders Decomposition."""
    order = np.argsort(np.asarray(scenario_totals, dtype=float))
    n_cl = min(int(n_clusters), len(order))
    clusters = [list(map(int, arr)) for arr in np.array_split(order, n_cl)]
    p_arr = np.asarray(probs, dtype=float)
    cl_probs = [float(sum(p_arr[s] for s in cl)) for cl in clusters]
    return clusters, cl_probs
