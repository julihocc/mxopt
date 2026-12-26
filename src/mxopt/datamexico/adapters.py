"""Adapters converting Data Mexico tables into solver-ready parameters and matrices."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd


def to_indexed_parameter(
    df: pd.DataFrame,
    index_cols: Sequence[str],
    value_col: str,
    aggfunc: str = "sum",
    fill_value: float | None = None,
) -> dict[Any, float]:
    """Aggregate a DataFrame into an indexed parameter dictionary for Pyomo or OR-Tools."""
    grouped = df.groupby(list(index_cols), as_index=False)[value_col].agg(aggfunc)
    out: dict[Any, float] = {}
    multi = len(index_cols) > 1
    for _, row in grouped.iterrows():
        key = tuple(row[c] for c in index_cols) if multi else row[index_cols[0]]
        val = row[value_col]
        if pd.isna(val):
            if fill_value is None:
                continue
            val = fill_value
        out[key] = float(val)
    return out


def to_matrix(
    df: pd.DataFrame,
    row_col: str,
    col_col: str,
    value_col: str,
    aggfunc: str = "sum",
    fill_value: float = 0.0,
) -> tuple[np.ndarray, list[Any], list[Any]]:
    """Pivot a DataFrame into a dense 2D NumPy array along with ordered row and column keys."""
    piv = df.pivot_table(
        index=row_col,
        columns=col_col,
        values=value_col,
        aggfunc=aggfunc,
        fill_value=fill_value,
    )
    piv = piv.sort_index(axis=0).sort_index(axis=1)
    return piv.to_numpy(dtype=float), list(piv.index), list(piv.columns)
