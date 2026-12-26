"""Tests for Data Mexico table-to-optimization adapters."""

import numpy as np
import pandas as pd

from mxopt.datamexico import to_indexed_parameter, to_matrix


def test_to_indexed_parameter_and_matrix() -> None:
    df = pd.DataFrame(
        {
            "borough": [9002, 9002, 9003],
            "program": ["A", "B", "A"],
            "val": [10.0, 5.0, 8.0],
        }
    )
    params = to_indexed_parameter(df, ["borough", "program"], "val")
    assert params[(9002, "A")] == 10.0
    assert params[(9003, "A")] == 8.0

    mat, rows, cols = to_matrix(df, "borough", "program", "val", fill_value=0.0)
    assert rows == [9002, 9003]
    assert cols == ["A", "B"]
    assert np.allclose(mat, [[10.0, 5.0], [8.0, 0.0]])
