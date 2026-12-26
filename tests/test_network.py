"""Tests for spatial distances and coverage graph builders."""

import pandas as pd
import pytest

from mxopt.network import build_coverage_graph, haversine_km, pairwise_haversine_matrix


def test_haversine_and_coverage_graph() -> None:
    d_zero = haversine_km(19.4326, -99.1332, 19.4326, -99.1332)
    assert d_zero == pytest.approx(0.0, abs=1e-9)

    nodes = pd.DataFrame(
        {
            "name": ["Centro", "Coyoacan", "MilpaAlta"],
            "lat": [19.4326, 19.3498, 19.1924],
            "lon": [-99.1332, -99.1620, -99.0230],
        }
    )
    dist = pairwise_haversine_matrix(nodes["lat"], nodes["lon"])
    assert dist.shape == (3, 3)
    assert dist[0, 1] == pytest.approx(dist[1, 0], abs=1e-9)
    assert 9.0 < dist[0, 1] < 11.0

    g = build_coverage_graph(nodes, dist, max_distance=12.0, node_attrs=["name"])
    assert g.has_edge(0, 1)
    assert not g.has_edge(0, 2)
    assert g.nodes[0]["name"] == "Centro"
