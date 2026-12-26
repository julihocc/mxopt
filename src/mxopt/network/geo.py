"""Spatial distance, OSRM routing, and NetworkX coverage graph primitives."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import networkx as nx
import numpy as np
import pandas as pd
import requests

OSRM_TABLE_URL = "https://router.project-osrm.org/table/v1/driving/"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute geodesic distance in kilometers between two WGS84 coordinates."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def pairwise_haversine_matrix(lats: Sequence[float], lons: Sequence[float]) -> np.ndarray:
    """Compute symmetric NxN geodesic distance matrix in kilometers."""
    n = len(lats)
    if len(lons) != n:
        raise ValueError("lats and lons must have the same length.")
    mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = haversine_km(float(lats[i]), float(lons[i]), float(lats[j]), float(lons[j]))
            mat[i, j] = d
            mat[j, i] = d
    return mat


def fetch_osrm_matrix(
    nodes: pd.DataFrame,
    lat_col: str = "lat",
    lon_col: str = "lon",
    timeout: int = 30,
    tortuosity: float = 1.32,
    speed_kmh: float = 24.0,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Query asymmetric driving distances (km) and durations (minutes) via OSRM with fallback."""
    coords = ";".join(f"{float(r[lon_col]):.5f},{float(r[lat_col]):.5f}" for _, r in nodes.iterrows())
    url = f"{OSRM_TABLE_URL}{coords}?annotations=distance,duration"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("code") == "Ok":
            dist_km = np.array(payload["distances"], dtype=float) / 1000.0
            dur_min = np.array(payload["durations"], dtype=float) / 60.0
            return dist_km, dur_min, "osrm_live"
    except Exception:
        pass

    n = len(nodes)
    dist_km = np.zeros((n, n), dtype=float)
    dur_min = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i != j:
                g = haversine_km(
                    float(nodes.loc[i, lat_col]),
                    float(nodes.loc[i, lon_col]),
                    float(nodes.loc[j, lat_col]),
                    float(nodes.loc[j, lon_col]),
                )
                dist_km[i, j] = tortuosity * g
                dur_min[i, j] = (dist_km[i, j] / speed_kmh) * 60.0 + 2.0
    return dist_km, dur_min, "haversine_fallback"


def build_coverage_graph(
    nodes: pd.DataFrame,
    distance_matrix: np.ndarray,
    max_distance: float,
    node_attrs: Sequence[str] | None = None,
    edge_cost_fn: Callable[[int, int, float], float] | None = None,
) -> nx.DiGraph:
    """Build directed coverage graph with edges where distance_matrix[i, j] <= max_distance."""
    g = nx.DiGraph()
    n = len(nodes)
    attrs = list(node_attrs or [])
    for i in range(n):
        data = {col: nodes.loc[i, col] for col in attrs if col in nodes.columns}
        g.add_node(i, **data)

    for i in range(n):
        for j in range(n):
            d = float(distance_matrix[i, j])
            if d <= max_distance:
                edge_data: dict[str, Any] = {"distance": d}
                if edge_cost_fn is not None:
                    edge_data["cost"] = float(edge_cost_fn(i, j, d))
                g.add_edge(i, j, **edge_data)
    return g
