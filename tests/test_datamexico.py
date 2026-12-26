"""Tests for universal Data Mexico client, schema validation, and snapshot cascade."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from mxopt.datamexico import (
    CubeSchema,
    DataMexicoClient,
    audit_geo_completeness,
    load_or_fetch,
    sha256_file,
    write_dataset_manifest,
)

SAMPLE_CUBE_PAYLOAD: dict[str, Any] = {
    "name": "banxico_mun_income_remittances",
    "dimensions": [
        {
            "name": "Geography Municipality",
            "type": "geo",
            "hierarchies": [
                {
                    "name": "Geography",
                    "levels": [
                        {"name": "State", "annotations": {"caption_es": "Entidad federativa"}},
                        {"name": "Municipality", "annotations": {"caption_es": "Municipio"}},
                    ],
                }
            ],
        },
        {
            "name": "Time",
            "type": "time",
            "hierarchies": [
                {
                    "name": "Date",
                    "levels": [
                        {"name": "Quarter", "annotations": {"caption_es": "Trimestre"}},
                    ],
                }
            ],
        },
    ],
    "measures": [{"name": "Remittance Amount"}],
    "annotations": {
        "topic_es": "Remesas",
        "topic_en": "Remittances",
        "table_es": "Remesas recibidas por municipio",
        "table_en": "Remittances Received by Municipality",
        "source_name": "Banco de México",
        "source_link": "https://www.banxico.org.mx/",
    },
}


class _FakeResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, str] | None]] = []

    def get(self, url: str, params: dict[str, str] | None = None, timeout: int = 30) -> _FakeResponse:
        self.calls.append((url, params))
        if url.endswith("/cubes"):
            return _FakeResponse({"cubes": [SAMPLE_CUBE_PAYLOAD]})
        if url.endswith("/cubes/banxico_mun_income_remittances"):
            return _FakeResponse(SAMPLE_CUBE_PAYLOAD)
        if url.endswith("/members"):
            return _FakeResponse({"data": [{"ID": 9, "ES Label": "Ciudad de México"}]})
        if url.endswith("/data.jsonrecords"):
            return _FakeResponse(
                {
                    "data": [
                        {
                            "Municipality ID": 9002,
                            "Municipality": "Azcapotzalco",
                            "Quarter": "2026-Q2",
                            "Remittance Amount": 12_500_000.0,
                        },
                        {
                            "Municipality ID": 9999,
                            "Municipality": "No Informado",
                            "Quarter": "2026-Q2",
                            "Remittance Amount": 500_000.0,
                        },
                    ]
                }
            )
        raise AssertionError(f"Unexpected URL: {url}")


def test_schema_validation_and_search() -> None:
    client = DataMexicoClient(session=_FakeSession())
    cubes = client.list_cubes()
    assert len(cubes) == 1
    assert cubes.loc[0, "cube"] == "banxico_mun_income_remittances"

    hits = client.search_cubes("remesas")
    assert len(hits) == 1

    schema = CubeSchema.from_api_dict(SAMPLE_CUBE_PAYLOAD)
    schema.validate_query(["Municipality", "Quarter"], ["Remittance Amount"], cuts={"State": 9})

    with pytest.raises(ValueError, match="Invalid drilldown"):
        schema.validate_query(["NonExistent"], ["Remittance Amount"])
    with pytest.raises(ValueError, match="Invalid measure"):
        schema.validate_query(["Municipality"], ["Fake Measure"])
    with pytest.raises(ValueError, match="Invalid cut"):
        schema.validate_query(["Municipality"], ["Remittance Amount"], cuts={"BadCut": 1})


def test_query_save_snapshot_and_geo_audit(tmp_path: Path) -> None:
    client = DataMexicoClient(session=_FakeSession())
    res = client.query(
        cube="banxico_mun_income_remittances",
        drilldowns=["Municipality", "Quarter"],
        measures=["Remittance Amount"],
        cuts={"State": 9},
    )
    out = res.save_snapshot(tmp_path / "remesas.csv", write_manifest=True)
    assert out.exists()
    manifest = json.loads((tmp_path / "remesas.manifest.json").read_text(encoding="utf-8"))
    assert manifest["sha256"] == sha256_file(out)
    assert manifest["rows"] == 2

    audit = audit_geo_completeness(
        res.df,
        geo_col="Municipality ID",
        value_col="Remittance Amount",
        unknown_codes=(9999,),
        valid_range=(9002, 9017),
    )
    assert audit["valid_rows"] == 1
    assert audit["unknown_rows"] == 1
    assert audit["unknown_share_pct"] == pytest.approx(3.8462, abs=1e-4)

    ds_manifest = write_dataset_manifest([out], tmp_path / "datasets.json", "test-ds", "0.1.0")
    assert ds_manifest["files"][0]["sha256"] == manifest["sha256"]


def test_load_or_fetch_fallback_to_local_snapshot(tmp_path: Path) -> None:
    class _FailingSession:
        def get(self, url: str, params: dict[str, str] | None = None, timeout: int = 30) -> Any:
            raise RuntimeError("offline")

    snap = tmp_path / "cached.csv"
    pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]}).to_csv(snap, index=False)
    digest = sha256_file(snap)

    client = DataMexicoClient(session=_FailingSession(), max_retries=1)
    df, origin = load_or_fetch(
        client=client,
        cube="banxico_mun_income_remittances",
        drilldowns=["Municipality"],
        measures=["Remittance Amount"],
        snapshot_path=snap,
        prefer_live=True,
        expected_sha256=digest,
    )
    assert len(df) == 2
    assert origin.startswith("local_snapshot")
