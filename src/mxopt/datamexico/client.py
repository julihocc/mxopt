"""Universal client for Data Mexico Tesseract API (all public cubes)."""

from __future__ import annotations

import hashlib
import json
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_URL = "https://www.economia.gob.mx/datamexico/api"


def _strip_accents(text: str) -> str:
    """Normalize text to ASCII lowercase for accent-insensitive search."""
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()


@dataclass
class CubeSchema:
    """Structured metadata and validation rules for a Data Mexico Tesseract cube."""

    name: str
    dimensions: list[dict[str, Any]]
    levels: dict[str, dict[str, Any]]
    measures: list[str]
    topic_es: str = ""
    topic_en: str = ""
    table_es: str = ""
    table_en: str = ""
    source_name: str = ""
    source_link: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_api_dict(cls, payload: dict[str, Any]) -> CubeSchema:
        """Build a CubeSchema from `/api/cubes/{cube}` JSON payload."""
        levels: dict[str, dict[str, Any]] = {}
        for dim in payload.get("dimensions", []):
            dim_name = str(dim.get("name", ""))
            dim_type = str(dim.get("type", ""))
            for hier in dim.get("hierarchies", []):
                hier_name = str(hier.get("name", ""))
                for lvl in hier.get("levels", []):
                    lvl_name = str(lvl.get("name", ""))
                    if lvl_name:
                        levels[lvl_name] = {
                            "dimension": dim_name,
                            "type": dim_type,
                            "hierarchy": hier_name,
                            "caption_es": (lvl.get("annotations") or {}).get("caption_es", ""),
                        }
        measures = [str(m.get("name", "")) for m in payload.get("measures", []) if m.get("name")]
        ann = payload.get("annotations") or {}
        return cls(
            name=str(payload.get("name", "")),
            dimensions=list(payload.get("dimensions", [])),
            levels=levels,
            measures=measures,
            topic_es=str(ann.get("topic_es", "")),
            topic_en=str(ann.get("topic_en", "")),
            table_es=str(ann.get("table_es", "")),
            table_en=str(ann.get("table_en", "")),
            source_name=str(ann.get("source_name", "")),
            source_link=str(ann.get("source_link", "")),
            raw=payload,
        )

    def validate_query(
        self,
        drilldowns: list[str],
        measures: list[str],
        cuts: dict[str, Any] | None = None,
    ) -> None:
        """Validate requested drilldowns, measures, and cuts against cube schema."""
        if not drilldowns:
            raise ValueError(f"Cube '{self.name}' requires at least one drilldown level.")
        if not measures:
            raise ValueError(f"Cube '{self.name}' requires at least one measure.")

        valid_levels = set(self.levels.keys())
        bad_dd = [d for d in drilldowns if d not in valid_levels]
        if bad_dd:
            raise ValueError(
                f"Invalid drilldown(s) {bad_dd} for cube '{self.name}'. "
                f"Valid levels: {sorted(valid_levels)}"
            )

        valid_measures = set(self.measures)
        bad_m = [m for m in measures if m not in valid_measures]
        if bad_m:
            raise ValueError(
                f"Invalid measure(s) {bad_m} for cube '{self.name}'. "
                f"Valid measures: {sorted(valid_measures)}"
            )

        if cuts:
            bad_cuts = [k for k in cuts if k not in valid_levels]
            if bad_cuts:
                raise ValueError(
                    f"Invalid cut level(s) {bad_cuts} for cube '{self.name}'. "
                    f"Valid levels: {sorted(valid_levels)}"
                )


@dataclass
class QueryResult:
    """Result of a Data Mexico query with provenance metadata and snapshot export."""

    cube: str
    params: dict[str, str]
    df: pd.DataFrame
    source: str
    fetched_at_utc: str
    source_name: str = ""
    source_link: str = ""

    def save_snapshot(self, csv_path: Path | str, write_manifest: bool = True) -> Path:
        """Save dataframe to UTF-8 CSV and optionally write a SHA-256 provenance manifest."""
        out = Path(csv_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(out, index=False, encoding="utf-8")
        if write_manifest:
            digest = hashlib.sha256(out.read_bytes()).hexdigest()
            manifest = {
                "cube": self.cube,
                "params": self.params,
                "rows": int(len(self.df)),
                "columns": list(self.df.columns),
                "source": self.source,
                "fetched_at_utc": self.fetched_at_utc,
                "source_name": self.source_name,
                "source_link": self.source_link,
                "sha256": digest,
                "file": out.name,
            }
            manifest_path = out.with_suffix(".manifest.json")
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return out


class DataMexicoClient:
    """Universal HTTP client for Data Mexico Tesseract API."""

    def __init__(
        self,
        base_url: str = BASE_URL,
        timeout: int = 30,
        max_retries: int = 3,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = int(timeout)
        self.max_retries = max(1, int(max_retries))
        self.session = session or requests.Session()
        self._cubes_cache: list[dict[str, Any]] | None = None
        self._schema_cache: dict[str, CubeSchema] = {}

    def _get_json(self, path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        """Issue GET request with exponential backoff on transient 429/5xx errors."""
        url = f"{self.base_url}/{path.lstrip('/')}"
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code in {429, 500, 502, 503, 504} and attempt < self.max_retries - 1:
                    time.sleep(0.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                return dict(resp.json())
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def list_cubes(self, refresh: bool = False) -> pd.DataFrame:
        """Return metadata table of all public Data Mexico cubes."""
        if self._cubes_cache is None or refresh:
            payload = self._get_json("cubes")
            self._cubes_cache = list(payload.get("cubes", []))

        rows: list[dict[str, Any]] = []
        for cube in self._cubes_cache:
            schema = CubeSchema.from_api_dict(cube)
            self._schema_cache[schema.name] = schema
            rows.append(
                {
                    "cube": schema.name,
                    "topic_es": schema.topic_es,
                    "table_es": schema.table_es,
                    "topic_en": schema.topic_en,
                    "table_en": schema.table_en,
                    "source_name": schema.source_name,
                    "levels": ", ".join(sorted(schema.levels.keys())),
                    "measures": ", ".join(schema.measures),
                }
            )
        return pd.DataFrame(rows).sort_values("cube").reset_index(drop=True)

    def search_cubes(self, query: str, refresh: bool = False) -> pd.DataFrame:
        """Filter cubes matching `query` across name, topic, table, or source (ES/EN)."""
        df = self.list_cubes(refresh=refresh)
        needle = _strip_accents(query.strip())
        if not needle:
            return df
        mask = df.apply(
            lambda r: needle
            in _strip_accents(
                f"{r['cube']} {r['topic_es']} {r['table_es']} {r['topic_en']} {r['table_en']} {r['source_name']}"
            ),
            axis=1,
        )
        return df[mask].reset_index(drop=True)

    def describe_cube(self, cube: str, refresh: bool = False) -> CubeSchema:
        """Return CubeSchema for `cube`, querying `/api/cubes/{cube}` if needed."""
        if cube not in self._schema_cache or refresh:
            payload = self._get_json(f"cubes/{cube}")
            self._schema_cache[cube] = CubeSchema.from_api_dict(payload)
        return self._schema_cache[cube]

    def members(self, cube: str, level: str, locale: str = "es") -> pd.DataFrame:
        """List valid member IDs and labels for a given cube level."""
        payload = self._get_json(
            "members",
            params={"cube": cube, "level": level, "locale": locale},
        )
        return pd.DataFrame(payload.get("data", []))

    def query(
        self,
        cube: str,
        drilldowns: list[str] | tuple[str, ...],
        measures: list[str] | tuple[str, ...],
        cuts: dict[str, Any] | None = None,
        locale: str = "es",
        parents: bool = False,
        sparse: bool = True,
        limit: int | None = None,
        validate: bool = True,
    ) -> QueryResult:
        """Query `/api/data.jsonrecords` for any Data Mexico cube with optional schema validation."""
        dd_list = [str(d).strip() for d in drilldowns if str(d).strip()]
        m_list = [str(m).strip() for m in measures if str(m).strip()]

        schema: CubeSchema | None = None
        if validate:
            schema = self.describe_cube(cube)
            schema.validate_query(dd_list, m_list, cuts)

        params: dict[str, str] = {
            "cube": cube,
            "drilldowns": ",".join(dd_list),
            "measures": ",".join(m_list),
            "locale": locale,
        }
        if parents:
            params["parents"] = "true"
        if not sparse:
            params["sparse"] = "false"
        if limit is not None:
            params["limit"] = str(int(limit))
        if cuts:
            for k, v in cuts.items():
                if isinstance(v, (list, tuple, set)):
                    params[str(k)] = ",".join(str(x) for x in v)
                else:
                    params[str(k)] = str(v)

        payload = self._get_json("data.jsonrecords", params=params)
        records = payload.get("data", [])
        if not records:
            raise ValueError(f"Data Mexico returned 0 records for cube='{cube}' with params={params}")

        return QueryResult(
            cube=cube,
            params=params,
            df=pd.DataFrame(records),
            source="api_live",
            fetched_at_utc=datetime.now(timezone.utc).isoformat(),
            source_name=schema.source_name if schema else "",
            source_link=schema.source_link if schema else "",
        )
