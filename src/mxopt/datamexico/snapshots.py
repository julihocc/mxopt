"""Reproducible snapshot loading, Hugging Face/HTTPS fallback, and geo completeness audit."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from mxopt.datamexico.client import DataMexicoClient


@dataclass(frozen=True)
class SnapshotSpec:
    """Declarative specification of a Data Mexico dataset snapshot."""

    cube: str
    drilldowns: tuple[str, ...]
    measures: tuple[str, ...]
    filename: str
    cuts: dict[str, Any] | None = None
    locale: str = "es"
    hf_repo_id: str | None = None
    remote_url: str | None = None


def sha256_file(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a local file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_sha256(path: Path, expected_sha256: str | None) -> None:
    """Validate file SHA-256 digest if an expected checksum is provided."""
    if expected_sha256:
        actual = sha256_file(path)
        if actual.lower() != expected_sha256.lower():
            raise ValueError(f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}")


def _read_table(path: Path) -> pd.DataFrame:
    """Read CSV or Parquet snapshot into a DataFrame."""
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, encoding="utf-8")


def _write_table(df: pd.DataFrame, path: Path) -> None:
    """Write DataFrame to CSV or Parquet based on extension."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False, encoding="utf-8")


def load_or_fetch(
    client: DataMexicoClient,
    cube: str,
    drilldowns: list[str] | tuple[str, ...],
    measures: list[str] | tuple[str, ...],
    snapshot_path: Path | str,
    cuts: dict[str, Any] | None = None,
    locale: str = "es",
    prefer_live: bool = True,
    remote_url: str | None = None,
    hf_repo_id: str | None = None,
    hf_filename: str | None = None,
    expected_sha256: str | None = None,
    validate: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Load data using cascade: live Data Mexico API -> local snapshot -> Hugging Face / HTTPS."""
    target = Path(snapshot_path)
    live_exc: Exception | None = None

    if prefer_live:
        try:
            res = client.query(
                cube=cube,
                drilldowns=drilldowns,
                measures=measures,
                cuts=cuts,
                locale=locale,
                validate=validate,
            )
            _write_table(res.df, target)
            return res.df, "api_live"
        except Exception as exc:
            live_exc = exc

    if target.exists():
        _verify_sha256(target, expected_sha256)
        return _read_table(target), (
            f"local_snapshot ({type(live_exc).__name__})" if live_exc else "local_snapshot"
        )

    if hf_repo_id:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = Path(
                hf_hub_download(
                    repo_id=hf_repo_id,
                    filename=hf_filename or target.name,
                    repo_type="dataset",
                )
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(downloaded.read_bytes())
            _verify_sha256(target, expected_sha256)
            return _read_table(target), "huggingface_hub"
        except Exception as exc:
            live_exc = exc

    if remote_url:
        resp = requests.get(remote_url, timeout=60)
        resp.raise_for_status()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(resp.content)
        _verify_sha256(target, expected_sha256)
        return _read_table(target), "remote_https"

    if live_exc is not None:
        raise RuntimeError(f"Failed to load '{target.name}' from live API, local path, or remote.") from live_exc
    raise FileNotFoundError(f"Snapshot not found and no remote configured: {target}")


def audit_geo_completeness(
    df: pd.DataFrame,
    geo_col: str,
    value_col: str,
    unknown_codes: tuple[int | str, ...] = (9999,),
    valid_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Summarize geographic completeness and residual unallocated share (e.g. code 9999)."""
    codes = df[geo_col]
    unknown_mask = codes.isin(list(unknown_codes))
    if valid_range is not None:
        valid_mask = codes.astype(int).between(valid_range[0], valid_range[1]) & (~unknown_mask)
    else:
        valid_mask = ~unknown_mask

    total_val = float(df[value_col].sum())
    unknown_val = float(df.loc[unknown_mask, value_col].sum())
    pct_unknown = round(100.0 * unknown_val / total_val, 4) if total_val > 0 else 0.0
    return {
        "total_rows": int(len(df)),
        "valid_rows": int(valid_mask.sum()),
        "unknown_rows": int(unknown_mask.sum()),
        "unique_valid_geo": int(df.loc[valid_mask, geo_col].nunique()),
        "total_value": round(total_val, 4),
        "unknown_value": round(unknown_val, 4),
        "unknown_share_pct": pct_unknown,
    }


def write_dataset_manifest(
    files: list[Path | str],
    output_path: Path | str,
    dataset_id: str,
    version: str,
    remote_info: dict[str, Any] | None = None,
    base_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Create a reproducible SHA-256 manifest with portable relative paths."""
    base_resolved = Path(base_dir).resolve() if base_dir is not None else None
    entries: list[dict[str, Any]] = []
    for f in files:
        p = Path(f)
        if base_resolved is not None:
            rel_path = p.resolve().relative_to(base_resolved).as_posix()
        else:
            rel_path = p.name
        entries.append(
            {
                "path": rel_path,
                "bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            }
        )
    payload = {
        "dataset_id": dataset_id,
        "version": version,
        "remote": remote_info or {},
        "files": entries,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def sync_dataset_manifest(
    manifest_path: Path | str,
    target_dir: Path | str | None = None,
    verify_sha256: bool = True,
    force: bool = False,
) -> dict[str, str]:
    """Hydrate missing or mismatched dataset files from Hugging Face Datasets using a SHA-256 manifest."""
    m_path = Path(manifest_path).resolve()
    payload = json.loads(m_path.read_text(encoding="utf-8"))
    dest_root = Path(target_dir).resolve() if target_dir is not None else m_path.parent
    remote = payload.get("remote") or {}
    repo_id = remote.get("repo_id") or payload.get("dataset_id")

    statuses: dict[str, str] = {}
    for entry in payload.get("files", []):
        raw_path = entry["path"]
        rel_path = Path(raw_path).name if Path(raw_path).is_absolute() else raw_path
        dest = dest_root / rel_path
        expected = entry.get("sha256")

        if dest.exists() and not force:
            if not verify_sha256 or not expected:
                statuses[rel_path] = "local_verified"
                continue
            if sha256_file(dest).lower() == expected.lower():
                statuses[rel_path] = "local_verified"
                continue

        if not repo_id:
            raise ValueError(f"Cannot download '{rel_path}': missing remote.repo_id in {m_path}")

        from huggingface_hub import hf_hub_download

        downloaded = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=rel_path,
                repo_type="dataset",
                force_download=force,
            )
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(downloaded.read_bytes())
        if verify_sha256:
            _verify_sha256(dest, expected)
        statuses[rel_path] = "huggingface_hub"

    return statuses
