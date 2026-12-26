"""Unit tests for portable dataset manifests and Hugging Face synchronization."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from mxopt.datamexico import sha256_file, sync_dataset_manifest, write_dataset_manifest


def test_write_dataset_manifest_uses_relative_paths(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    sub_dir = data_dir / "nested"
    sub_dir.mkdir(parents=True)
    f1 = data_dir / "a.csv"
    f2 = sub_dir / "b.json"
    f1.write_text("x,y\n1,2\n", encoding="utf-8")
    f2.write_text('{"ok": true}\n', encoding="utf-8")

    manifest_path = data_dir / "datasets.json"
    payload = write_dataset_manifest(
        files=[f1, f2],
        output_path=manifest_path,
        dataset_id="julihocc/example",
        version="0.2.0",
        remote_info={"provider": "huggingface_datasets", "repo_id": "julihocc/example", "private": True},
        base_dir=data_dir,
    )

    paths = [entry["path"] for entry in payload["files"]]
    assert paths == ["a.csv", "nested/b.json"]
    for p in paths:
        assert not Path(p).is_absolute()
        assert ":" not in p


def test_sync_dataset_manifest_validates_and_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    remote_cache = tmp_path / "remote_cache"
    remote_cache.mkdir()
    local_dir = tmp_path / "local_data"
    local_dir.mkdir()

    src_ok = remote_cache / "ok.csv"
    src_missing = remote_cache / "missing.csv"
    src_corrupt = remote_cache / "corrupt.csv"
    src_ok.write_text("id,val\n1,10\n", encoding="utf-8")
    src_missing.write_text("id,val\n2,20\n", encoding="utf-8")
    src_corrupt.write_text("id,val\n3,30\n", encoding="utf-8")

    manifest_path = local_dir / "datasets.json"
    write_dataset_manifest(
        files=[src_ok, src_missing, src_corrupt],
        output_path=manifest_path,
        dataset_id="julihocc/example",
        version="0.2.0",
        remote_info={"provider": "huggingface_datasets", "repo_id": "julihocc/example", "private": True},
        base_dir=remote_cache,
    )

    # Local has ok.csv matching and corrupt.csv with wrong content; missing.csv is absent
    (local_dir / "ok.csv").write_bytes(src_ok.read_bytes())
    (local_dir / "corrupt.csv").write_text("tampered", encoding="utf-8")

    calls: list[str] = []

    def fake_hf_hub_download(repo_id: str, filename: str, repo_type: str, force_download: bool = False) -> str:
        assert repo_id == "julihocc/example"
        assert repo_type == "dataset"
        calls.append(filename)
        return str(remote_cache / filename)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = fake_hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    statuses = sync_dataset_manifest(manifest_path, target_dir=local_dir)
    assert statuses == {
        "ok.csv": "local_verified",
        "missing.csv": "huggingface_hub",
        "corrupt.csv": "huggingface_hub",
    }
    assert sorted(calls) == ["corrupt.csv", "missing.csv"]
    assert sha256_file(local_dir / "corrupt.csv") == sha256_file(src_corrupt)


def test_sync_dataset_manifest_raises_on_downloaded_sha_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    remote_cache = tmp_path / "remote_cache"
    remote_cache.mkdir()
    local_dir = tmp_path / "local_data"
    local_dir.mkdir()

    expected_file = remote_cache / "data.csv"
    expected_file.write_text("good\n", encoding="utf-8")
    manifest_path = local_dir / "datasets.json"
    write_dataset_manifest(
        files=[expected_file],
        output_path=manifest_path,
        dataset_id="julihocc/example",
        version="0.2.0",
        remote_info={"provider": "huggingface_datasets", "repo_id": "julihocc/example", "private": True},
        base_dir=remote_cache,
    )

    bad_remote = tmp_path / "bad.csv"
    bad_remote.write_text("bad\n", encoding="utf-8")

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = lambda **kwargs: str(bad_remote)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sync_dataset_manifest(manifest_path, target_dir=local_dir)
