"""Universal Data Mexico Tesseract client, reproducible snapshots, and optimization adapters."""

from mxopt.datamexico.adapters import to_indexed_parameter, to_matrix
from mxopt.datamexico.client import CubeSchema, DataMexicoClient, QueryResult
from mxopt.datamexico.snapshots import (
    SnapshotSpec,
    audit_geo_completeness,
    load_or_fetch,
    sha256_file,
    sync_dataset_manifest,
    write_dataset_manifest,
)

__all__ = [
    "CubeSchema",
    "DataMexicoClient",
    "QueryResult",
    "SnapshotSpec",
    "audit_geo_completeness",
    "load_or_fetch",
    "sha256_file",
    "sync_dataset_manifest",
    "to_indexed_parameter",
    "to_matrix",
    "write_dataset_manifest",
]
