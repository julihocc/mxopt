"""Command-line interface for Data Mexico cube discovery, fetching, and repository auditing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mxopt.audit.repo_audit import audit_repository
from mxopt.datamexico.client import DataMexicoClient
from mxopt.datamexico.snapshots import sync_dataset_manifest


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for mxopt."""
    parser = argparse.ArgumentParser(prog="mxopt", description="mxopt CLI for Data Mexico and optimization audits.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cubes = sub.add_parser("cubes", help="List or search public Data Mexico cubes.")
    p_cubes.add_argument("--search", default="", help="Search filter across cube names, topics, and sources.")

    p_desc = sub.add_parser("describe", help="Show dimensions, levels, and measures of a cube.")
    p_desc.add_argument("cube", help="Exact Data Mexico cube name.")

    p_mem = sub.add_parser("members", help="List members for a cube level.")
    p_mem.add_argument("cube", help="Exact Data Mexico cube name.")
    p_mem.add_argument("--level", required=True, help="Hierarchy level name (e.g. State, Municipality).")
    p_mem.add_argument("--locale", default="es", help="Locale (es or en).")

    p_fetch = sub.add_parser("fetch", help="Query a Data Mexico cube and save CSV + SHA-256 manifest.")
    p_fetch.add_argument("cube", help="Exact Data Mexico cube name.")
    p_fetch.add_argument("--drilldowns", required=True, help="Comma-separated drilldown levels.")
    p_fetch.add_argument("--measures", required=True, help="Comma-separated measures.")
    p_fetch.add_argument("--cut", action="append", default=[], help="Optional filter in LEVEL=VALUE format.")
    p_fetch.add_argument("--locale", default="es", help="Locale (es or en).")
    p_fetch.add_argument("--out", required=True, help="Output CSV file path.")

    p_audit = sub.add_parser("audit", help="Run portable-path and README transparency audit.")
    p_audit.add_argument("root", nargs="?", default=".", help="Repository root directory.")

    p_sync = sub.add_parser("sync", help="Hydrate dataset files from Hugging Face using a SHA-256 manifest.")
    p_sync.add_argument("manifest", help="Path to datasets.json manifest.")
    p_sync.add_argument("--out", default=None, help="Target directory (defaults to manifest parent directory).")
    p_sync.add_argument("--force", action="store_true", help="Force re-download from Hugging Face Datasets.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    client = DataMexicoClient()

    if args.command == "cubes":
        df = client.search_cubes(args.search) if args.search else client.list_cubes()
        print(df[["cube", "topic_es", "source_name"]].to_string(index=False))
        return 0

    if args.command == "describe":
        schema = client.describe_cube(args.cube)
        payload = {
            "cube": schema.name,
            "topic_es": schema.topic_es,
            "table_es": schema.table_es,
            "source_name": schema.source_name,
            "levels": sorted(schema.levels.keys()),
            "measures": schema.measures,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "members":
        df = client.members(args.cube, args.level, locale=args.locale)
        print(df.to_string(index=False))
        return 0

    if args.command == "fetch":
        cuts: dict[str, str] = {}
        for item in args.cut:
            if "=" not in item:
                raise ValueError(f"Invalid --cut '{item}'; expected LEVEL=VALUE.")
            k, v = item.split("=", 1)
            cuts[k.strip()] = v.strip()
        dd = [x.strip() for x in args.drilldowns.split(",") if x.strip()]
        ms = [x.strip() for x in args.measures.split(",") if x.strip()]
        res = client.query(cube=args.cube, drilldowns=dd, measures=ms, cuts=cuts or None, locale=args.locale)
        out = res.save_snapshot(Path(args.out), write_manifest=True)
        print(f"Saved {len(res.df)} rows to {out}")
        return 0

    if args.command == "audit":
        errors = audit_repository(Path(args.root))
        if errors:
            for err in errors:
                print(f"[ERROR] {err}")
            return 1
        print("AUDIT PASSED")
        return 0

    if args.command == "sync":
        statuses = sync_dataset_manifest(
            manifest_path=Path(args.manifest),
            target_dir=Path(args.out) if args.out else None,
            force=args.force,
        )
        print(json.dumps(statuses, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
