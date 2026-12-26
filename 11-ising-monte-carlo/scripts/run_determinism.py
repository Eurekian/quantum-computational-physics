# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Rerun production twice in temporary directories and audit the bytes.

Use --archive to compare against a different verified results directory.
Never rewrites the input archive or its historical determinism.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import production as P

TABLES = ("summary.json", "summary.csv", "chains.csv", "manifest.json")


def copy_archive(source, destination, *, include_tables=False, check_metrics=True):
    """Copy only known artifacts; verify the raw data before and after copying."""
    source = Path(source)
    _, records = P.checked_archive(results_dir=source, raw_dir=source / "raw", check_metrics=check_metrics)
    if not records:
        raise P.ArchiveError(f"No committed production chains in {source}")
    destination.mkdir()
    shutil.copytree(source / "raw", destination / "raw")
    for name in (TABLES if include_tables else ("manifest.json",)):
        infile = source / name
        if infile.is_symlink() or not infile.is_file():
            raise P.ArchiveError(f"Missing or unsafe archive artifact: {infile}")
        shutil.copyfile(infile, destination / name)
    return P.checked_archive(results_dir=destination, check_metrics=check_metrics)


def compare_records(expected, actual):
    return {"missing": sorted(expected.keys() - actual.keys()),
            "extra": sorted(actual.keys() - expected.keys()),
            "mismatch": sorted(n for n in expected.keys() & actual.keys() if expected[n] != actual[n])}


def compare_tables(a, b):
    return {name: P.file_record(a / name) == P.file_record(b / name) for name in TABLES}


def only_npy(records):
    return {k: v for k, v in records.items() if k.endswith(".npy")}


def audit(archive, *, workers=8, densify=True):
    with TemporaryDirectory(prefix="ising-rerun-") as td:
        root = Path(td)
        _, historical = copy_archive(archive, root / "archive")
        # Non-dense reruns intentionally exclude the dense archive's extra data.
        planned = {p.name for task in P.build_tasks(extra_tc=True, densify=densify)
                   for p in P._paths(*task[:3])}
        expected = only_npy({k: v for k, v in historical.items() if k in planned}) if not densify else only_npy(historical)
        a, b = root / "rerun-a", root / "rerun-b"
        for directory in (a, b):
            P.run_grid(workers=workers, extra_tc=True, densify=densify, results_dir=directory)
        _, one = P.checked_archive(results_dir=a)
        _, two = P.checked_archive(results_dir=b)
        raw = compare_records(one, two)
        archived = compare_records(expected, only_npy(one))
        tables = compare_tables(a, b)
        return {"pass": not any(raw.values()) and not any(archived.values()) and all(tables.values()),
                "n_files": len(one), "fresh_rerun_raw_comparison": raw,
                "archived_npy_comparison": archived, "tables_identical": tables}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(P.RESULTS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-densify", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        out = audit(args.archive, workers=args.workers, densify=not args.no_densify)
    except (OSError, P.ArchiveError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(out, sort_keys=True, indent=1))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
