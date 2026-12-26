# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""SHA-256 snapshot/compare for deterministic data files."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


MAIN_FILES = frozenset({
    "checks.json", "comparison_table.csv", "ed_reference.json",
    "main_results.json", "mutants.json", "ratio_verification.json",
})
FULL_FILES = MAIN_FILES | {
    "optional_2d_sign.json", "optional_attractive.json", "optional_fake_sign.json",
    "optional_fast_update.json", "optional_summary.json", "optional_trotter.json",
}
ARTIFACTS = {"main": MAIN_FILES, "full": FULL_FILES}


def result_files(results_dir: Path, mode: str, *, allow_missing: bool = False) -> dict[str, Path]:
    """Require the exact mode manifest (subdirectories/symlinks are not results)."""
    expected = ARTIFACTS[mode]
    entries = {p.name: p for p in results_dir.iterdir()} if results_dir.exists() else {}
    missing = sorted(expected - entries.keys()) if not allow_missing else []
    unexpected = sorted(entries.keys() - expected)
    invalid = sorted(name for name, p in entries.items() if p.is_symlink() or not p.is_file())
    if results_dir.is_symlink() or missing or unexpected or invalid:
        raise ValueError(f"{results_dir}: invalid {mode} result set; "
                         f"missing={missing}, unexpected={unexpected}, invalid={invalid}")
    return entries


def snapshot(results_dir: Path, out_path: Path, *, mode: str = "full") -> dict:
    results_dir = Path(results_dir)
    files = result_files(results_dir, mode)
    hashes = {name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in sorted(files.items())}
    payload = {
        "results_dir": str(results_dir),
        "n_files": len(hashes),
        "hashes": hashes,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    return payload


def _load_hashes(path: Path, mode: str) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    hashes = payload["hashes"]
    if (not isinstance(hashes, dict) or hashes.keys() != ARTIFACTS[mode]
            or payload["n_files"] != len(hashes)
            or any(not isinstance(h, str) or len(h) != 64
                   or any(c not in "0123456789abcdef" for c in h) for h in hashes.values())):
        raise ValueError(f"{path}: invalid {mode} hash manifest")
    return hashes


def compare(h1_path: Path, h2_path: Path, *, mode: str = "full") -> bool:
    ha, hb = (_load_hashes(path, mode) for path in (h1_path, h2_path))
    keys = sorted(set(ha) | set(hb))
    diffs = []
    for k in keys:
        if ha.get(k) != hb.get(k):
            diffs.append({"file": k, "pass1": ha.get(k), "pass2": hb.get(k)})
    ok = len(diffs) == 0
    print(f"determinism: {len(keys)} files compared; identical={ok}; differences={len(diffs)}")
    for d in diffs:
        print("  DIFF", d)
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("snapshot")
    s1.add_argument("results_dir")
    s1.add_argument("out_path")
    s2 = sub.add_parser("compare")
    s2.add_argument("h1")
    s2.add_argument("h2")
    for command in (s1, s2):
        command.add_argument("--mode", choices=ARTIFACTS, default="full")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "snapshot":
            payload = snapshot(Path(args.results_dir), Path(args.out_path), mode=args.mode)
            print(f"snapshot: {payload['n_files']} files -> {args.out_path}")
            return 0
        return 0 if compare(Path(args.h1), Path(args.h2), mode=args.mode) else 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"determinism: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
