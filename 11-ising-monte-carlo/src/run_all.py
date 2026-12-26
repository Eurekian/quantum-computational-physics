# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Validation, resumable production, analysis, figures and tables CLI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from . import production


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--validation", action="store_true")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-densify", action="store_true")
    args = ap.parse_args(argv)
    if not (args.full or args.validation or args.figures):
        ap.error("choose --full, --validation or --figures")
    if args.workers < 1:
        ap.error("--workers must be positive")

    t0 = time.monotonic()
    from scripts import run_validation

    try:
        if args.full or args.validation:
            if run_validation.main(defer_c5=args.full) != 0:
                return 1

        if args.full:
            production.run_grid(workers=args.workers, extra_tc=True, densify=not args.no_densify)
            if run_validation.finish_c5() != 0:
                return 1

        if args.full or args.figures:
            if not (args.full or args.validation):
                # Figures-only reuses numerical checks but never bypasses a
                # recorded hard failure. Recompute the archive diagnostic.
                with (Path(production.RESULTS) / "validation.json").open() as f:
                    saved = json.load(f)
                failed = run_validation.hard_failures(saved)
                if failed:
                    print("Missing or failed validation checks:", ", ".join(failed), file=sys.stderr)
                    return 1
                if run_validation.write_c5(saved) != 0 or not run_validation.write_m3()["pass"]:
                    return 1
            from . import analysis, plots

            an = analysis.compute_all()
            if not an["accuracy_L8"]["pass"]:
                print("L=8 accuracy FAIL (hard gate; see results/analysis.json)", file=sys.stderr)
                return 1
            checks = plots.make_all()
            failed = [c["figure"] for c in checks if not c["pass"]]
            print("figures:", len(checks), "with overlap/clipping issues:", len(failed))
            if failed:
                print("Figure gate FAIL:", ", ".join(failed), file=sys.stderr)
                return 1
            from scripts.make_tables import main as make_tables

            make_tables()
    except production.ArchiveError as exc:
        print(exc, file=sys.stderr)
        return 1

    print("done in %.1fs" % (time.monotonic() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
