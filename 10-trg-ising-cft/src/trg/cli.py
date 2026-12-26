# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""一键入口：python -m trg.cli --out results [--stages all|small|fe|cft|naive|optional]"""
from __future__ import annotations
import argparse
import json
import os
import time
import tracemalloc

from . import runs


def main(argv=None):
    p = argparse.ArgumentParser(description="TRG algorithm step-click pipeline")
    p.add_argument("--out", default="results", help="output directory")
    p.add_argument("--stages", default="all",
                   help="comma list of: small,fe,cft,naive,optional,plots or all")
    args = p.parse_args(argv)
    stages = set(args.stages.split(","))
    if "all" in stages:
        stages = {"small", "fe", "cft", "naive", "optional", "plots"}
    os.makedirs(args.out, exist_ok=True)
    manifest = {}
    t0 = time.time()
    tracemalloc.start()

    def stamp_manifest(name, payload):
        manifest[name] = payload
        peak = tracemalloc.get_traced_memory()[1] / 2**20
        manifest[name]["_elapsed_s"] = round(time.time() - t0, 2)
        manifest[name]["_peak_mem_mb"] = round(peak, 1)

    if "small" in stages:
        stamp_manifest("small_lattice", runs.run_small_lattice(args.out))
    if "fe" in stages:
        stamp_manifest("free_energy", runs.run_free_energy(args.out))
    if "cft" in stages:
        stamp_manifest("cft", runs.run_cft(args.out))
    if "naive" in stages:
        stamp_manifest("naive_vs_degenerate", runs.run_naive_vs_degenerate(args.out))
    if "optional" in stages:
        stamp_manifest("optional1", runs.run_optional_offcritical(args.out))
        stamp_manifest("optional2", runs.run_optional_scaling(args.out))
    if "plots" in stages:
        from .plots import make_all_plots
        stamp_manifest("plots", make_all_plots(args.out))

    with open(os.path.join(args.out, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, default=str)
    print(json.dumps(manifest, indent=1, default=str))
    return manifest


if __name__ == "__main__":
    main()
