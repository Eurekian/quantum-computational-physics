#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""重算拓展实验 1 的 ξ(g)：规范不变的关联函数拟合（替代原先的本征值比法）。
同时记录各 g 的 σx 关联函数，供图 5 使用。
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, "src")
from itebd import anneal  # noqa
from itebd.model import SIGMA_X, SIGMA_Z, local_h  # noqa
from itebd.observables import correlation_length, observables_all  # noqa

GS = [0.30, 0.35, 0.40, 0.428, 0.45, 0.48, 0.50]
rows, curves = [], {}
for g in GS:
    res = anneal(g, Ds=6, seed=0, max_iter=20000)
    h8 = local_h(g)
    o = observables_all(res.state, h8)
    cx = correlation_length(res.state, SIGMA_X, rmax=40)
    cz = correlation_length(res.state, SIGMA_Z, rmax=40)
    rows.append({
        "g": g, "E": o["energy"], "sx": float(np.mean(o["sigmax"])),
        "S": float(np.mean(o["entropy"])),
        "xi_x": cx["xi"], "xi_x_maxabsC": cx["max_abs_C"], "xi_x_fitpts": cx["fit_r"],
        "xi_z": cz["xi"],
        "schmidt0": np.asarray(o["schmidt"][0]).tolist(),
    })
    curves[f"{g}"] = {"r": list(range(1, 41)), "Cx": cx["C"]}
    print(f"g={g}: E={o['energy']:.9f} sx={np.mean(o['sigmax']):.6f} S={np.mean(o['entropy']):.3e} "
          f"xi_x={cx['xi']} (max|C|={cx['max_abs_C']:.2e}, pts={cx['fit_r']}) xi_z={cz['xi']}",
          flush=True)

out = {"rows": rows, "curves": curves,
       "method": "C(r)=<sx_0 sx_r>-<sx>^2 via transfer matrices, fit |C|~exp(-r/xi); "
                 "gauge-invariant (no canonical-form assumption)"}
(ROOT / "results" / "summary_xi.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
print("DONE -> results/summary_xi.json")
