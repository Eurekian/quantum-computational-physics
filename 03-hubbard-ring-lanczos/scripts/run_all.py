#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""主入口：一次跑通全部 8 项计算、基准校验与出图流程。

用法（在仓库根目录）：
    python3 scripts/run_all.py

输出：
    results/*.json     每个条目的数值结果 + 校检清单（results/checks.json）
    figures/*.png      fig_dos_U4 / fig_benchmark_U0 / fig_mott / fig_convergence
    控制台完整校检清单与 PASS/FAIL 汇总；任何 FAIL 以非零退出码结束。
"""

import os
import sys
import time

# 让 src/ 既可被包式导入（from src.x import y），也可直接导入
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

import matplotlib
matplotlib.use("Agg")  # 无显示环境必须用 Agg 后端

import numpy as np

from src.config import HubbardParameters, RESULTS_DIR, FIGURES_DIR, SEED
from src.checks import CheckRegistry
from src.experiments import (run_item1, run_item2, run_item3, run_item4,
                             run_item5, run_item6, run_item7, run_item8, save_json)


def main() -> int:
    t_start = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("=" * 72)
    print("Hubbard 环上的 Lanczos 方法与单粒子谱函数")
    print(f"主计算参数: N=8, t=1.0, U=4.0, eta=0.11（半满 (4,4) 块）; "
          f"随机种子 = {SEED}")
    print("=" * 72)

    registry = CheckRegistry()
    results = {}

    items = [
        ("1 分块与基态", lambda: run_item1(main_params(), registry)),
        ("2 Lanczos 三对角化", lambda: run_item2(main_params(), registry)),
        ("3 连分数", lambda: run_item3(main_params(), registry)),
        ("4 总态密度 U=4", lambda: run_item4(main_params(), registry)),
        ("5 U=0 解析基准", lambda: run_item5(main_params(), registry)),
        ("6 简并陷阱(选)", lambda: run_item6(main_params(), registry)),
        ("7 Mott 转变(选)", lambda: run_item7(main_params(), registry)),
        ("8 Krylov 收敛性(选)", lambda: run_item8(main_params(), registry)),
    ]
    for name, fn in items:
        t0 = time.time()
        print(f"\n>>> 条目 {name} ...", flush=True)
        results[name] = fn()
        print(f"    完成，用时 {time.time() - t0:.1f} s", flush=True)

    save_json("summary.json", {
        "wall_time_s": time.time() - t_start,
        "seed": SEED,
        "items": {k: v for k, v in results.items()},
        "checks": registry.to_dict(),
    })
    registry.print_report()
    print(f"\n总用时 {time.time() - t_start:.1f} s；结果在 {RESULTS_DIR}，图在 {FIGURES_DIR}")
    if registry.n_fail > 0:
        print(f"FAILED: {registry.n_fail} 条校检未通过 -> 退出码 1")
        return 1
    print("ALL CHECKS PASSED")
    return 0


def main_params() -> HubbardParameters:
    return HubbardParameters(N=8, t=1.0, U=4.0, eta=0.11)


if __name__ == "__main__":
    sys.exit(main())
