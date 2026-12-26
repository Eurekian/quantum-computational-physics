# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""零依赖测试运行器：收集 test_*.py 中 test_* 函数，顺序执行并汇总。"""
from __future__ import annotations

import importlib
import sys
import time
import traceback

MODULES = [
    "test_m1",
    "test_m2",
    "test_m3",
    "test_m4",
    "test_m5",
]


def main(modules: list[str] | None = None) -> int:
    mods = modules or MODULES
    n_pass = n_fail = 0
    failures = []
    for mod in mods:
        m = importlib.import_module(mod)
        names = [n for n in dir(m) if n.startswith("test_")]
        for name in sorted(names):
            fn = getattr(m, name)
            t0 = time.perf_counter()
            try:
                fn()
                dt = time.perf_counter() - t0
                n_pass += 1
                print(f"[PASS] {mod}.{name}  ({dt:.3f}s)")
            except Exception:
                n_fail += 1
                print(f"[FAIL] {mod}.{name}")
                traceback.print_exc()
                failures.append(f"{mod}.{name}")
    print(f"\n===== {n_pass} passed, {n_fail} failed =====")
    if failures:
        print("failed:", ", ".join(failures))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or None))
