# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""run_all_tests.py — 汇总运行全部独立测试，输出 PASS/FAIL 表。

用法：
  python3 tests/run_all_tests.py            # 快速集（默认，不含标记为 slow 的测试）
  python3 tests/run_all_tests.py --all      # 含慢速测试（Mott 系列等）
  python3 tests/run_all_tests.py test_basis test_lanczos   # 只跑指定模块
退出码：0 = 全部通过；1 = 存在 FAIL。
"""

from __future__ import annotations

import importlib
import io
import os
import sys
import time
import traceback
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

ALL_MODULES = [
    "test_basis",
    "test_hamiltonian",
    "test_lanczos",
    "test_green_function",
    "test_spectra",
    "test_adversarial",
]


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run_all = "--all" in sys.argv
    modules = args if args else ALL_MODULES
    from harness import SkipTest

    rows = []  # (name, status, dt, detail)
    t_all = time.time()
    for name in modules:
        try:
            mod = importlib.import_module(name)
        except Exception:  # noqa: BLE001
            rows.append((name, "IMPORT-FAIL", 0.0, traceback.format_exc()))
            continue
        fns = sorted(k for k in vars(mod) if k.startswith("test_") and callable(getattr(mod, k)))
        counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
        for fn_name in fns:
            fn = getattr(mod, fn_name)
            if getattr(fn, "slow", False) and not run_all:
                rows.append((f"{name}::{fn_name}", "SKIP", 0.0, "slow（用 --all 启用）"))
                counts["SKIP"] += 1
                continue
            t0 = time.time()
            buf = io.StringIO()
            try:
                with redirect_stdout(buf):
                    fn()
                status = "PASS"
            except SkipTest as e:
                status = "SKIP"
                buf.write(f"SKIP: {e}")
            except Exception:  # noqa: BLE001
                status = "FAIL"
                buf.write(traceback.format_exc())
            counts[status] += 1
            rows.append((f"{name}::{fn_name}", status, time.time() - t0, buf.getvalue()))
        print(f"==== {name}: {counts['PASS']} pass / {counts['FAIL']} fail / {counts['SKIP']} skip ====")

    print()
    print("=" * 80)
    print(f"{'测试':<56} {'结果':<10} {'耗时':>7}")
    print("=" * 80)
    n_fail = sum(1 for r in rows if r[1] == "FAIL")
    for name, status, dt, detail in rows:
        print(f"{name:<56} {status:<10} {dt:>6.1f}s")
        if status == "FAIL":
            print("      -------- 失败详情（末尾） --------")
            tail = "\n".join(detail.strip().splitlines()[-10:])
            for line in tail.splitlines():
                print("      " + line)
    print("=" * 80)
    print(f"总计: {'FAIL' if n_fail else 'PASS'}  (失败 {n_fail} 条, 共 {len(rows)} 条)  "
          f"总耗时 {time.time() - t_all:.1f}s")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
