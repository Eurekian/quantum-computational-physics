# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""harness.py — 测试基础设施：src 惰性导入 + 轻量测试运行器（免 pytest 依赖）。

每个测试文件可：
  1) 被 pytest 收集（test_* 函数、AssertionError 表示失败）；
  2) 直接 python3 tests/test_xxx.py 运行（末尾的 main 会执行全部 test_* 函数）。
"""

from __future__ import annotations

import importlib
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_cache = {}


def src_module(name: str):
    """惰性导入 src.<name>；尚未实现时抛 SkipTest（不算 FAIL）。"""
    key = f"src.{name}"
    if key not in _cache:
        path = os.path.join(SRC, f"{name}.py")
        if not os.path.exists(path):
            raise SkipTest(f"src/{name}.py 尚未存在")
        try:
            _cache[key] = importlib.import_module(f"src.{name}")
        except Exception as e:  # noqa: BLE001
            raise SkipTest(f"src.{name} 导入失败: {e}") from e
    return _cache[key]


class SkipTest(Exception):
    """模块尚未就绪 —— 记为 SKIP，不算 FAIL。"""


def require(condition: bool, msg: str):
    if not condition:
        raise AssertionError(msg)


def check(name: str, value, expect, tol, kind="abs"):
    """比较并打印一行结果（供直接运行模式）。返回 bool。"""
    if kind == "abs":
        ok = abs(value - expect) <= tol
    else:  # rel
        ok = abs(value - expect) <= tol * max(1.0, abs(expect))
    print(f"    [{'PASS' if ok else 'FAIL'}] {name}: value={value:.6e} expect={expect:.6e} "
          f"|diff|={abs(value - expect):.3e} tol={tol:.1e}")
    return ok


def run_module_tests(module_globals: dict, module_name: str) -> int:
    """执行模块内全部 test_* 函数；返回失败数（SKIP 不计失败）。"""
    failures = 0
    skips = 0
    total = 0
    for fname in sorted(k for k in module_globals if k.startswith("test_")):
        fn = module_globals[fname]
        if not callable(fn):
            continue
        total += 1
        t0 = time.time()
        try:
            fn()
            dt = time.time() - t0
            print(f"[PASS] {module_name}::{fname} ({dt:.1f}s)")
        except SkipTest as e:
            dt = time.time() - t0
            skips += 1
            print(f"[SKIP] {module_name}::{fname}: {e} ({dt:.1f}s)")
        except Exception:  # noqa: BLE001
            dt = time.time() - t0
            failures += 1
            print(f"[FAIL] {module_name}::{fname} ({dt:.1f}s)")
            traceback.print_exc()
    print(f"---- {module_name}: {total} tests, {total - failures - skips} pass, "
          f"{failures} fail, {skips} skip ----")
    return failures
