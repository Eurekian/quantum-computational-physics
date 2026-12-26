# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""tests/harness.py — 零第三方依赖的轻量测试框架。

无 pytest（实测环境不可用，规划 §4.1 已定）：
- CheckResult 记录五列：校检名 / 期望 / 实测 / 结论 / 针对错误类别；
- summarize 打印汇总表与通过率；
- assert_close 提供「assert + 容差记录」的原子断言（断言失败即抛 AssertionError，
  由 run_all 捕获后仍写入结果表——保证失败条目可见而不是静默中断）。

独立性：本文件不 import src/ 下任何模块。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CheckResult:
    """一条校检的完整记录。

    Attributes:
        name: 校检名（编号 + 简述，如 "B4 自由极限单粒子谱"）。
        expected: 期望值的人可读描述（数值或解析表达式）。
        measured: 实测值的人可读描述（含偏差量级）。
        passed: 结论（True/False）。
        error_class: 针对的错误类别，及「若真错了它会以什么方式失败」。
    """

    name: str
    expected: str
    measured: str
    passed: bool
    error_class: str


def assert_close(
    actual: float,
    expected: float,
    tol: float,
    label: str = "",
) -> float:
    """断言 |actual − expected| ≤ tol，返回绝对偏差（供写入"实测"列）。

    纯 assert 风格：失败抛 AssertionError，不返回布尔。
    """
    dev = abs(actual - expected)
    assert dev <= tol, (
        f"[{label}] |actual − expected| = {dev:.3e} 超出容差 {tol:.3e} "
        f"(actual={actual!r}, expected={expected!r})"
    )
    return dev


def assert_allclose(
    actual,
    expected,
    tol: float,
    label: str = "",
) -> float:
    """向量版 assert_close：返回最大绝对偏差。"""
    import numpy as np

    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape, (
        f"[{label}] 形状不符: {actual.shape} vs {expected.shape}"
    )
    dev = float(np.max(np.abs(actual - expected)))
    assert dev <= tol, (
        f"[{label}] max|Δ| = {dev:.3e} 超出容差 {tol:.3e}"
    )
    return dev


def guard(
    name: str,
    expected: str,
    fn,
    error_class: str,
) -> CheckResult:
    """执行一条校检 fn()：正常返回 measured 字符串 → 通过；抛 AssertionError → 失败。

    fn 约定：内部用 assert_close/assert_allclose 断言，返回人可读的实测描述
    （通常含最大偏差量级）。这样失败条目也进入汇总表而不是中断整个运行器。
    """
    try:
        measured = fn()
        return CheckResult(name, expected, measured, True, error_class)
    except AssertionError as exc:
        return CheckResult(name, expected, f"失败: {exc}", False, error_class)


def summarize(results: list[CheckResult], title: str = "校检汇总") -> int:
    """打印五列表格 + 通过率；返回失败条数（0 = 全过）。"""
    n_pass = sum(r.passed for r in results)
    n_total = len(results)
    print(f"\n=== {title} ===")
    header = f"{'校检名':<34} | {'期望':<30} | {'实测':<34} | {'结论':<4} | 针对错误类别"
    print(header)
    print("-" * len(header))
    for r in results:
        verdict = "通过" if r.passed else "失败"
        print(
            f"{r.name:<34} | {r.expected:<30} | {r.measured:<34} | {verdict:<4} | {r.error_class}"
        )
    print("-" * len(header))
    rate = n_pass / n_total if n_total else 1.0
    print(f"通过 {n_pass}/{n_total}（通过率 {rate:.1%}）")
    return n_total - n_pass
