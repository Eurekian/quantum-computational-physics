# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""校检登记器：每条校检记录「校检什么、针对哪类错误、期望、实测、结论」。

用法：
    reg = CheckRegistry()
    reg.check("A1 dim=4900", "查找表/组合数错", 4900, basis.dim, tol=0.0)
    reg.expect_failure("A3 对抗: 丢 h.c. 后厄米性必须失败", ...)
任何 FAIL 都会让主脚本以非零退出码结束。
"""

from dataclasses import dataclass, field, asdict


@dataclass
class CheckEntry:
    name: str                 # 校检名称
    target_error: str         # 它针对哪一类可能的错误
    expectation: str          # 期望值（可读文本）
    measured: str             # 实测值（可读文本）
    tolerance: str            # 容差
    passed: bool              # 结论
    adversarial: bool = False  # True =「故意改错后该校检必须失败」的自检


class CheckRegistry:
    """收集全部校检并汇总 PASS/FAIL。"""

    def __init__(self):
        self.entries: list = []

    # ---------------------------------------------------------------- #
    def check(self, name: str, target_error: str, expectation,
              measured, tol=None, passed: bool = None) -> bool:
        """登记一条常规校检。expectation/measured 为数值时按 tol 比较。"""
        if passed is None:
            if isinstance(expectation, (int, float)) and isinstance(measured, (int, float)):
                t = tol if tol is not None else 0.0
                passed = abs(float(measured) - float(expectation)) <= t
            else:
                raise ValueError("数值校检必须给 expectation/measured 数值，或显式传 passed")
        self.entries.append(CheckEntry(
            name=name, target_error=target_error,
            expectation=str(expectation), measured=str(measured),
            tolerance=str(tol) if tol is not None else "—", passed=bool(passed)))
        return bool(passed)

    def register_manual(self, name: str, target_error: str, expectation: str,
                        measured: str, passed: bool) -> bool:
        """登记一条布尔型（非数值比较）校检。"""
        self.entries.append(CheckEntry(
            name=name, target_error=target_error, expectation=expectation,
            measured=measured, tolerance="bool", passed=bool(passed), adversarial=False))
        return bool(passed)

    def expect_failure(self, name: str, target_error: str, expectation: str,
                       measured: str, failed_as_expected: bool) -> bool:
        """对抗性校检：故意改错后，某条校检必须失败才算通过。

        failed_as_expected = True 表示「改错后校检确实失败了」（这是我们要的）。
        """
        self.entries.append(CheckEntry(
            name=name, target_error=target_error, expectation=expectation,
            measured=measured, tolerance="bool", passed=bool(failed_as_expected),
            adversarial=True))
        return bool(failed_as_expected)

    # ---------------------------------------------------------------- #
    @property
    def n_pass(self) -> int:
        return sum(1 for e in self.entries if e.passed)

    @property
    def n_fail(self) -> int:
        return sum(1 for e in self.entries if not e.passed)

    def summary_line(self) -> str:
        return f"CHECKS: {self.n_pass} PASS / {self.n_fail} FAIL (total {len(self.entries)})"

    def print_report(self) -> None:
        """控制台打印完整校检清单。"""
        width = 76
        print("=" * width)
        print("校检清单（每条注明：针对哪类错误 / 期望 / 实测 / 结论）")
        print("=" * width)
        for e in self.entries:
            status = "PASS" if e.passed else "FAIL"
            tag = " [对抗]" if e.adversarial else ""
            print(f"[{status}]{tag} {e.name}")
            print(f"    针对错误: {e.target_error}")
            print(f"    期望: {e.expectation}   实测: {e.measured}   容差: {e.tolerance}")
        print("-" * width)
        print(self.summary_line())
        print("=" * width)

    def to_dict(self) -> dict:
        return {
            "summary": {"n_pass": self.n_pass, "n_fail": self.n_fail,
                        "n_total": len(self.entries)},
            "entries": [asdict(e) for e in self.entries],
        }


# 规划表 §2.6 中 moment_checks 的返回类型名（别名，保持签名一致）
CheckReport = CheckRegistry
