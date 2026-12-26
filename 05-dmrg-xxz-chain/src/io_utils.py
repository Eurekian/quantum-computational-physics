# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""确定性 IO：参数戳、JSON/Markdown 写出、浮点格式化。

约定（standard conventions）：一切输出确定可复现——不含时间戳、键排序、
紧凑分隔符、禁 NaN/Inf、统一换行结尾；重跑同输入必须逐字节一致。
"""

from __future__ import annotations

import json
import os

import numpy as np

from .params import ModelParams


def stamp(params: ModelParams, chi: int | None = None, tag: str = "") -> dict:
    """参数戳：params.stamp() 加上 chi 与 tag 两键（不含任何时间信息）。

    返回键集合恰为 {"N","J1","J2","delta","pbc","chi","tag"}；会先调用
    params.validate()（参数非法直接 raise ValueError）。
    """
    if not isinstance(params, ModelParams):
        raise TypeError(
            f"params 必须为 ModelParams，得到 {type(params).__name__}"
        )
    params.validate()
    d = dict(params.stamp())
    d["chi"] = chi
    d["tag"] = tag
    return d


def fmt_e(x: float) -> str:
    """浮点数的统一格式化："%.12e"（如 -3.374920000000e+00）。"""
    return "%.12e" % float(x)


def _cell(value) -> str:
    """Markdown 表格单元格：浮点用 fmt_e，其余用 str()（确定性）。"""
    if isinstance(value, (float, np.floating)):
        return fmt_e(value)
    return str(value)


def _np_default(obj):
    """json.dumps 的 default 钩子：numpy 标量转 Python 标量，其余报错。"""
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"不可 JSON 序列化的类型: {type(obj).__name__}")


def _write_text(path, text: str) -> None:
    """以 UTF-8、\\n 换行写出文本；父目录不存在则创建。"""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_json(path, data) -> None:
    """把 data 确定性写成 JSON：键排序、紧凑分隔符、禁 NaN/Inf、结尾换行。"""
    text = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=True,
        default=_np_default,
    )
    _write_text(path, text + "\n")


def write_md_table(path, header: list, rows: list) -> None:
    """把表格写成 Markdown（| a | b | 形式；浮点单元格用 fmt_e；结尾换行）。

    header 为字符串列表；rows 为行列表（每行为与 header 等长的单元格列表）。
    """
    lines = [
        "| " + " | ".join(str(h) for h in header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(c) for c in row) + " |")
    _write_text(path, "\n".join(lines) + "\n")
