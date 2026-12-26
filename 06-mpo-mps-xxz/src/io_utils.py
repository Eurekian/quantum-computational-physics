# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""带参数戳的结果写出与复现性工具（C-Q/V2）。

JSON 键排序+缩进2（逐字节可复现，不含时间戳）；MD 人读表；SHA256 manifest。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

__all__ = ["stamp", "write_result", "sha256_manifest", "np_to_list"]

_ROOT = Path(__file__).resolve().parents[1]


def stamp(**params) -> dict:
    """参数戳（所有结果文件必带）。"""
    base = {"code_version": "hw06-v1.0", "model": "J1-J2 XXZ, OBC (unless pbc)"}
    base.update({k: (int(v) if isinstance(v, (bool, np.bool_)) or isinstance(v, (int, np.integer)) else
                     float(v) if isinstance(v, (float, np.floating)) else v)
                 for k, v in params.items()})
    return base


def np_to_list(obj):
    """递归把 numpy 类型转成原生类型（json 可序列化）。"""
    if isinstance(obj, dict):
        return {str(k): np_to_list(v) for k, v in sorted(obj.items(), key=lambda x: str(x[0]))}
    if isinstance(obj, (list, tuple)):
        return [np_to_list(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return np_to_list(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, complex):
        return {"re": obj.real, "imag": obj.imag}
    return obj


def write_result(name: str, payload: dict, md_text: str | None = None) -> Path:
    """写 results/{name}.json（排序键）与可选 .md。返回 json 路径。"""
    out_dir = _ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    jp = out_dir / f"{name}.json"
    jp.write_text(json.dumps(np_to_list(payload), indent=2, ensure_ascii=False,
                             sort_keys=True) + "\n", encoding="utf-8")
    if md_text is not None:
        (out_dir / f"{name}.md").write_text(md_text, encoding="utf-8")
    return jp


def sha256_manifest(paths, out_path: Path) -> str:
    """对一组文件生成 manifest（路径排序 + sha256），用于确定性复现校验。"""
    lines = []
    for p in sorted(paths, key=lambda x: str(x)):
        h = hashlib.sha256(Path(p).read_bytes()).hexdigest()
        lines.append(f"{h}  {Path(p).name}")
    text = "\n".join(lines) + "\n"
    Path(out_path).write_text(text, encoding="utf-8")
    return text
