# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""NCon：文献规则的极简实现（约定见 conventions K 表）。

规则：
1. 每个张量给出自己的指标表（列表，长度=该张量的 ndim）。
2. 正数 1,2,3,... = 要收缩的线，按编号顺序依次收缩。
3. 负数 -1,-2,... = 保留的线，按 |n| 升序成为输出张量的第 0,1,2,... 个指标。
4. 同一张量内重复编号 = 自缩并（trace/对角抽取），本实现不支持（源码中未用到）。

实现策略：直接翻成一次 np.einsum（调用方均为小网络，optimize='greedy' 足够；
注意 numpy 2.5 的 einsum_path 不接受 'auto'，会抛 KeyError）。
"""
from __future__ import annotations

import numpy as np
from string import ascii_lowercase


def ncon(tensors: list[np.ndarray], idxs: list[list[int]]) -> np.ndarray:
    """按标准 NCon 规则收缩张量网络。"""
    if len(tensors) != len(idxs):
        raise ValueError("tensors 与 idxs 数量不一致")
    letters: dict[int, str] = {}
    subs: list[str] = []
    for t, ids in zip(tensors, idxs):
        t = np.asarray(t)
        if t.ndim != len(ids):
            raise ValueError(f"张量 ndim={t.ndim} 与指标表 {ids} 长度不符")
        for i in ids:
            if i not in letters:
                if len(letters) >= len(ascii_lowercase):
                    raise ValueError("网络过大，einsum 字母不够")
                letters[i] = ascii_lowercase[len(letters)]
        subs.append("".join(letters[i] for i in ids))
    # 输出序：按 |n| 升序（-1 第一）
    out_keys = sorted((k for k in letters if k < 0), key=lambda x: -x)
    out = "".join(letters[k] for k in out_keys)
    spec = ",".join(subs) + "->" + out
    return np.einsum(spec, *tensors, optimize="greedy")
