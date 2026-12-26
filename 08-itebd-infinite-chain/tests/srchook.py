# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""src(itebd 包) 访问兼容层 —— 仅被 test_*.py 使用（ref_impl.py 绝不 import 本模块）。

规划表 B 节只冻结了函数签名，未冻结：函数挂在包顶层还是子模块、State 的字段名、
诊断 dict 的键名、AnnealResult / ed_extrapolate / observables_all 的返回键名。
本模块对以上做"多候选宽容解析"，集成时若 src 命名不同只需改这里。
"""

import importlib

import numpy as np

_SUBMODULES = ("itebd", "model", "tensors", "observables", "ed")


def load_pkg():
    return importlib.import_module("itebd")


def _candidate_modules():
    pkg = load_pkg()
    yield pkg
    for name in _SUBMODULES:
        if name == "itebd":
            continue
        try:
            yield importlib.import_module(f"itebd.{name}")
        except ImportError:
            pass
    try:
        yield importlib.import_module("itebd.itebd")
    except ImportError:
        pass


def get_fn(name):
    """按 包顶层 -> 各子模块 的顺序查找函数。"""
    last = None
    for mod in _candidate_modules():
        if hasattr(mod, name):
            fn = getattr(mod, name)
            if callable(fn):
                return fn
            last = f"{mod.__name__}.{name} 不是可调用对象"
    raise AttributeError(f"itebd 包及其子模块中找不到可调用对象 {name!r} ({last})")


# ---------------------------------------------------------------------------
# State 容器（T 列表 / G 列表）
# ---------------------------------------------------------------------------

_TG_NAMES = (
    ("T", "G"), ("T", "lams"), ("T", "lambdas"), ("T", "S"), ("T", "schmidt"),
    ("tensors", "G"), ("tensors", "lams"), ("tensors", "lambdas"),
    ("Gamma", "L"), ("gamma", "lam"), ("gammas", "lams"), ("A", "L"), ("As", "Ls"),
)


def _tg_containers(st):
    for tname, gname in _TG_NAMES:
        if hasattr(st, tname) and hasattr(st, gname):
            T, G = getattr(st, tname), getattr(st, gname)
            if hasattr(T, "__setitem__") and hasattr(G, "__setitem__") and len(T) == 3:
                return T, G
    if isinstance(st, dict):
        for tname, gname in _TG_NAMES:
            if tname in st and gname in st:
                return st[tname], st[gname]
    raise AttributeError(
        f"无法从 State 对象 {type(st)} 上定位 (T, G) 容器；已试字段名: {_TG_NAMES}")


def state_TG(st):
    """返回 State 的 (T 列表, G 列表) 引用（只读场景）。"""
    T, G = _tg_containers(st)
    return T, G


def set_window(st, r, T_r, G_r, T_r1, G_r1, T_r2):
    """把一个窗口的更新结果写回 State（manual 退火用）。"""
    T, G = _tg_containers(st)
    r = int(r) % 3
    T[r], G[r] = T_r, G_r
    T[(r + 1) % 3], G[(r + 1) % 3] = T_r1, G_r1
    T[(r + 2) % 3] = T_r2


# ---------------------------------------------------------------------------
# split_two_svd 返回值解析
# ---------------------------------------------------------------------------

def unpack_split(res):
    """返回 (T_r, G_r, T_r1, G_r1, T_r2, diag_dict)。"""
    if isinstance(res, (tuple, list)):
        if len(res) == 6:
            return tuple(res[:5]) + (res[5] if isinstance(res[5], dict) else {})
        if len(res) == 5:
            return tuple(res) + ({},)
    for pat in (("T_r", "G_r", "T_r1", "G_r1", "T_r2"),
                ("T0", "G0", "T1", "G1", "T2"),
                ("Tr", "Gr", "Tr1", "Gr1", "Tr2")):
        if all(hasattr(res, p) for p in pat):
            d = getattr(res, "diagnostics", None)
            if not isinstance(d, dict):
                d = getattr(res, "diag", None)
            if not isinstance(d, dict):
                d = {}
            return tuple(getattr(res, p) for p in pat) + (d,)
    raise TypeError(f"无法解析 split_two_svd 返回值类型 {type(res)}: {res!r:.200}")


_DIAG_NORM_KEYS = ("S1_norm", "S2_norm", "s1_norm", "s2_norm", "norm1", "norm2",
                   "norm_s1", "norm_s2", "n1", "n2", "S1n", "S2n")


def diag_norms(diag):
    """从诊断 dict 宽容提取 (n1, n2)=‖S1‖,‖S2‖；找不到返回 None。"""
    d = {str(k): v for k, v in diag.items()}
    low = {k.lower(): v for k, v in d.items()}
    n1 = n2 = None
    for k in ("S1_norm", "s1_norm", "norm1", "norm_s1", "n1", "S1n"):
        v = d.get(k, low.get(k.lower()))
        if v is not None and np.isscalar(v):
            n1 = float(v)
            break
    for k in ("S2_norm", "s2_norm", "norm2", "norm_s2", "n2", "S2n"):
        v = d.get(k, low.get(k.lower()))
        if v is not None and np.isscalar(v):
            n2 = float(v)
            break
    return n1, n2


# ---------------------------------------------------------------------------
# 观测量
# ---------------------------------------------------------------------------

def observables_of(result_or_state, g, variant="divided"):
    """anneal 结果或 State -> observables_all 的 dict（键宽容提取）。"""
    st = getattr(result_or_state, "state", result_or_state)
    h8 = get_fn("local_h")(g, variant)
    d = get_fn("observables_all")(st, h8)
    return d


def obs_get(d, *cands):
    low = {str(k).lower().replace("-", "_"): v for k, v in d.items()}
    for k in cands:
        if k in d:
            return d[k]
        if k.lower() in low:
            return low[k.lower()]
    raise KeyError(f"observables dict {list(d)} 中找不到键 {cands}")


def final_energy(result_or_state, g, variant="divided"):
    """收敛态能量 E/site（经 observables_all）。"""
    d = observables_of(result_or_state, g, variant)
    E = obs_get(d, "E", "energy", "energy_per_site", "E_per_site", "e", "E_site")
    return float(np.real(E))


def final_obs(result_or_state, g, variant="divided"):
    """返回 (E, sx[3], sz[3], S[3])。"""
    d = observables_of(result_or_state, g, variant)
    E = float(np.real(obs_get(d, "E", "energy", "energy_per_site", "E_per_site")))
    sx = np.asarray(obs_get(d, "sx", "sigmax", "sigma_x", "Sx", "x"), dtype=float)
    sz = np.asarray(obs_get(d, "sz", "sigmaz", "sigma_z", "Sz", "z"), dtype=float)
    S = np.asarray(obs_get(d, "S", "entropy", "ent_S", "von_neumann", "S_vN", "entanglement_entropy"),
                   dtype=float)
    return E, sx, sz, S
