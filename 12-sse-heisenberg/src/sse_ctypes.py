# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""ctypes binding + build helper for the C++ SSE core.

Contract (frozen): see architecture specification and src/sse_core.h.
Unknown mutant names raise ValueError (never silently ignored).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "sse_core.cpp")
HDR = os.path.join(HERE, "sse_core.h")
LIB = os.path.join(HERE, "_sse_core.so")

MUTANTS = {
    None: 0, "none": 0,
    "omit_Nb4": 1, "ins_no_Nb": 2, "swap_ins_rem": 3, "no_spin_update": 4,
    "leg0_null": 5, "intra_before_link": 6, "no_loop": 7, "cv_no_minus_n": 8,
    "beta_as_T": 9, "insert_parallel_ok": 10, "corr_no_1_over_n": 11,
    "corr_extra_stagger": 12, "ins_literal_beta_Nb": 13, "ins_no_half": 14,
}


def build(force: bool = False) -> str:
    """Compile the shared library if stale. Returns the .so path."""
    if not force and os.path.exists(LIB):
        if os.path.getmtime(LIB) > max(os.path.getmtime(SRC), os.path.getmtime(HDR)):
            return LIB
    cmd = [os.environ.get("CXX", "clang++"), "-O3", "-std=c++17", "-shared",
           "-fPIC", "-Wall", "-Wextra", "-o", LIB, SRC]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("build failed:\n" + r.stdout + r.stderr)
    if r.stderr.strip():
        sys.stderr.write("[sse_core build warnings]\n" + r.stderr)
    return LIB


_lib = None


def lib():
    global _lib
    if _lib is None:
        build()
        L = ctypes.CDLL(LIB)
        L.sse_create.restype = ctypes.c_void_p
        L.sse_create.argtypes = [ctypes.c_int, ctypes.c_int,
                                 ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                                 ctypes.c_double, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_int]
        L.sse_free.argtypes = [ctypes.c_void_p]
        for f in ("sse_n", "sse_n2", "sse_M", "sse_get_err", "sse_sweep_peak"):
            getattr(L, f).argtypes = [ctypes.c_void_p]
            getattr(L, f).restype = ctypes.c_int
        L.sse_sweep.argtypes = [ctypes.c_void_p]
        L.sse_sweep.restype = ctypes.c_int
        L.sse_update_diag.argtypes = [ctypes.c_void_p]
        L.sse_update_diag.restype = ctypes.c_int
        L.sse_update_loop.argtypes = [ctypes.c_void_p]
        L.sse_update_loop.restype = ctypes.c_int
        L.sse_check.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        L.sse_check.restype = ctypes.c_int
        L.sse_reset_meas.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int]
        L.sse_measure_thermo.argtypes = [ctypes.c_void_p]
        L.sse_measure_corr.argtypes = [ctypes.c_void_p]
        L.sse_get_bins.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        L.sse_get_bins.restype = ctypes.c_int
        L.sse_get_series.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.sse_get_series.restype = ctypes.c_int
        L.sse_get_string.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.sse_get_string.restype = ctypes.c_int
        L.sse_get_sigma.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.sse_get_sigma.restype = ctypes.c_int
        L.sse_set_adjust.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.sse_get_adjust.argtypes = [ctypes.c_void_p]
        L.sse_get_adjust.restype = ctypes.c_int
        L.sse_probe_on.argtypes = [ctypes.c_void_p]
        L.sse_probe_get.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_longlong)] * 4 + [ctypes.c_int]
        L.sse_probe_get.restype = ctypes.c_int
        L.sse_probe_off.argtypes = [ctypes.c_void_p]
        L.sse_last_error.restype = ctypes.c_char_p
        _lib = L
    return _lib


def _mutant_id(m) -> int:
    if isinstance(m, int):
        if m not in MUTANTS.values():
            raise ValueError(f"unknown mutant id {m}; valid ids are 0..14")
        return m
    if m in MUTANTS:
        return MUTANTS[m]
    raise ValueError(f"unknown mutant {m!r}; valid names: "
                     + ", ".join(sorted(k for k in MUTANTS if isinstance(k, str))))


class SSEEngine:
    """Thin, validated wrapper. All physics parameters are explicit."""

    def __init__(self, N: int, bonds, beta: float, M0: int = 16,
                 seed: int = 12345, mutant=None):
        self.N = int(N)
        bonds = np.asarray(bonds, dtype=np.intc)
        if bonds.ndim != 2 or bonds.shape[1] != 2:
            raise ValueError("bonds must be an (nb,2) array")
        self.nb = bonds.shape[0]
        self.beta = float(beta)
        self.mutant = _mutant_id(mutant)
        L = lib()
        bi = np.ascontiguousarray(bonds[:, 0], dtype=np.intc)
        bj = np.ascontiguousarray(bonds[:, 1], dtype=np.intc)
        self._h = L.sse_create(self.N, self.nb, bi.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                               bj.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                               self.beta, int(M0), int(seed) & 0xFFFFFFFFFFFFFFFF, self.mutant)
        if not self._h:
            raise RuntimeError("sse_create failed: " + L.sse_last_error().decode())
        self._L = L
        self.nbin = 0

    def __del__(self):
        try:
            if getattr(self, "_h", None):
                self._L.sse_free(self._h)
                self._h = None
        except Exception:
            pass

    # -- state ------------------------------------------------------------
    @property
    def n(self) -> int:
        return self._L.sse_n(self._h)

    @property
    def n2(self) -> int:
        return self._L.sse_n2(self._h)

    @property
    def M(self) -> int:
        return self._L.sse_M(self._h)

    @property
    def err(self) -> int:
        return self._L.sse_get_err(self._h)

    @property
    def sweep_peak(self):
        return self._L.sse_sweep_peak(self._h)

    def sweep(self) -> int:
        return self._L.sse_sweep(self._h)

    def update_diag(self) -> int:
        return self._L.sse_update_diag(self._h)

    def update_loop(self) -> int:
        return self._L.sse_update_loop(self._h)

    def check(self):
        buf = ctypes.create_string_buffer(256)
        rc = self._L.sse_check(self._h, buf, 256)
        return rc, buf.value.decode()

    def get_string(self) -> np.ndarray:
        M = self.M
        out = np.zeros(M, dtype=np.intc)
        r = self._L.sse_get_string(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), M)
        if r < 0:
            raise RuntimeError("sse_get_string failed")
        return out

    def get_sigma(self) -> np.ndarray:
        out = np.zeros(self.N, dtype=np.intc)
        self._L.sse_get_sigma(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), self.N)
        return out

    # -- measurement -------------------------------------------------------
    def reset_meas(self, nbin: int, nmeas: int, want_corr: bool = False, corr_stride: int = 1):
        self.nbin = int(nbin)
        self.nmeas = int(nmeas)
        self._L.sse_reset_meas(self._h, self.nbin, self.nmeas, 1 if want_corr else 0, int(corr_stride))

    def measure_thermo(self):
        self._L.sse_measure_thermo(self._h)

    def measure_corr(self):
        self._L.sse_measure_corr(self._h)

    def bins(self) -> np.ndarray:
        need = self.nbin * (5 + self.N)
        out = np.zeros(need, dtype=np.float64)
        r = self._L.sse_get_bins(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), need)
        if r != need:
            raise RuntimeError(f"sse_get_bins returned {r}, expected {need}")
        return out.reshape(self.nbin, 5 + self.N)

    def series(self) -> np.ndarray:
        n = getattr(self, "nmeas", 0)
        out = np.zeros(n, dtype=np.intc)
        r = self._L.sse_get_series(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), n)
        if r < 0:
            out = np.zeros(-r, dtype=np.intc)
            r = self._L.sse_get_series(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(out))
        return out[:r].astype(np.int64)

    # -- probe -------------------------------------------------------------
    def probe_on(self):
        if self._L.sse_probe_on(self._h) != 0:
            raise RuntimeError("probe_on failed")

    def probe_get(self):
        M = self.M
        cap = M + 1
        arrs = [np.zeros(cap, dtype=np.int64) for _ in range(4)]
        ptrs = [a.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)) for a in arrs]
        r = self._L.sse_probe_get(self._h, *ptrs, cap)
        if r < 0:
            raise RuntimeError(f"probe_get failed ({r}); M may have grown, retry")
        return arrs

    def set_adjust(self, on: bool):
        self._L.sse_set_adjust(self._h, 1 if on else 0)

    def probe_off(self):
        self._L.sse_probe_off(self._h)


def source_hash() -> str:
    h = hashlib.sha256()
    for p in (SRC, HDR):
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]
