# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""exact.py -- independent exact/near-exact references.

* 1D chain: analytic finite-N periodic partition function.
* 2D L<=4: full enumeration (2^(L^2) configurations).
* 2D L=8: row transfer matrix (256 x 256); magnetisation distribution by a
  65-point unit-circle evaluation + FFT (alias-free).
* Thermodynamic limit: Onsager u(T), Cv = du/dT, Yang magnetisation.

These routines do not call any Ising/MC package; only NumPy/SciPy.
"""
from __future__ import annotations
import numpy as np
from math import log, sqrt, cosh, sinh, tanh, pi
from scipy.special import ellipk

TC = 0.5 * log(1.0 + sqrt(2.0))      # beta_c
TC_T = 1.0 / TC                      # 2.2691853142...


# ----------------------------------------------------------------------------
# 1D finite chain, periodic
# ----------------------------------------------------------------------------
def exact_1d(N: int, beta: float) -> dict:
    a = 2.0 * cosh(beta)
    b = 2.0 * sinh(beta)
    Z = a ** N + b ** N
    dZ = N * (a ** (N - 1) * 2 * sinh(beta) + b ** (N - 1) * 2 * cosh(beta))
    d2Z = (
        N * (N - 1) * (a ** (N - 2) * (2 * sinh(beta)) ** 2 + b ** (N - 2) * (2 * cosh(beta)) ** 2)
        + N * (a ** (N - 1) * 2 * cosh(beta) + b ** (N - 1) * 2 * sinh(beta))
    )
    E = -dZ / Z
    var = d2Z / Z - (dZ / Z) ** 2
    return {"u": E / N, "Cv": beta * beta * var / N, "E": E, "Z": Z}


# ----------------------------------------------------------------------------
# 2D enumeration
# ----------------------------------------------------------------------------
def enumerate_2d(L: int, beta: float, distributions: bool = False) -> dict:
    if L > 4:
        raise ValueError("full enumeration is only supported for L<=4")
    N = L * L
    nstates = 1 << N
    states = np.arange(nstates, dtype=np.int64)
    S = np.empty((nstates, N), dtype=np.int8)
    for i in range(N):
        S[:, i] = np.where((states >> i) & 1, 1, -1).astype(np.int8)
    idx = np.arange(N).reshape(L, L)
    E = np.zeros(nstates, dtype=np.int32)
    for a in range(L):
        for b in range(L):
            i = idx[a, b]
            j = idx[a, (b + 1) % L]
            k = idx[(a + 1) % L, b]
            E -= S[:, i].astype(np.int32) * S[:, j].astype(np.int32)
            E -= S[:, i].astype(np.int32) * S[:, k].astype(np.int32)
    M = S.sum(axis=1, dtype=np.int32)
    w = np.exp(-beta * E.astype(np.float64))
    w /= w.sum()
    m = M.astype(np.float64) / N
    out = {
        "u": float((w * E).sum() / N),
        "Cv": float(beta ** 2 / N * ((w * E * E).sum() - (w * E).sum() ** 2)),
        "absm": float((w * np.abs(m)).sum()),
        "chi": float(beta * N * ((w * m * m).sum() - (w * np.abs(m)).sum() ** 2)),
        "U": float(1 - (w * m ** 4).sum() / (3 * (w * m * m).sum() ** 2)),
        "Z": float(np.exp(-beta * E).sum()),
    }
    if distributions:
        Eu = np.unique(E)
        Mu = np.unique(M)
        PE = np.array([w[E == e].sum() for e in Eu])
        PM = np.array([w[M == mm].sum() for mm in Mu])
        out.update({"E_values": Eu, "P_E": PE, "M_values": Mu, "P_M": PM})
    return out


# ----------------------------------------------------------------------------
# 2D transfer matrix (row-to-row)
# ----------------------------------------------------------------------------
def _row_transfer(L: int, beta: float):
    ns = 1 << L
    rows = np.array(
        [[1 if (i >> k) & 1 else -1 for k in range(L)] for i in range(ns)], dtype=np.int64
    )
    hh = np.array(
        [sum(rows[i, k] * rows[i, (k + 1) % L] for k in range(L)) for i in range(ns)],
        dtype=np.float64,
    )
    hv = rows @ rows.T
    # T = D_h * exp(beta H_v); symmetrise as S = D_h^{1/2} exp(beta H_v) D_h^{1/2}
    dh = np.exp(beta * hh)
    E = np.exp(beta * hv.astype(np.float64))
    S = np.sqrt(dh)[:, None] * E * np.sqrt(dh)[None, :]
    return S, rows, hh


def _lnZ(beta, L):
    S, _, _ = _row_transfer(L, beta)
    w = np.linalg.eigvalsh(S)
    return float(np.log(np.sum(w ** L)))


def transfer_matrix(L: int, beta: float, distribution: bool = False) -> dict:
    if L % 2 != 0:
        raise ValueError("transfer-matrix magnetisation distribution assumes even L")
    S, rows, hh = _row_transfer(L, beta)
    w = np.linalg.eigvalsh(S)
    Z = float(np.sum(w ** L))
    h = 1e-4
    f = lambda b: _lnZ(b, L)
    f0, fp, fm = f(beta), f(beta + h), f(beta - h)
    fpp, fmm = f(beta + 2 * h), f(beta - 2 * h)
    d1 = (fp - fm) / (2 * h)
    d2 = (-fpp + 16 * fp - 30 * f0 + 16 * fm - fmm) / (12 * h * h)
    N = L * L
    out = {"u": float(-d1 / N), "Cv": float(beta * beta * d2 / N), "Z": Z}
    if distribution:
        deg = N // 2
        n = 2 * deg + 1
        vals = np.zeros(n, dtype=complex)
        mrow_half = rows.sum(axis=1) // 2
        for k in range(n):
            y = np.exp(2j * pi * k / n)
            My = S @ np.diag(y ** mrow_half)
            vals[k] = np.trace(np.linalg.matrix_power(My, L))
        c = np.fft.ifft(vals).real
        P = np.concatenate([c[deg + 1 :], c[: deg + 1]])
        Zc = P.sum()
        P = P / Zc
        Mv = np.arange(-deg, deg + 1) * 2
        m = Mv / N
        out.update(
            {
                "M_values": Mv,
                "P_M": P,
                "absm": float(np.sum(np.abs(m) * P)),
                "chi": float(beta * N * (np.sum(m * m * P) - np.sum(np.abs(m) * P) ** 2)),
                "U": float(1 - np.sum(m ** 4 * P) / (3 * np.sum(m * m * P) ** 2)),
            }
        )
    return out


# ----------------------------------------------------------------------------
# thermodynamic limit
# ----------------------------------------------------------------------------
def onsager_u(T: float) -> float:
    beta = 1.0 / T
    if abs(T - TC_T) < 1e-10:
        return -sqrt(2.0)
    s = sinh(2 * beta)
    c = cosh(2 * beta)
    t = tanh(2 * beta)
    k = 2.0 * s / (c * c)
    return float(-1.0 / t * (1.0 + 2.0 / pi * (2.0 * t * t - 1.0) * ellipk(k * k)))


def onsager_cv(T: float, h: float = 1e-4) -> float:
    """Cv = du/dT by a 5-point central difference (numerical definition)."""
    return float(
        (-onsager_u(T + 2 * h) + 8 * onsager_u(T + h) - 8 * onsager_u(T - h) + onsager_u(T - 2 * h))
        / (12 * h)
    )


def yang_absm(T: float) -> float:
    if T >= TC_T:
        return 0.0
    beta = 1.0 / T
    return float((1.0 - sinh(2 * beta) ** -4) ** 0.125)
