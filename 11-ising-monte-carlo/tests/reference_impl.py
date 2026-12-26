# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""reference_impl.py -- independent reference implementations for tests.

ZERO imports from src/.  Everything is re-derived here with plain Python /
NumPy in a different style (lists, itertools, explicit 2x2 transfer matrix).

Used only by tests; self-calibrated on hand-checkable systems in
tests/test_reference.py before being trusted.
"""
from __future__ import annotations
import itertools, math, random
import numpy as np


# ---------------------------------------------------------------- 1D exact
def exact_1d_eig(N: int, beta: float) -> dict:
    """Finite periodic chain via the 2x2 transfer matrix (no analytic shortcut)."""
    T = np.array([[math.exp(beta), math.exp(-beta)],
                  [math.exp(-beta), math.exp(beta)]])
    w = np.linalg.eigvalsh(T)
    Z = float(np.sum(w ** N))

    def lnZ(b):
        Tb = np.array([[math.exp(b), math.exp(-b)], [math.exp(-b), math.exp(b)]])
        return math.log(float(np.sum(np.linalg.eigvalsh(Tb) ** N)))

    h = 1e-5
    d1 = (lnZ(beta + h) - lnZ(beta - h)) / (2 * h)
    d2 = (lnZ(beta + 2 * h) - 2 * lnZ(beta) + lnZ(beta - 2 * h)) / (4 * h * h)
    return {"u": -d1 / N, "Cv": beta * beta * d2 / N, "Z": Z}


# ---------------------------------------------------------------- 2D enumeration
def enumerate_2d_itertools(L: int, beta: float) -> dict:
    N = L * L
    idx = [(a, b) for a in range(L) for b in range(L)]
    bond_pairs = []
    for a in range(L):
        for b in range(L):
            bond_pairs.append(((a, b), (a, (b + 1) % L)))
            bond_pairs.append(((a, b), ((a + 1) % L, b)))
    pos = {p: i for i, p in enumerate(idx)}
    bonds = [(pos[p], pos[q]) for p, q in bond_pairs]
    Z = 0.0
    Esum = E2sum = 0.0
    Msum = absMsum = M2sum = M4sum = 0.0
    for cfg in itertools.product((-1, 1), repeat=N):
        E = -sum(cfg[i] * cfg[j] for i, j in bonds)
        M = sum(cfg)
        w = math.exp(-beta * E)
        Z += w
        Esum += w * E
        E2sum += w * E * E
        m = M / N
        Msum += w * m
        absMsum += w * abs(m)
        M2sum += w * m * m
        M4sum += w * m ** 4
    return {
        "u": Esum / Z / N,
        "Cv": beta ** 2 / N * (E2sum / Z - (Esum / Z) ** 2),
        "absm": absMsum / Z,
        "chi": beta * N * (M2sum / Z - (absMsum / Z) ** 2),
        "U": 1 - (M4sum / Z) / (3 * (M2sum / Z) ** 2),
        "Z": Z,
    }


# ---------------------------------------------------------------- 2D transfer matrix (independent style)
def _T_unsym(L, beta):
    ns = 1 << L
    rows = [[1 if (i >> k) & 1 else -1 for k in range(L)] for i in range(ns)]
    hh = np.array([sum(r[k] * r[(k + 1) % L] for k in range(L)) for r in rows], float)
    hv = np.array(rows, float) @ np.array(rows, float).T
    return np.exp(beta * hh)[:, None] * np.exp(beta * hv), rows


def transfer_L(L: int, beta: float, distribution: bool = False) -> dict:
    """Z = Tr(T^L) with the *unsymmetrised* T = D_h exp(beta H_v)."""
    T, rows = _T_unsym(L, beta)

    def lnZ(b):
        Tb, _ = _T_unsym(L, b)
        return math.log(float(np.trace(np.linalg.matrix_power(Tb, L))))

    h = 1e-4
    f0 = lnZ(beta)
    d1 = (-lnZ(beta + 2 * h) + 8 * lnZ(beta + h) - 8 * lnZ(beta - h) + lnZ(beta - 2 * h)) / (12 * h)
    d2 = (-lnZ(beta + 2 * h) + 16 * lnZ(beta + h) - 30 * f0 + 16 * lnZ(beta - h) - lnZ(beta - 2 * h)) / (12 * h * h)
    N = L * L
    out = {"u": -d1 / N, "Cv": beta * beta * d2 / N}
    if distribution:
        deg = N // 2
        n = 2 * deg + 1
        vals = np.zeros(n, dtype=complex)
        mh = [sum(r) // 2 for r in rows]
        for k in range(n):
            y = np.exp(2j * math.pi * k / n)
            A = T @ np.diag([y ** q for q in mh])
            vals[k] = np.trace(np.linalg.matrix_power(A, L))
        c = np.fft.ifft(vals).real
        P = np.concatenate([c[deg + 1:], c[: deg + 1]])
        P /= P.sum()
        Mv = np.arange(-deg, deg + 1) * 2
        m = Mv / N
        out.update({"absm": float((np.abs(m) * P).sum()),
                    "chi": float(beta * N * ((m * m * P).sum() - (np.abs(m) * P).sum() ** 2)),
                    "U": float(1 - (m ** 4 * P).sum() / (3 * (m * m * P).sum() ** 2))})
    return out


# ---------------------------------------------------------------- pure-python MC
def _neighbours_2d(L):
    nb = [[] for _ in range(L * L)]
    for a in range(L):
        for b in range(L):
            i = a * L + b
            for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb[i].append(((a + da) % L) * L + ((b + db) % L))
    return nb


def mc_2d(L, T, n_sweeps, seed, eq_frac=0.1, init="random"):
    beta = 1.0 / T
    rng = random.Random(seed)
    N = L * L
    nb = _neighbours_2d(L)
    if init == "ordered":
        s = [1] * N
    else:
        s = [1 if rng.random() < 0.5 else -1 for _ in range(N)]
    E = -sum(s[i] * s[j] for i in range(N) for j in nb[i]) // 2
    M = sum(s)
    tab = {dE: math.exp(-beta * dE) for dE in range(-8, 9, 4) if dE > 0}
    n_eq = int(eq_frac * n_sweeps)
    Es, Ms = [], []
    for t in range(n_sweeps):
        order = list(range(N))
        rng.shuffle(order)
        for j in order:
            nsum = sum(s[k] for k in nb[j])
            dE = 2 * s[j] * nsum
            if dE <= 0 or rng.random() < tab.get(dE, 0.0):
                s[j] = -s[j]
                E += dE
                M += -2 * (-s[j])
        if t >= n_eq:
            Es.append(E)
            Ms.append(M)
    return np.array(Es, dtype=np.int32), np.array(Ms, dtype=np.int16)


def mc_1d(N, T, n_sweeps, seed, eq_frac=0.1, init="random"):
    beta = 1.0 / T
    rng = random.Random(seed)
    nb = [[(i - 1) % N, (i + 1) % N] for i in range(N)]
    if init == "ordered":
        s = [1] * N
    else:
        s = [1 if rng.random() < 0.5 else -1 for _ in range(N)]
    E = -sum(s[i] * s[(i + 1) % N] for i in range(N))
    M = sum(s)
    tab = {2: math.exp(-2 * beta), 4: math.exp(-4 * beta)}
    n_eq = int(eq_frac * n_sweeps)
    Es, Ms = [], []
    for t in range(n_sweeps):
        order = list(range(N))
        rng.shuffle(order)
        for j in order:
            dE = 2 * s[j] * (s[nb[j][0]] + s[nb[j][1]])
            if dE <= 0 or rng.random() < tab.get(abs(dE), 0.0):
                s[j] = -s[j]
                E += dE
                M += -2 * (-s[j])
        if t >= n_eq:
            Es.append(E)
            Ms.append(M)
    return np.array(Es, dtype=np.int32), np.array(Ms, dtype=np.int16)


# ---------------------------------------------------------------- AR(1) with known tau
def ar1(n, phi, seed):
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    return x


def ar1_tau(phi):
    """Integrated autocorrelation time of an AR(1): 1/2 + phi/(1-phi)."""
    return 0.5 + phi / (1.0 - phi)
