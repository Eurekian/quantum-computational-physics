# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""ising_core.py -- 2D square-lattice / 1D chain Ising Metropolis engine.

Conventions (frozen, see model conventions):
  H = -J sum_<ij> s_i s_j,  J=1, H_field=0, k_B=1, beta=1/T.
  dE for flipping site j:  dE = 2 s_j sum_{k in nn(j)} s_k.
  Accept with probability min(1, exp(-beta dE)); ``u < A`` uniformly.

One *sweep* = each site attempts one flip.  Even L uses checkerboard
(two half-sweeps, simultaneous flips within a colour); odd L and the 1D
chain use random-order single-site updates.

Only NumPy is used (np.roll / np.random); no Ising/MC package is called.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

J = 1.0
KB = 1.0

# ----------------------------------------------------------------------------
# mutant registry (test-only injection; unknown value MUST raise)
# ----------------------------------------------------------------------------
_MUTANTS = {
    "none",
    "delta_e_no_factor2",
    "accept_exp_plus",
    "accept_no_beta",
    "open_boundary",
    "t_as_beta",
    "checkerboard_odd",
    "no_equilibration",
}


def _validate_mutant(mutant: str) -> None:
    if mutant not in _MUTANTS:
        raise ValueError(
            f"unknown mutant {mutant!r}; valid values are {sorted(_MUTANTS)}"
        )


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Geometry:
    kind: str            # "square2d" | "chain1d"
    L: int               # linear size (N for chain)
    N: int
    pbc: bool
    bonds: np.ndarray    # (n_bonds, 2) int
    nn: np.ndarray       # (N, z) int, -1 = absent neighbour (open BC)
    shape: tuple

    @property
    def z(self) -> int:
        return int(self.nn.shape[1])


def geometry_2d(L: int, pbc: bool = True, mutant: str = "none") -> Geometry:
    _validate_mutant(mutant)
    if mutant == "open_boundary":
        pbc = False
    idx = np.arange(L * L, dtype=np.int64).reshape(L, L)
    bonds = []
    nn = -np.ones((L * L, 4), dtype=np.int64)
    nb_lists = [[] for _ in range(L * L)]
    for a in range(L):
        for b in range(L):
            i = int(idx[a, b])
            # right
            if pbc or b + 1 < L:
                j = int(idx[a, (b + 1) % L])
                bonds.append((i, j))
                nb_lists[i].append(j)
                nb_lists[j].append(i)
            # down
            if pbc or a + 1 < L:
                k = int(idx[(a + 1) % L, b])
                bonds.append((i, k))
                nb_lists[i].append(k)
                nb_lists[k].append(i)
    for i, lst in enumerate(nb_lists):
        nn[i, : len(lst)] = lst
    return Geometry("square2d", L, L * L, pbc, np.array(bonds, dtype=np.int64), nn, (L, L))


def geometry_chain1d(N: int, pbc: bool = True, mutant: str = "none") -> Geometry:
    _validate_mutant(mutant)
    if mutant == "open_boundary":
        pbc = False
    bonds = []
    nn = -np.ones((N, 2), dtype=np.int64)
    nb_lists = [[] for _ in range(N)]
    for i in range(N):
        if pbc or i + 1 < N:
            j = (i + 1) % N
            bonds.append((i, j))
            nb_lists[i].append(j)
            nb_lists[j].append(i)
    for i, lst in enumerate(nb_lists):
        nn[i, : len(lst)] = lst
    return Geometry("chain1d", N, N, pbc, np.array(bonds, dtype=np.int64), nn, (N,))


# ----------------------------------------------------------------------------
# energy / neighbour sums
# ----------------------------------------------------------------------------
def total_energy(s: np.ndarray, geom: Geometry) -> int:
    """H = -sum_bonds s_i s_j (each bond once)."""
    flat = np.asarray(s).ravel().astype(np.int64)
    b = geom.bonds
    return int(-np.sum(flat[b[:, 0]] * flat[b[:, 1]]))


def neighbor_sum_2d(s: np.ndarray, geom: Geometry) -> np.ndarray:
    """Sum of the 4 neighbours (periodic) or existing neighbours (open)."""
    if geom.pbc:
        return (
            np.roll(s, 1, axis=0)
            + np.roll(s, -1, axis=0)
            + np.roll(s, 1, axis=1)
            + np.roll(s, -1, axis=1)
        )
    L = geom.L
    p = np.zeros((L + 2, L + 2), dtype=s.dtype)
    p[1:-1, 1:-1] = s
    return p[0:L, 1 : L + 1] + p[2 : L + 2, 1 : L + 1] + p[1 : L + 1, 0:L] + p[1 : L + 1, 2 : L + 2]


def _dE_array(s: np.ndarray, ns: np.ndarray, mutant: str) -> np.ndarray:
    factor = 1 if mutant == "delta_e_no_factor2" else 2
    return (factor * s.astype(np.int32) * ns.astype(np.int32)).astype(np.int32)


def delta_E(s: np.ndarray, j: int, geom: Geometry, mutant: str = "none") -> int:
    """dE = 2 s_j sum_nn s_k (or without the factor 2 for the mutant)."""
    _validate_mutant(mutant)
    flat = np.asarray(s).ravel()
    nb = geom.nn[j]
    nb = nb[nb >= 0]
    factor = 1 if mutant == "delta_e_no_factor2" else 2
    return int(factor * int(flat[j]) * int(flat[nb].sum()))


# ----------------------------------------------------------------------------
# acceptance probability
# ----------------------------------------------------------------------------
def _accept_probs(dE: np.ndarray, beta: float, mutant: str) -> np.ndarray:
    """Vectorised min(1, exp(-beta dE)) and its mutants."""
    dE = np.asarray(dE, dtype=np.float64)
    if mutant == "accept_exp_plus":
        return np.minimum(1.0, np.exp(np.clip(beta * dE, -700, 700)))
    if mutant == "accept_no_beta":
        return np.where(dE <= 0, 1.0, np.exp(np.clip(-dE, -700, 700)))
    if mutant == "t_as_beta":
        beta_eff = 1.0 / beta
        return np.where(dE <= 0, 1.0, np.exp(np.clip(-beta_eff * dE, -700, 700)))
    return np.where(dE <= 0, 1.0, np.exp(np.clip(-beta * dE, -700, 700)))


# ----------------------------------------------------------------------------
# sweeps
# ----------------------------------------------------------------------------
def sweep_checkerboard(s, beta, rng, geom, mutant="none"):
    """Two half-sweeps (one per colour); valid only for even L.

    Returns (s, n_accept, n_attempt, dE_total, dM_total).
    """
    _validate_mutant(mutant)
    if geom.kind != "square2d":
        raise ValueError("checkerboard sweep is only defined for the 2D square lattice")
    L = geom.L
    if L % 2 != 0 and mutant != "checkerboard_odd":
        raise ValueError("checkerboard requires even L (odd L breaks detailed balance)")
    parity = (np.add.outer(np.arange(L), np.arange(L)) & 1).astype(bool)
    acc_tot = att_tot = 0
    dE_tot = 0
    dM_tot = 0
    for colour in (0, 1):
        mask = parity == bool(colour)
        ns = neighbor_sum_2d(s, geom)
        dE = _dE_array(s, ns, mutant)
        prob = _accept_probs(dE, beta, mutant)
        u = rng.random((L, L))
        acc = (dE <= 0) | (u < prob)
        flip = mask & acc
        if flip.any():
            dE_tot += int(dE[flip].sum())
            dM_tot += int(-2 * s[flip].astype(np.int32).sum())
            s = np.where(flip, -s, s)
        acc_tot += int((mask & acc).sum())
        att_tot += int(mask.sum())
    return s, acc_tot, att_tot, dE_tot, dM_tot


def sweep_random(s, beta, rng, geom, mutant="none"):
    """Random-order single-site Metropolis sweep (N attempts).

    Implemented with Python lists for speed; the acceptance table is
    precomputed per sweep (dE only takes a handful of discrete values).
    """
    _validate_mutant(mutant)
    N = geom.N
    zmax = geom.z
    flat = np.asarray(s).ravel().tolist()
    nn = geom.nn
    factor = 1 if mutant == "delta_e_no_factor2" else 2
    dmin = -factor * zmax
    dmax = factor * zmax
    vals = np.arange(dmin, dmax + 1, dtype=np.float64)
    tab = {int(v): float(p) for v, p in zip(vals, _accept_probs(vals, beta, mutant))}
    order = rng.permutation(N)
    us = rng.random(N)
    acc_n = 0
    dE_tot = 0
    dM_tot = 0
    for idx_t, j in enumerate(order):
        j = int(j)
        nb = 0
        for k in nn[j]:
            if k >= 0:
                nb += flat[k]
        sj = flat[j]
        dE = factor * sj * nb
        if dE <= 0 or us[idx_t] < tab.get(dE, 0.0):
            flat[j] = -sj
            acc_n += 1
            dE_tot += dE
            dM_tot += -2 * sj
    return np.asarray(flat, dtype=np.int8).reshape(geom.shape), acc_n, N, dE_tot, dM_tot


# ----------------------------------------------------------------------------
# chain runner
# ----------------------------------------------------------------------------
@dataclass
class ChainResult:
    L: int
    N: int
    T: float
    beta: float
    seed: int
    mode: str
    n_sweeps: int
    n_eq: int
    E: np.ndarray          # int32, total energy per sampled sweep
    M: np.ndarray          # int16, total magnetisation
    accept: int
    attempts: int
    acceptance_hist: Optional[dict]
    mutant: str

    @property
    def acceptance_rate(self) -> float:
        return self.accept / self.attempts


def _acceptance_hist_update(hist, dE_arr, acc_arr):
    dE_arr = np.asarray(dE_arr).ravel()
    acc_arr = np.asarray(acc_arr).ravel()
    for v, a in zip(dE_arr.tolist(), acc_arr.tolist()):
        rec = hist.setdefault(int(v), [0, 0])
        rec[0] += 1
        rec[1] += int(bool(a))


def run_chain(
    L: int,
    T: float,
    n_sweeps: int,
    seed: int,
    eq_frac: float = 0.1,
    mode: str = "auto",
    mutant: str = "none",
    track_acceptance: bool = False,
    init: str = "random",
) -> ChainResult:
    """Run one 2D Markov chain and return the post-equilibration series."""
    _validate_mutant(mutant)
    if init not in ("random", "ordered"):
        raise ValueError("init must be 'random' or 'ordered'")
    beta = 1.0 / T
    geom = geometry_2d(L, pbc=True, mutant=mutant)
    if mode == "auto":
        if mutant == "checkerboard_odd":
            mode = "checkerboard"
        else:
            mode = "checkerboard" if L % 2 == 0 else "random"
    if mode == "checkerboard" and L % 2 != 0 and mutant != "checkerboard_odd":
        raise ValueError("checkerboard requires even L")
    rng = np.random.Generator(np.random.PCG64(seed))
    if init == "ordered":
        s = np.ones((L, L), dtype=np.int8)
    else:
        s = rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L)).astype(np.int8)
    E = total_energy(s, geom)
    M = int(s.astype(np.int32).sum())
    n_eq = 0 if mutant == "no_equilibration" else int(eq_frac * n_sweeps)
    n_samp = n_sweeps - n_eq
    Eser = np.empty(n_samp, dtype=np.int32)
    Mser = np.empty(n_samp, dtype=np.int16)
    acc_tot = att_tot = 0
    hist = {} if track_acceptance else None
    sweep = sweep_checkerboard if mode == "checkerboard" else sweep_random
    for t in range(n_sweeps):
        s, acc, att, dE_tot, dM_tot = sweep(s, beta, rng, geom, mutant)
        E += dE_tot
        M += dM_tot
        acc_tot += acc
        att_tot += att
        if t >= n_eq:
            Eser[t - n_eq] = E
            Mser[t - n_eq] = M
    return ChainResult(L, L * L, T, beta, seed, mode, n_sweeps, n_eq, Eser, Mser,
                       acc_tot, att_tot, hist, mutant)


def run_chain_acceptance(
    L: int, T: float, n_sweeps: int, seed: int, eq_frac: float = 0.0,
    mode: str = "auto", mutant: str = "none", init: str = "random",
) -> ChainResult:
    """Like run_chain but records the (dE, accepted) histogram.

    Used only by validation C4; slow-ish (Python bookkeeping per half-sweep).
    """
    _validate_mutant(mutant)
    beta = 1.0 / T
    geom = geometry_2d(L, pbc=True, mutant=mutant)
    if mode == "auto":
        mode = "checkerboard" if L % 2 == 0 else "random"
    rng = np.random.Generator(np.random.PCG64(seed))
    if init == "ordered":
        s = np.ones((L, L), dtype=np.int8)
    else:
        s = rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L)).astype(np.int8)
    E = total_energy(s, geom)
    M = int(s.astype(np.int32).sum())
    n_eq = int(eq_frac * n_sweeps)
    n_samp = n_sweeps - n_eq
    Eser = np.empty(n_samp, dtype=np.int32)
    Mser = np.empty(n_samp, dtype=np.int16)
    hist = {}
    acc_tot = att_tot = 0
    parity = (np.add.outer(np.arange(L), np.arange(L)) & 1).astype(bool) if mode == "checkerboard" else None
    for t in range(n_sweeps):
        if mode == "checkerboard":
            for colour in (0, 1):
                mask = parity == bool(colour)
                ns = neighbor_sum_2d(s, geom)
                dE = _dE_array(s, ns, mutant)
                prob = _accept_probs(dE, beta, mutant)
                u = rng.random((L, L))
                acc = (dE <= 0) | (u < prob)
                flip = mask & acc
                if t >= n_eq:
                    _acceptance_hist_update(hist, dE[mask], acc[mask])
                if flip.any():
                    E += int(dE[flip].sum())
                    M += int(-2 * s[flip].astype(np.int32).sum())
                    s = np.where(flip, -s, s)
                acc_tot += int((mask & acc).sum())
                att_tot += int(mask.sum())
        else:
            N = geom.N
            flat = s.ravel().tolist()
            nn = geom.nn
            factor = 1 if mutant == "delta_e_no_factor2" else 2
            vals = np.arange(-factor * geom.z, factor * geom.z + 1, dtype=float)
            tab = {int(v): float(p) for v, p in zip(vals, _accept_probs(vals, beta, mutant))}
            order = rng.permutation(N)
            us = rng.random(N)
            for it, j in enumerate(order):
                j = int(j)
                nb = sum(flat[k] for k in nn[j] if k >= 0)
                sj = flat[j]
                dE = factor * sj * nb
                a = (dE <= 0) or (us[it] < tab.get(dE, 0.0))
                if t >= n_eq:
                    _acceptance_hist_update(hist, [dE], [a])
                if a:
                    flat[j] = -sj
                    E += dE
                    M += -2 * sj
                    acc_tot += 1
                att_tot += 1
            s = np.asarray(flat, dtype=np.int8).reshape(geom.shape)
        if t >= n_eq:
            Eser[t - n_eq] = E
            Mser[t - n_eq] = M
    return ChainResult(L, L * L, T, beta, seed, mode, n_sweeps, n_eq, Eser, Mser,
                       acc_tot, att_tot, hist, mutant)


def run_chain_1d(
    N: int,
    T: float,
    n_sweeps: int,
    seed: int,
    eq_frac: float = 0.1,
    mutant: str = "none",
    init: str = "random",
) -> ChainResult:
    """1D periodic chain with random-order single-site updates."""
    _validate_mutant(mutant)
    if init not in ("random", "ordered"):
        raise ValueError("init must be 'random' or 'ordered'")
    beta = 1.0 / T
    geom = geometry_chain1d(N, pbc=True, mutant=mutant)
    rng = np.random.Generator(np.random.PCG64(seed))
    if init == "ordered":
        s = np.ones(N, dtype=np.int8)
    else:
        s = rng.choice(np.array([-1, 1], dtype=np.int8), size=N).astype(np.int8)
    E = total_energy(s, geom)
    M = int(s.astype(np.int32).sum())
    n_eq = 0 if mutant == "no_equilibration" else int(eq_frac * n_sweeps)
    n_samp = n_sweeps - n_eq
    Eser = np.empty(n_samp, dtype=np.int32)
    Mser = np.empty(n_samp, dtype=np.int16)
    acc_tot = att_tot = 0
    for t in range(n_sweeps):
        s, acc, att, dE_tot, dM_tot = sweep_random(s, beta, rng, geom, mutant)
        E += dE_tot
        M += dM_tot
        acc_tot += acc
        att_tot += att
        if t >= n_eq:
            Eser[t - n_eq] = E
            Mser[t - n_eq] = M
    return ChainResult(N, N, T, beta, seed, "random", n_sweeps, n_eq, Eser, Mser,
                       acc_tot, att_tot, None, mutant)
