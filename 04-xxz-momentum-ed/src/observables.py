# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Observables: magnetisation, correlators, structure factor, dimer states.

All routines take a sector vector ``psi`` (from ``solvers.reconstruct_state``
on the k=0 block ground state - the block-unique choice that avoids ARPACK
mixing of degenerate Sz=0 eigenstates, notes appendix B9 / PLAN risk R7).

Physics notes:
  * <Sz_i>: diagonal expectation, computed inside the sector.
  * <Sx_i>: Sx_i flips one spin and leaves the Sz sector, so a purely
    sector-internal computation would return identically zero.  We therefore
    *embed* psi into the full 2^N space and apply the flip there; the result
    is still zero (SU(2) singlet) but now it is a genuine, non-trivial
    numerical statement (singlet-sector zero-expectation check).
  * C(r) = <S_i . S_{i+r}> (translation averaged) = <SzSz>(r) + transverse,
    with the transverse part evaluated through the double-spin flip
    SxSx+SySy = (1/2)(S+S- + S-S+).
  * S(q) = (1/N) sum_r e^{iqr} C(r); singlet sum rule sum_r C(r) = 0.
"""

from __future__ import annotations

import numpy as np

from .params import Params
from .solvers import apply_T

__all__ = [
    "local_mag_z",
    "local_mag_x",
    "corr_szsz",
    "corr_C",
    "structure_factor",
    "dimer_vectors",
    "dimer_analysis",
    "momentum_expectation",
]


def _bits(states: np.ndarray, N: int) -> np.ndarray:
    """(D, N) array of 0/1 spins (1 = up)."""
    return ((np.asarray(states)[:, None] >> np.arange(N)[None, :]) & 1).astype(np.int8)


def local_mag_z(psi: np.ndarray, states: np.ndarray, N: int) -> np.ndarray:
    """<Sz_i> for every site: sum_s |psi_s|^2 (b_i - 1/2)."""
    probs = np.abs(psi) ** 2
    b = _bits(states, N).astype(np.float64) - 0.5
    return probs @ b


def local_mag_x(psi: np.ndarray, states: np.ndarray, N: int) -> np.ndarray:
    """<Sx_i> for every site, computed in the FULL 2^N space.

    psi is embedded into the full Hilbert space first (Sx_i moves states out
    of the Sz sector, so the sector-internal formula would be vacuous).
    <psi|Sx_i|psi> = (1/2) sum_s psi*_s psi_{s xor 2^i}.  For an SU(2)
    singlet the result is zero to machine precision - standard
    explicit trap check.
    """
    if N > 20:
        raise MemoryError("full-space embedding only for N <= 20")
    full = np.zeros(2**N, dtype=np.complex128)
    full[np.asarray(states)] = psi
    out = np.empty(N)
    for i in range(N):
        mask = 1 << i
        flipped = np.arange(2**N) ^ mask
        out[i] = 0.5 * np.real(np.vdot(full, full[flipped]))
    return out


def corr_szsz(psi: np.ndarray, states: np.ndarray, N: int) -> np.ndarray:
    """<Sz_i Sz_{i+r}> averaged over translations i -> i+r (r = 0..N-1)."""
    probs = np.abs(psi) ** 2
    b = _bits(states, N).astype(np.float64) - 0.5
    out = np.empty(N)
    for r in range(N):
        # column (i+r) mod N of the bit table == np.roll with shift -r
        br = np.roll(b, -r, axis=1)
        out[r] = probs @ np.sum(b * br, axis=1) / N
    return out


def corr_C(psi: np.ndarray, states: np.ndarray, N: int) -> np.ndarray:
    """C(r) = <S_i . S_{i+r}> (translation averaged), r = 0..N-1.

    Longitudinal part from the diagonal weights; transverse part
    <SxSx + SySy>(r) = sum_s psi_s psi_{s xor mask} over bonds whose two bits
    differ (the (1/2)(S+S- + S-S+) combination, real for a k=0 real state;
    we keep the real part to stay safe against a global phase).
    r = 0 is the constant S^2 = 3/4.
    """
    psi_r = np.real_if_close(psi)
    szsz = corr_szsz(psi, states, N)
    pos = np.full(2**N, -1, dtype=np.int64)
    pos[np.asarray(states)] = np.arange(len(states))
    bits = _bits(states, N)
    out = szsz.copy()
    out[0] = 0.75  # <S.S> on the same site
    for r in range(1, N):
        tot = 0.0
        for i in range(N):
            j = (i + r) % N
            mask = (1 << i) | (1 << j)
            sel = bits[:, i] != bits[:, j]
            flipped = pos[np.asarray(states)[sel] ^ mask]
            # both flipped states stay inside the sector (popcount preserved)
            tot += np.sum(np.real(psi_r[sel] * psi_r[flipped]))
        # S.S = SzSz + (1/2)(S+S- + S-S+): the 1/2 is essential
        out[r] += 0.5 * tot / N
    return out


def structure_factor(C: np.ndarray, N: int):
    """S(q) = (1/N) sum_r e^{iqr} C(r) on the grid q = 2*pi*m/N.

    C(r) = C(N-r) for a translation-invariant state, so S(q) is real up to
    rounding; the real part is returned.
    """
    C = np.asarray(C)
    q = 2 * np.pi * np.arange(N) / N
    S = np.array([np.sum(np.exp(1j * q[m] * np.arange(N)) * C) / N for m in range(N)])
    return q, S.real


def dimer_vectors(N: int, states: np.ndarray, index: dict[int, int]):
    """The two nearest-neighbour dimer-cover product states in one sector.

    |D0> = prod_m |singlet>_(2m, 2m+1),   |D1> = prod_m |singlet>_(2m+1, 2m+2)
    with |singlet>_(a,b) = (|up_a dn_b> - |dn_a up_b>)/sqrt(2)
    (Benchmark check 3).  Requires even N and (for D1 to differ from D0)
    N >= 6; both are already normalised by construction.
    """
    if N % 2 or N < 4:
        raise ValueError("dimer coverings need even N >= 4")
    D = len(states)
    n_pairs = N // 2
    amp = 2.0 ** (-n_pairs / 2.0)  # (1/sqrt(2))^{N/2}

    def build(offset: int) -> np.ndarray:
        v = np.zeros(D, dtype=np.complex128)
        for t in range(1 << n_pairs):       # bit m of t: which site of pair m is up
            s = 0
            for m in range(n_pairs):
                a = (2 * m + offset) % N
                b = (2 * m + 1 + offset) % N
                if (t >> m) & 1:
                    s |= 1 << b             # second site up  -> minus sign below
                else:
                    s |= 1 << a             # first site up
                # the partner site stays down (bit 0)
            sign = -1.0 if t.bit_count() % 2 else 1.0
            v[index[s]] += sign * amp
        return v

    return build(0), build(1)


def dimer_analysis(p: Params, H, states: np.ndarray, index: dict[int, int],
                   T_perm: np.ndarray) -> dict:
    """Full check-3 analysis of the two dimer coverings.

    Returns residual norms ||H|D> - E|D>|| (E = <D|H|D>), the overlap
    <D0|D1>, <T> on |D0>, and <T> on the definite-momentum combinations
    (|D0> +- |D1>)/sqrt(2).  A bare dimer state is NOT a momentum eigenstate
    (|<T>| << 1); the +- combinations have |<T>| = 1 with momenta read off
    from the phase (notes appendix B9, D2).
    """
    D0, D1 = dimer_vectors(p.N, states, index)
    n0, n1 = np.linalg.norm(D0), np.linalg.norm(D1)
    D0, D1 = D0 / n0, D1 / n1
    HD0, HD1 = H @ D0, H @ D1
    E0, E1 = np.vdot(D0, HD0).real, np.vdot(D1, HD1).real
    res0 = np.linalg.norm(HD0 - E0 * D0)
    res1 = np.linalg.norm(HD1 - E1 * D1)
    overlap = np.vdot(D0, D1)
    Texp0 = np.vdot(D0, apply_T(D0, T_perm))

    Dp = (D0 + D1) / np.sqrt(2.0)
    Dm = (D0 - D1) / np.sqrt(2.0)
    Dp /= np.linalg.norm(Dp)
    Dm /= np.linalg.norm(Dm)
    Tp = np.vdot(Dp, apply_T(Dp, T_perm))
    Tm = np.vdot(Dm, apply_T(Dm, T_perm))

    def k_label(z: complex) -> int:
        """Momentum label from <T> = exp(-i 2 pi k / N)."""
        return int(round(-np.angle(z) * p.N / (2 * np.pi))) % p.N

    return {
        "norms": (float(n0), float(n1)),
        "energies": (float(E0), float(E1)),
        "residuals": (float(res0), float(res1)),
        "overlap": complex(overlap),
        "T_D0": complex(Texp0),
        "T_plus": complex(Tp),
        "T_minus": complex(Tm),
        "k_plus": k_label(Tp),
        "k_minus": k_label(Tm),
    }


def momentum_expectation(psi: np.ndarray, T_perm: np.ndarray) -> complex:
    """<psi|T|psi>.  A momentum eigenstate returns the phase e^{-iK};
    a state mixed inside a degenerate manifold returns |<T>| < 1 (B9)."""
    return complex(np.vdot(psi, apply_T(psi, T_perm)))
