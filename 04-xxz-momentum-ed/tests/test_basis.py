# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Unit tests for src/basis.py (conventions, stage A).

Calibrated against the independent loop-based rotation of the lecture notes
(reference_ed.rot_ref) and against the N=4 orbit examples of slides pages
5/7/8 ({3,6,12,9} and {5,10}).
"""

from __future__ import annotations

from itertools import product
from math import comb

import numpy as np
import pytest

pytest.importorskip("src.basis", reason="src/basis.py not delivered yet")
from src.basis import (
    build_index,
    popcount,
    popcount_array,
    rot,
    rot_array,
    sector_states,
    sz_totals,
    translation_permutation,
)

from reference_ed import rot_ref

RNG = np.random.default_rng(20261012)


# ------------------------------------------------------------------ rot --
@pytest.mark.parametrize("N", [2, 3, 4, 5, 6, 8, 10])
def test_rot_matches_bit_move_definition(N):
    """rot(s, N, m) must move bit j to bit (j+m) mod N, nothing else."""
    for _ in range(40):
        s = int(RNG.integers(0, 2**N))
        m = int(RNG.integers(0, N))
        r = rot(s, N, m)
        assert popcount(r) == popcount(s), "rotation must preserve Sz sector"
        for j in range(N):
            assert ((r >> ((j + m) % N)) & 1) == ((s >> j) & 1)


@pytest.mark.parametrize("N", [2, 3, 4, 6, 8, 16])
def test_rot_roundtrip(N):
    for _ in range(40):
        s = int(RNG.integers(0, 2**N))
        m = int(RNG.integers(0, N))
        assert rot(rot(s, N, m), N, N - m) == s
        assert rot(rot(s, N, m), N, -m) == s, "negative shifts must undo"


def test_rot_agrees_with_independent_reference():
    for N in (2, 3, 4, 6, 8, 12):
        for _ in range(80):
            s = int(RNG.integers(0, 2**N))
            m = int(RNG.integers(0, N))
            assert rot(s, N, m) == rot_ref(s, N, m)


def test_rot_N4_slide_orbits():
    """Slide page 5/7: orbit of |0011> = 3 is {3, 6, 12, 9}; |0101> = 5 is {5, 10}."""
    assert [rot(3, 4, m) for m in range(4)] == [3, 6, 12, 9]
    assert [rot(5, 4, m) for m in range(4)] == [5, 10, 5, 10]
    assert rot(9, 4, 1) == 3  # closes the cycle


def test_rot_array_matches_rot():
    for N in (4, 6, 8):
        s = RNG.integers(0, 2**N, size=100)
        for m in (0, 1, 2, N - 1):
            np.testing.assert_array_equal(rot_array(s, N, m),
                                          np.array([rot(int(x), N, m) for x in s]))


# ------------------------------------------------------------- popcount --
def test_popcount():
    assert popcount(0) == 0
    assert popcount(0b1011) == 3
    assert popcount(2**16 - 1) == 16
    np.testing.assert_array_equal(popcount_array(np.array([0, 3, 7, 2**8])), [0, 2, 3, 1])


# --------------------------------------------------------- sector states --
@pytest.mark.parametrize("N,n_up", [(2, 1), (4, 2), (6, 3), (8, 4), (10, 5), (12, 6), (16, 8)])
def test_sector_states_dimensions(N, n_up):
    st = sector_states(N, n_up)
    assert len(st) == comb(N, n_up)
    assert np.issubdtype(st.dtype, np.integer)
    assert np.all(np.diff(st) > 0), "states must be strictly ascending"
    assert all(popcount(int(s)) == n_up for s in st)
    assert int(st[0]) == (1 << n_up) - 1  # first combination


def test_sector_states_N16_Sz0_is_12870():
    assert len(sector_states(16, 8)) == 12870


def test_sector_states_sum_all_sectors_N16():
    total = sum(len(sector_states(16, n)) for n in range(17))
    assert total == 65536


def test_build_index_lookup():
    st = sector_states(6, 3)
    idx = build_index(st)
    assert len(idx) == len(st)
    for i, s in enumerate(st):
        assert idx[int(s)] == i


# ------------------------------------------------------- translation T --
@pytest.mark.parametrize("N,n_up", [(4, 2), (6, 3), (8, 4), (10, 5), (16, 8)])
def test_translation_permutation_is_permutation(N, n_up):
    st = sector_states(N, n_up)
    idx = build_index(st)
    T = translation_permutation(st, idx, N)
    assert np.array_equal(np.sort(T), np.arange(len(st))), "T must be a bijection in-sector"


@pytest.mark.parametrize("N,n_up", [(4, 2), (6, 3), (8, 4), (16, 8)])
def test_T_to_the_N_is_identity_exactly(N, n_up):
    """C06: T^N = identity in EXACT integer arithmetic (not 1e-15)."""
    st = sector_states(N, n_up)
    idx = build_index(st)
    T = translation_permutation(st, idx, N)
    p = np.arange(len(st))
    for _ in range(N):
        p = T[p]
    np.testing.assert_array_equal(p, np.arange(len(st)))


@pytest.mark.parametrize("N,n_up", [(4, 2), (6, 3), (8, 4)])
def test_orbit_cycle_lengths_divide_N(N, n_up):
    st = sector_states(N, n_up)
    idx = build_index(st)
    T = translation_permutation(st, idx, N)
    for i in range(0, len(st), max(1, len(st) // 32)):
        p, length = T[i], 1
        while p != i:
            p, length = T[p], length + 1
        assert N % length == 0, "orbit length must divide N (Lagrange)"


def test_translation_permutation_matches_rot():
    N, n_up = 6, 3
    st = sector_states(N, n_up)
    idx = build_index(st)
    T = translation_permutation(st, idx, N)
    for i, s in enumerate(st):
        assert T[i] == idx[rot_ref(int(s), N, 1)]


# ----------------------------------------------------------------- Sz ----
def test_sz_totals():
    N = 6
    st = sector_states(N, 3)
    sz = sz_totals(N, st)
    assert sz.dtype == np.float64
    np.testing.assert_allclose(sz, np.zeros(len(st)))  # n_up = N/2 -> Sz = 0
    st1 = sector_states(N, 2)
    np.testing.assert_allclose(sz_totals(N, st1), np.full(len(st1), -1.0))
