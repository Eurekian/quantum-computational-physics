# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import numpy as np
import pytest

import bonds


def test_chain_counts():
    for N in (4, 8, 10, 32):
        b = bonds.chain(N)
        assert b.shape == (N, 2)
        bonds.validate(N, b)
        # each site has degree 2
        deg = np.bincount(b.ravel(), minlength=N)
        assert (deg == 2).all()


def test_square_counts():
    for L in (3, 4, 8):
        b = bonds.square(L)
        assert b.shape == (2 * L * L, 2), "2D must have 2N bonds"
        bonds.validate(L * L, b)
        deg = np.bincount(b.ravel(), minlength=L * L)
        assert (deg == 4).all()


def test_square_specific_bonds():
    b = bonds.square(4)
    s = {(min(int(i), int(j)), max(int(i), int(j))) for i, j in b}
    assert len(s) == 32
    assert (0, 1) in s and (0, 4) in s and (0, 3) in s and (0, 12) in s


def test_no_self_bonds():
    for N in (8, 10):
        b = bonds.chain(N)
        assert (b[:, 0] != b[:, 1]).all()
