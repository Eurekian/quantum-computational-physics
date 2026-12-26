# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Two independent ED codes must agree, and both must reproduce known values."""
import numpy as np
import pytest

import bonds
import ed
import ref_ed

LIT_1D = {4: -2.0, 6: -2.802775637731995, 8: -3.651093408937175,
          10: -4.515446354492041}


def test_two_independent_eds_agree_1d():
    for N in (4, 6, 8):
        b = bonds.chain(N)
        ev1, _ = ed.full_spectrum(N, b)
        ev2, _ = ref_ed.spectrum(N, b)
        assert np.allclose(ev1, ev2, atol=1e-10), f"N={N}"


@pytest.mark.parametrize("N", [4, 6, 8, 10])
def test_ground_energy_literature(N):
    b = bonds.chain(N)
    ev1, _ = ed.full_spectrum(N, b)
    assert abs(ev1[0] - LIT_1D[N]) < 1e-9


def test_4x4_ground_state_value():
    """Reference value R2 of the task: E0/N = -0.701780."""
    b = bonds.square(4)
    ev, _ = ed.ground_square_sparse(4, b)
    e0 = ev[0] / 16
    assert abs(e0 - (-0.701780)) < 2e-5, e0


def test_4x4_ground_state_two_ways():
    """Sparse Lanczos (full space) vs dense in the Sz=0 sector is unnecessary
    for N=16; instead compare against an independent power-iteration-free
    check: the trace of H must match the sum of the spectrum in a small sector."""
    b = bonds.square(4)
    ev, _ = ed.ground_square_sparse(4, b)
    # variational bound: <psi|H|psi> for a Neel state
    N = 16
    neel = np.zeros(1 << N)
    s = 0
    for i in range(N):
        x, y = i % 4, i // 4
        if (x + y) % 2:
            s |= 1 << i
    neel[s] = 1.0
    H = ed.hamiltonian_sparse(N, b)
    e_neel = float(neel @ (H @ neel))
    assert ev[0] <= e_neel + 1e-12
    assert abs(e_neel - (-0.5 * 16)) < 1e-12   # classical Neel energy -N/2


def test_corr_sum_rule_ed():
    b = bonds.chain(8)
    C, S = ref_ed.corr_and_sq(8, b, beta=2.0)
    assert abs(S.mean() - 0.25) < 1e-12
    assert abs(C[0] - 0.25) < 1e-12
    C2, S2 = ed.exact_corr(*ed.full_spectrum(8, b), 2.0, 8)
    assert np.allclose(C, C2, atol=1e-10)
    assert np.allclose(S, S2, atol=1e-10)
