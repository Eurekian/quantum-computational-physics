# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Check C4: loop invariants (n unchanged, n2 free), link integrity,
propagation closure and antiparallel-operator condition."""
import numpy as np
import pytest

import bonds
import sse_ctypes as sc


def _equilibrated(N, beta, seed=1, sweeps=600):
    eng = sc.SSEEngine(N, bonds.chain(N), beta, M0=16, seed=seed)
    for _ in range(sweeps):
        eng.sweep()
    return eng


@pytest.mark.parametrize("beta", [0.5, 2.0, 8.0])
def test_loop_does_not_change_n(beta):
    eng = _equilibrated(8, beta)
    for _ in range(200):
        n_before = eng.n
        n2_before = eng.n2
        n_after = eng.update_loop()
        assert n_after == n_before, "loop update changed n (necessary condition)"
        # n2 may (and should, sometimes) change; we only require it is consistent
        rc, msg = eng.check()
        assert rc == 0, msg


def test_n2_actually_moves():
    """If only diagonal updates ran, n2 would freeze at its initial value."""
    eng = _equilibrated(8, 4.0, sweeps=200)
    seen = set()
    for _ in range(400):
        eng.update_loop()
        seen.add(eng.n2)
    assert len(seen) > 3, f"n2 took only {len(seen)} values -> loops not traversing"


def test_check_passes_over_long_run():
    eng = _equilibrated(10, 4.0, sweeps=100)
    for k in range(500):
        eng.sweep()
        if k % 10 == 0:
            rc, msg = eng.check()
            assert rc == 0, f"iteration {k}: {msg}"


def test_link_table_integrity():
    """Each non-identity leg has exactly one partner; identity legs are unlinked."""
    eng = _equilibrated(8, 2.0)
    # link table is only valid right after a loop update
    eng.update_loop()
    rc, msg = eng.check()
    assert rc == 0, msg


def test_parallel_operator_detected():
    """With insertion allowed on parallel bonds the config becomes illegal."""
    eng = sc.SSEEngine(8, bonds.chain(8), 2.0, M0=16, seed=2, mutant="insert_parallel_ok")
    bad = False
    for _ in range(300):
        eng.sweep()
        if eng.check()[0] != 0:
            bad = True
            break
    assert bad, "C4 failed to detect an operator on a parallel bond"


def test_missing_spin_update_detected():
    eng = sc.SSEEngine(8, bonds.chain(8), 2.0, M0=16, seed=3, mutant="no_spin_update")
    bad = False
    for _ in range(400):
        eng.sweep()
        if eng.check()[0] != 0:
            bad = True
            break
    assert bad, "C4 failed to detect a missing spin update"



def test_links_valid_immediately_after_cutoff_growth():
    eng = sc.SSEEngine(8, bonds.chain(8), 4.0, M0=4, seed=1)
    for _ in range(50):
        before = eng.M
        eng.sweep()
        if eng.M > before:
            assert not np.any(eng.get_string()[before:])
            rc, msg = eng.check()  # no intervening update may rebuild links
            assert rc == 0, msg
            return
    pytest.fail("fixture did not grow the cutoff")


def test_ring_winding_moves_only_in_loop_updates():
    N = 8
    ring = bonds.chain(N)  # all bonds oriented i -> (i+1) % N
    eng = sc.SSEEngine(N, ring, 8.0, M0=128, seed=1)
    eng.set_adjust(False)

    def winding():
        spin = eng.get_sigma()
        start = spin.copy()
        current = np.zeros(N, dtype=int)
        for op in eng.get_string():
            if op & 1:
                b = (op >> 1) - 1
                i, j = ring[b]
                assert spin[i] == -spin[j]
                current[b] += spin[i]  # up spin moving in positive direction
                spin[i], spin[j] = spin[j], spin[i]
        np.testing.assert_array_equal(spin, start)
        assert np.all(current == current[-1]), current  # closed worldlines
        return int(current[-1])

    for _ in range(300):
        eng.sweep()
    visited = {winding()}
    loop_changes = n2_changes = 0
    for _ in range(1000):
        w = winding()
        eng.update_diag()
        assert winding() == w
        n, n2 = eng.n, eng.n2
        assert eng.update_loop() == n
        assert eng.err == 0
        w_new = winding()
        visited.add(w_new)
        loop_changes += w_new != w
        n2_changes += eng.n2 != n2
    print(f"loop winding changes={loop_changes}; sectors={sorted(visited)}; n2 changes={n2_changes}")
    assert {0, -1, 1} <= visited and loop_changes and n2_changes
