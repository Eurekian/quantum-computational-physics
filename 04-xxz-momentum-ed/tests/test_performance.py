# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Performance and memory budgets for N=16 (conventions).

Budgets are enforced with ~5x slack over the PLAN estimates so the suite
does not flake on a loaded machine, while still catching order-of-magnitude
[PERF] regressions:

  | item                          | PLAN estimate | enforced budget |
  |-------------------------------|---------------|-----------------|
  | build_hamiltonian (Sz=0)      |  ~1 s         |  15 s           |
  | orbit_data (12870 states)     |  ~1 s         |  60 s           |
  | build_Y                       |  ~1 s         |  15 s           |
  | one H_k build (j-loop)        |  <1 s         |   5 s           |
  | eigvalsh per 810-block        |  0.5-2 s      |  30 s           |
  | eigsh(12870, nev=6)           |  2-10 s       | 180 s           |
  | Y dtype                       |  float64      |  float64        |
  | Y nbytes                      |  83.4 MB      | < 100 MB        |
  | tracemalloc peak (blocks)     |  ~95-180 MB   | < 400 MB        |

Numbers are printed in the test report line for the TEST_REPORT tables.
"""

from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pytest

pytest.importorskip("src.symmetry", reason="src/symmetry.py not delivered yet")
from src.basis import build_index, sector_states
from src.hamiltonian import build_hamiltonian
from src.params import Params
from src.solvers import ground_state_u1
from src.symmetry import build_A, build_Y, build_momentum_block, momentum_reps, orbit_data

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def n16_setup():
    N = 16
    t0 = time.perf_counter()
    st = sector_states(N, 8)
    idx = build_index(st)
    t_sector = time.perf_counter() - t0

    t0 = time.perf_counter()
    H = build_hamiltonian(Params(N=N), st, idx)
    t_H = time.perf_counter() - t0

    t0 = time.perf_counter()
    od = orbit_data(st, N)
    t_orbit = time.perf_counter() - t0
    return N, st, idx, H, od, {"sector": t_sector, "H": t_H, "orbit": t_orbit}


def test_setup_timings(n16_setup):
    N, st, idx, H, od, times = n16_setup
    assert times["H"] < 15.0, f"[PERF] H build took {times['H']:.1f}s (budget 15s)"
    assert times["orbit"] < 60.0, f"[PERF] orbit_data took {times['orbit']:.1f}s (budget 60s)"
    print(f"\n[perf] sector={times['sector']:.2f}s H={times['H']:.2f}s "
          f"orbit={times['orbit']:.2f}s  nnz={H.nnz}")


def test_H_memory_footprint(n16_setup):
    N, st, idx, H, od, _ = n16_setup
    nbytes = H.data.nbytes + H.indices.nbytes + H.indptr.nbytes
    assert nbytes < 50e6, f"[PERF] sparse H larger than expected: {nbytes/1e6:.1f} MB"
    assert H.nnz < 5e5


def test_Y_dtype_and_size(n16_setup):
    N, st, idx, H, od, _ = n16_setup
    kept_idx, R_kept = momentum_reps(od, 0, N)
    reps = od.reps[kept_idx]
    t0 = time.perf_counter()
    Y = build_Y(H, reps, idx)
    dt = time.perf_counter() - t0
    assert Y.dtype == np.float64, f"[PERF] Y must be float64 (got {Y.dtype})"
    assert Y.shape == (len(st), len(reps))
    assert Y.nbytes < 100e6, f"[PERF] Y bigger than 100 MB: {Y.nbytes/1e6:.1f} MB"
    assert dt < 15.0, f"[PERF] build_Y took {dt:.1f}s"
    print(f"\n[perf] build_Y {dt:.2f}s, dtype {Y.dtype}, "
          f"{Y.nbytes/1e6:.1f} MB ({Y.shape[0]}x{Y.shape[1]})")


def test_block_build_and_eigvalsh_timing(n16_setup):
    N, st, idx, H, od, _ = n16_setup
    kept_idx, R_kept = momentum_reps(od, 0, N)
    reps = od.reps[kept_idx]
    Y = build_Y(H, reps, idx)
    t0 = time.perf_counter()
    A = build_A(reps, N, idx)
    Hk = build_momentum_block(A, Y, R_kept, 0, N)
    t_block = time.perf_counter() - t0
    assert t_block < 5.0, f"[PERF] single block build {t_block:.1f}s"
    t0 = time.perf_counter()
    w = np.linalg.eigvalsh(Hk)
    t_eig = time.perf_counter() - t0
    assert t_eig < 30.0, f"[PERF] eigvalsh(810) took {t_eig:.1f}s"
    assert A.dtype == np.int32 and Hk.dtype == np.complex128
    print(f"\n[perf] block build {t_block:.2f}s + eigvalsh {t_eig:.2f}s "
          f"(dim {Hk.shape[0]}, E0(k=0)={w[0]:.12f})")


def test_eigsh_12870_timing(n16_setup):
    N, st, idx, H, od, _ = n16_setup
    t0 = time.perf_counter()
    evals, evecs, resid = ground_state_u1(Params(N=N), st, idx, H, nev=6, seed=0)
    dt = time.perf_counter() - t0
    assert dt < 180.0, f"[PERF] eigsh(12870) took {dt:.1f}s"
    print(f"\n[perf] eigsh(12870, nev=6) {dt:.1f}s, E0={evals[0]:.12f}, "
          f"max residual={resid.max():.1e}")


def test_peak_memory_during_16_blocks(n16_setup):
    """Build all 16 blocks sequentially (keep only eigenvalues): tracemalloc
    peak must stay within ~2x of the PLAN 95-180 MB envelope."""
    N, st, idx, H, od, _ = n16_setup
    tracemalloc.start()
    mins = []
    for k in range(N):
        kept_idx, R_kept = momentum_reps(od, k, N)
        reps = od.reps[kept_idx]
        A = build_A(reps, N, idx)
        Y = build_Y(H, reps, idx)
        Hk = build_momentum_block(A, Y, R_kept, k, N)
        mins.append(np.linalg.eigvalsh(Hk)[0])
        del Y, Hk, A
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"\n[perf] 16-block sweep: tracemalloc peak {peak/1e6:.1f} MB "
          f"(current {current/1e6:.1f} MB), E0={min(mins):.12f}")
    assert peak < 400e6, f"[PERF] peak memory {peak/1e6:.0f} MB exceeds 400 MB budget"
    assert min(mins) == pytest.approx(-7.142296360617, abs=1e-9)
