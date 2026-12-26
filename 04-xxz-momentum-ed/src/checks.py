# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Check registry: every numerical claim of the algorithm step an independent,
non-trivial verification (model definition: "a check that would still pass
with a wrong H is not a check").

Each ``cXX`` function returns a :class:`CheckResult` carrying the five
required fields (what / expected / measured / conclusion / error class) so
``write_checks_md`` can assemble results/CHECKS.md directly.

Check -> error-class map (conventions):
  C01 asymmetric construction         C10 phase direction k <-> -k (B3)
  C02 U(1) sector leakage             C11 missing J2 bonds (M2)
  C03 double-counted bonds (N=2)      C12 H / dimer / momentum diagnosis
  C04 sign, Delta, missing bonds      C13 wrong state choice or observable
  C05 [H,T] != 0 (single-bond error)  C14 correlator implementation
  C06 non-cyclic rot (B5)             C15 Zeeman sign / Sz units
  C07 orbit or (kR)%N bookkeeping     C16 full ED chain, BC parity
  C08 one-sided normalisation (B1)    C17 final numeric sentinel
  C09 missing normalisation (B1 blind spot)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix

from .basis import build_index, sector_states, translation_permutation
from .hamiltonian import build_hamiltonian
from .observables import (corr_C, corr_szsz, dimer_analysis, local_mag_x,
                          local_mag_z)
from .params import Params
from .solvers import (block_spectrum, ground_energy_vs_sz, ground_state_u1,
                      reconstruct_state, apply_T)
from .symmetry import (block_dims, build_A, build_momentum_block, build_Y,
                       hermiticity_defect, momentum_reps, orbit_data)

__all__ = ["REFERENCE", "CheckResult", "run_checks", "write_checks_md",
           "ALL_CHECK_IDS"]

# ---------------------------------------------------------------------------
# Reference numbers (conventions / lecture notes appendix D)
# ---------------------------------------------------------------------------
REFERENCE: dict[str, float | list] = {
    "N16_full_dim": 65536.0,
    "N16_sz0_dim": 12870,
    "N16_orbits": 810,
    "N16_dims_per_k": [810, 800, 808, 800, 809, 800, 808, 800, 810, 800, 808,
                       800, 809, 800, 808, 800],
    "E0_J20": -7.142296360617,
    "E0_per_N_J20": -0.446393522539,
    "E0_thermo_limit": 0.25 - np.log(2.0),           # 1/4 - ln 2
    "E0_J205": -6.0,                                  # = -3N/8 exactly
    "E0k_J20": [-7.142296360617, -6.523407057381, -5.990986862925,
                -5.615175597943, -5.451965667672, -5.525353086774,
                -5.823231143333, -6.298652725459, -6.872106678366,
                -6.298652725459, -5.823231143333, -5.525353086774,
                -5.451965667672, -5.615175597943, -5.990986862925,
                -6.523407057381],
    "E0k_J205": [-6.000000000000, -5.655208934635, -5.452760304100,
                 -5.195284120118, -5.000000000000, -5.183968216594,
                 -5.470824883826, -5.610665882775, -6.000000000000,
                 -5.610665882774, -5.470824883826, -5.183968216594,
                 -5.000000000000, -5.195284120118, -5.452760304100,
                 -5.655208934635],
    "N4_heisenberg_E0": -2.0,
    "N2_spectrum": [-0.75, 0.25, 0.25, 0.25],
    "dimer_overlap_N16": 7.8125e-3,          # 2^(1-N/2)
    "dimer_T_N16": 0.0078125,
    "h_sat_J20": 2.0,
    "h_sat_J205": 2.236236822958,
    "spin_gap_J20": 0.270189682250,
    "spin_gap_J205": 0.285717141070,
    "E1_minus_E0_J20": 0.270189682250,       # SU(2) triplet: equal gaps
    "E1_minus_E0_J205": 0.0,                 # MG degeneracy
    "J2scan_pi_energy_at_0p6": -6.097524026962,  # see verification notes: label k=0
}

ALL_CHECK_IDS = [f"C{i:02d}" for i in range(1, 18)]


@dataclass
class CheckResult:
    name: str          # C01 hermiticity (H)
    what: str          # what is being checked
    error_class: str   # which class of errors it targets
    expected: str
    measured: str
    passed: bool
    note: str = field(default="")


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------
def _sector(N: int, J2: float = 0.0, delta: float = 1.0):
    p = Params(N=N, J2=J2, delta=delta)
    states = sector_states(N, N // 2)
    index = build_index(states)
    H = build_hamiltonian(p, states, index)
    return p, states, index, H


def _block_data(p, states, index, H):
    """Per-k (eigenvalues, lowest eigenvector) using the full-orbit cache."""
    N = p.N
    od = orbit_data(states, N)
    Y = build_Y(H, od.reps, index)
    A = build_A(od.reps, N, index)
    out = []
    for k in range(N):
        kept, Rk = momentum_reps(od, k, N)
        Hk = build_momentum_block(A[kept], Y[:, kept], Rk, k, N)
        w, v = np.linalg.eigh(Hk)
        out.append((od, kept, Rk, k, w, v[:, 0].copy()))  # copy: drop the full v
    return od, out


def _perm_matrix(T_perm) -> csr_matrix:
    D = len(T_perm)
    return csr_matrix((np.ones(D), (T_perm, np.arange(D))), shape=(D, D))


def _fmt(x: float, nd: int = 12) -> str:
    return f"{x:.{nd}g}"


# ---------------------------------------------------------------------------
# checks 1 & 2 (mandatory): small-size analytics + translation invariance
# ---------------------------------------------------------------------------
def c01_hermiticity_H(p: Params) -> CheckResult:
    _, states, index, H = _sector(p.N)
    d = float(abs(H - H.T).max())
    return CheckResult(
        "C01 hermiticity (H)", f"max|H - H^dag| in Sz=0 sector, N={p.N}",
        "asymmetric construction / missing transpose of flip terms",
        "0 (<= 1e-13)", _fmt(d, 3), d <= 1e-13,
        "real symmetric CSR by construction" if d <= 1e-13 else "ASYMMETRIC",
    )


def c02_u1_conservation(p: Params) -> CheckResult:
    _, states, index, H = _sector(p.N)
    coo = H.tocoo()
    pc = np.bitwise_count(states)
    ok = bool((pc[coo.row] == pc[coo.col]).all())
    return CheckResult(
        "C02 U(1) conservation", "every nnz of H stays inside the Sz sector",
        "flip terms crossing sectors / wrong sector list",
        "all nnz same popcount", "violations = 0" if ok else "violations > 0",
        ok, "")


def c03_N2_spectrum(p: Params) -> CheckResult:
    N, J1 = 2, p.J1
    full = np.zeros((4, 4))
    for nup in range(3):
        st = sector_states(N, nup)
        ix = build_index(st)
        H = build_hamiltonian(Params(N=N, J1=J1, J2=0.0), st, ix).toarray()
        for a, sa in enumerate(st):
            for b, sb in enumerate(st):
                full[sa, sb] = H[a, b]
    ev = np.sort(np.linalg.eigvalsh(full))
    ref = np.array(REFERENCE["N2_spectrum"]) * J1
    dev = float(np.abs(ev - ref).max())
    return CheckResult(
        "C03 N=2 spectrum", "full 4x4 spectrum of H = J1 S0.S1",
        "bond double counting (N=2: (0,1)=(1,0)); overall coupling scale",
        "{-0.75 J1, +0.25 J1 x3}", f"{_fmt(ev[0])}, {_fmt(ev[-1])}; dev {_fmt(dev, 2)}",
        dev <= 1e-12,
        "no-dedup mutant would give {-1.5, +0.5 x3}")


def c04_N4_heisenberg(p: Params) -> CheckResult:
    _, states, index, H = _sector(4, J2=0.0)
    e0 = float(np.linalg.eigvalsh(H.toarray())[0])
    ref = REFERENCE["N4_heisenberg_E0"] * p.J1
    return CheckResult(
        "C04 N=4 Heisenberg E0", "ground energy of the N=4 ring (J2=0, Delta=1)",
        "sign errors, missing Delta, missing bonds (M1/M3)",
        f"-2 J1 = {_fmt(ref)}", _fmt(e0), abs(e0 - ref) <= 1e-12, "")


def c05_commutator_HT(p: Params) -> CheckResult:
    _, states, index, H = _sector(p.N)
    Tp = translation_permutation(states, index, p.N)
    P = _perm_matrix(Tp)
    d = float(abs(H @ P - P @ H).max())
    return CheckResult(
        "C05 [H,T] = 0", f"sparse conjugation with the T permutation, N={p.N}",
        "single-bond sign error / wrong J1-J2 bond tables / rot mismatch",
        "0 (<= 1e-13)", _fmt(d, 3), d <= 1e-13,
        "flipping the sign of bond (0,1) breaks this immediately")


def c06_TN_identity(p: Params) -> CheckResult:
    states = sector_states(p.N, p.N // 2)
    index = build_index(states)
    Tp = translation_permutation(states, index, p.N)
    Tn = np.arange(len(states))
    for _ in range(p.N):
        Tn = Tn[Tp]
    ok = bool((Tn == np.arange(len(states))).all())
    return CheckResult(
        "C06 T^N = identity", "integer power of the T permutation (EXACT arithmetic)",
        "non-cyclic rot (s >> 1 truncation, B5)",
        "exact equality", "exact equality" if ok else "T^N != identity", ok,
        "integer permutations must match bit-for-bit, not 1e-15")


# ---------------------------------------------------------------------------
# momentum-block checks (mandatory task 3)
# ---------------------------------------------------------------------------
def c07_dim_sum_and_reference(p: Params) -> CheckResult:
    states = sector_states(16, 8)
    od = orbit_data(states, 16)
    dims = block_dims(od, 16)
    ref = np.array(REFERENCE["N16_dims_per_k"])
    ok = bool((dims == ref).all() and dims.sum() == REFERENCE["N16_sz0_dim"]
              and len(od.reps) == REFERENCE["N16_orbits"])
    return CheckResult(
        "C07 sum_k dim_k = dim + per-k reference",
        "N=16 Sz=0: block dims 810,800,808,... and their sum",
        "missing/duplicated representatives; forgotten (kR)%N==0 filter (B4)",
        "sum = 12870, sequence as in appendix D",
        f"sum = {int(dims.sum())}, match = {bool((dims == ref).all())}", ok,
        "necessary but NOT sufficient: blind to normalisation/phase errors")


def c08_hermiticity_Hk(p: Params) -> CheckResult:
    _, states, index, H = _sector(16)
    od = orbit_data(states, 16)
    Y = build_Y(H, od.reps, index)
    A = build_A(od.reps, 16, index)
    worst = 0.0
    for k in range(16):
        kept, Rk = momentum_reps(od, k, 16)
        Hk = build_momentum_block(A[kept], Y[:, kept], Rk, k, 16)
        worst = max(worst, hermiticity_defect(Hk))
    return CheckResult(
        "C08 H_k hermiticity (all k)", "max|H_k - H_k^dag| over the 16 blocks",
        "one-sided normalisation (B1: the ONLY variant breaking Hermiticity)",
        "<= 1e-13 for every k", _fmt(worst, 3), worst <= 1e-13,
        "blind to overall-factor errors - C09/C17 must accompany it")


def c09_block_vs_full_ed(N=6) -> CheckResult:
    Ns = [N] if isinstance(N, int) else list(N)
    worst = 0.0
    details = []
    for N in Ns:
        p, states, index, H = _sector(N)
        ref = np.sort(np.linalg.eigvalsh(H.toarray()))
        od, blocks = _block_data(p, states, index, H)
        union = np.sort(np.concatenate([w for *_ , w, _ in blocks]))
        dev = float(np.abs(union - ref).max()) if len(union) == len(ref) else np.inf
        worst = max(worst, dev)
        details.append(f"N={N}: {len(union)}/{len(ref)} values, dev {_fmt(dev, 2)}")
    return CheckResult(
        "C09 block spectra vs sector ED", "; ".join(details),
        "missing/extra normalisation factor (B1 blind spot: Hermiticity passes)",
        "every eigenvalue matches the direct ED to <= 1e-10",
        f"max dev {_fmt(worst, 3)}", worst <= 1e-10,
        "N=6 mixes orbit lengths R in {6,2}: the natural whetstone for sqrt(Ra Rb)")


def c10_T_eigenvalue_per_block(N=6) -> CheckResult:
    """Per-block momentum label on the PRODUCTION reconstruct_state output.

    Two detection modes (cross-check note):
      * a consistent phase-direction error in the production path shows up as
        <T> = e^{+iK} instead of e^{-iK} (the reconstructed vector carries
        the production phases, so the label follows the code, not the math);
      * a ONE-SIDED flip (e.g. mutant injected in build_A only) leaves <T>
        correct (reconstruct_state re-imposes its own phase) but the state
        is no longer an H eigenstate - caught by the energy residual
        ||H psi - E psi||, which is therefore part of this check.
    """
    Ns = [N] if isinstance(N, int) else list(N)
    worst_T = 0.0
    worst_H = 0.0
    details = []
    for N in Ns:
        p, states, index, H = _sector(N)
        Tp = translation_permutation(states, index, N)
        od, blocks = _block_data(p, states, index, H)
        for od, kept, Rk, k, w, v0 in blocks:
            psi = reconstruct_state(v0, od.reps[kept], Rk, k, N, index, len(states))
            lam = np.exp(-2j * np.pi * k / N)
            worst_T = max(worst_T, float(np.linalg.norm(apply_T(psi, Tp) - lam * psi)))
            worst_H = max(worst_H, float(np.linalg.norm(H @ psi - w[0] * psi)))
        details.append(f"N={N}")
    worst = max(worst_T, worst_H)
    return CheckResult(
        "C10 per-block T eigenvalue",
        f"{'; '.join(details)}: ||T psi - e^(-iK) psi|| and ||H psi - E psi|| "
        "on the production reconstruct_state output",
        "phase direction reversed (B3) / A built with rot(+j) (M11); "
        "energies and dimensions stay correct, ONLY this check sees it",
        "<= 1e-10 for both residuals",
        f"T-res {_fmt(worst_T, 3)}, H-res {_fmt(worst_H, 3)}", worst <= 1e-10,
        "H-residual also catches one-sided A/phase mutants that <T> alone "
        "cannot see (reconstruct_state re-imposes its own phase)")


def c11_mg_energy(N_list=(8, 10, 12)) -> CheckResult:
    worst = 0.0
    rows = []
    for N in N_list:
        p, states, index, H = _sector(N, J2=0.5)
        evals, _, res = ground_state_u1(p, states, index, H, nev=2)
        exact = -3 * N / 8
        worst = max(worst, abs(evals[0] - exact), float(res.max()))
        rows.append(f"N={N}: {evals[0]:.12f} vs {-exact:.1f}")
    return CheckResult(
        "C11 Majumdar-Ghosh energy", "; ".join(rows) + " (E0 = -3N/8 J1)",
        "dropped J2 bonds (M2): small-N ED comparisons miss it identically; "
        "also catches missing Delta / wrong overall factors",
        "<= 1e-10 for N=8,10,12", _fmt(worst, 3), worst <= 1e-10, "")


def c12_dimer_states(N=16) -> CheckResult:
    p, states, index, H = _sector(N, J2=0.5)
    Tp = translation_permutation(states, index, N)
    r = dimer_analysis(p, H, states, index, Tp)
    ok = (r["residuals"][0] <= 1e-12 and r["residuals"][1] <= 1e-12
          and abs(abs(r["overlap"]) - REFERENCE["dimer_overlap_N16"]) <= 1e-10
          and abs(abs(r["T_D0"]) - REFERENCE["dimer_T_N16"]) <= 1e-8
          and abs(abs(r["T_plus"]) - 1) <= 1e-10
          and abs(abs(r["T_minus"]) - 1) <= 1e-10)
    measured = (f"res {r['residuals'][0]:.1e}/{r['residuals'][1]:.1e}, "
                f"overlap {abs(r['overlap']):.6e}, |T_D0| {abs(r['T_D0']):.7f}, "
                f"T_pm {r['T_plus'].real:+.6f}/{r['T_minus'].real:+.6f} "
                f"(k = {r['k_plus']}, {r['k_minus']})")
    return CheckResult(
        "C12 dimer eigenstates", "N=16 MG: H|D> = E|D> residual, overlap, <T> diagnostics",
        "H errors / wrong dimer construction / degenerate-momentum misdiagnosis",
        "res <= 1e-12; <D0|D1> = 7.8125e-3; |<T>| = 0.0078125 (not a phase); "
        "(D0+-D1)/sqrt2 -> +-1, momenta {0, pi}",
        measured, ok,
        "D0/D1 are NOT momentum eigenstates; only the +- combinations are")


def c13_magnetization_zero(p: Params) -> CheckResult:
    worst = 0.0
    rows = []
    for J2 in (0.0, 0.5):
        pp, states, index, H = _sector(16, J2=J2)
        od, blocks = _block_data(pp, states, index, H)
        od_k, kept, Rk, k, w, v0 = blocks[0]        # k = 0 block ground state
        psi = reconstruct_state(v0, od_k.reps[kept], Rk, 0, 16, index, len(states))
        mz = np.abs(local_mag_z(psi, states, 16)).max()
        mx = np.abs(local_mag_x(psi, states, 16)).max()
        worst = max(worst, float(mz), float(mx))
        rows.append(f"J2={J2}: {mz:.1e}/{mx:.1e}")
    return CheckResult(
        "C13 pointwise magnetisation zero", "; ".join(rows) + " (|<Sz_i>| / |<Sx_i>|)",
        "wrong state choice (degenerate Lanczos mixing) or observable bugs",
        "<= 1e-10 (SU(2) singlet; SU(2) singlet symmetry)", _fmt(worst, 3),
        worst <= 1e-10, "state taken from the unique k=0 block ground state")


def c14_correlator_sumrules(p: Params) -> CheckResult:
    _, states, index, H = _sector(16, J2=0.0, delta=1.0)
    od, blocks = _block_data(Params(N=16, J2=0.0), states, index, H)
    od_k, kept, Rk, k, w, v0 = blocks[0]
    psi = reconstruct_state(v0, od_k.reps[kept], Rk, 0, 16, index, len(states))
    C = corr_C(psi, states, 16)
    szsz = corr_szsz(psi, states, 16)
    s = abs(float(C.sum()))
    d1 = float(np.abs(szsz - C / 3.0).max())
    _, states5, index5, H5 = _sector(16, J2=0.0, delta=0.5)
    od5, blocks5 = _block_data(Params(N=16, J2=0.0, delta=0.5), states5, index5, H5)
    o5, k5, R5, _k, w5, v05 = blocks5[0]
    psi5 = reconstruct_state(v05, o5.reps[k5], R5, 0, 16, index5, len(states5))
    C5 = corr_C(psi5, states5, 16)
    szsz5 = corr_szsz(psi5, states5, 16)
    d05 = float(np.abs(szsz5 - C5 / 3.0).max())
    ok = s <= 1e-12 and d1 <= 1e-12 and d05 > 1e-3
    return CheckResult(
        "C14 correlator sum rules",
        "sum_r C(r) (singlet rule, Delta=1); <SzSz> = C/3 at Delta=1; "
        "identity broken at Delta=0.5",
        "correlator implementation errors / wrong state",
        f"sum = 0 (<=1e-12); SU(2) identity diff <= 1e-12; Delta=0.5 diff ~ 3.6e-2",
        f"sum {_fmt(s, 2)}; Delta=1 diff {_fmt(d1, 2)}; Delta=0.5 diff {_fmt(d05, 4)}",
        ok, "at Delta=0.5 the state is not an SU(2) singlet, sum_r C(r) != 0 is physical")


def c15_hs_saturation(p: Params) -> CheckResult:
    rows = []
    ok = True
    sz_list = list(range(-8, 9))               # integer Sz sectors (N=16)
    for J2, ref in ((0.0, REFERENCE["h_sat_J20"]),
                    (0.5, REFERENCE["h_sat_J205"])):
        E = ground_energy_vs_sz(Params(N=16, J2=J2), 16, sz_list)
        Esat = E[8.0]
        hsat = max((Esat - E[sz]) / (8.0 - sz) for sz in sz_list if sz < 8.0)
        dev = abs(hsat - ref)
        ok &= dev <= 1e-7
        rows.append(f"J2={J2}: {hsat:.12f} (ref {ref})")
    return CheckResult(
        "C15 saturation field", "; ".join(rows),
        "Zeeman sign error / Sz without the 1/2 (h_sat doubled or curve flipped)",
        "h_sat = 2.0 (J2=0) and 2.236236822958 (J2=0.5)",
        "; ".join(rows), ok, "m(h) = argmin_Sz [E0(Sz) - h Sz]/N, saturation at Sz = N/2")


def c16_free_fermion(N_list=(8, 10, 12)) -> CheckResult:
    worst = 0.0
    rows = []
    for N in N_list:
        p = Params(N=N, J2=0.0, delta=0.0)
        best = None
        for nup in (N // 2 - 1, N // 2, N // 2 + 1):
            st = sector_states(N, nup)
            ix = build_index(st)
            H = build_hamiltonian(p, st, ix)
            ev, _, _ = ground_state_u1(p, st, ix, H, nev=1)
            if best is None or ev[0] < best:
                best = float(ev[0])
        # analytic: eps_k = J1 cos k, both BC grids, M in {N/2-1, N/2, N/2+1}
        ff = None
        for M in (N // 2 - 1, N // 2, N // 2 + 1):
            for half in (False, True):
                n = np.arange(N) + (0.5 if half else 0.0)
                E = np.sort(np.cos(2 * np.pi * n / N))[:M].sum()
                if ff is None or E < ff[0]:
                    ff = (float(E), M, "APBC" if half else "PBC")
        dev = abs(best - ff[0])
        worst = max(worst, dev)
        rows.append(f"N={N}: ED {best:.10f} vs FF {ff[0]:.10f} (M={ff[1]}, {ff[2]})")
    return CheckResult(
        "C16 free fermion (Delta=0)", "; ".join(rows),
        "full ED chain in the Delta=0 limit; boundary-condition/parity handling",
        "<= 1e-10 (Jordan-Wigner: eps_k = J1 cos k, PBC vs APBC取较低者)",
        f"max dev {_fmt(worst, 2)}", worst <= 1e-10, "")


def c17_reference_E0k(p: Params) -> CheckResult:
    rows = []
    ok = True
    for J2, key in ((0.0, "E0k_J20"), (0.5, "E0k_J205")):
        _, states, index, H = _sector(16, J2=J2)
        od = orbit_data(states, 16)
        Y = build_Y(H, od.reps, index)
        A = build_A(od.reps, 16, index)
        e0k = []
        for k in range(16):
            kept, Rk = momentum_reps(od, k, 16)
            Hk = build_momentum_block(A[kept], Y[:, kept], Rk, k, 16)
            e0k.append(block_spectrum(Hk)[0])
        dev = float(np.abs(np.array(e0k) - np.array(REFERENCE[key])).max())
        ok &= dev <= 1e-9
        rows.append(f"J2={J2}: max|dE0(k)| = {dev:.2e} over 16 k")
    return CheckResult(
        "C17 N=16 E0(k) reference table", "; ".join(rows),
        "final numeric sentinel: any H / normalisation / phase / labelling error",
        "all 32 values match appendix D to <= 1e-9",
        "; ".join(rows), ok, "")


# ---------------------------------------------------------------------------
# registry / output
# ---------------------------------------------------------------------------
def _build_registry() -> dict[str, callable]:
    p16 = Params(N=16)
    return {
        "C01": lambda: c01_hermiticity_H(p16),
        "C02": lambda: c02_u1_conservation(p16),
        "C03": lambda: c03_N2_spectrum(p16),
        "C04": lambda: c04_N4_heisenberg(p16),
        "C05": lambda: c05_commutator_HT(p16),
        "C06": lambda: c06_TN_identity(p16),
        "C07": lambda: c07_dim_sum_and_reference(p16),
        "C08": lambda: c08_hermiticity_Hk(p16),
        "C09": lambda: c09_block_vs_full_ed((4, 6, 8)),
        "C10": lambda: c10_T_eigenvalue_per_block((4, 6, 8)),
        "C11": lambda: c11_mg_energy((8, 10, 12)),
        "C12": lambda: c12_dimer_states(16),
        "C13": lambda: c13_magnetization_zero(p16),
        "C14": lambda: c14_correlator_sumrules(p16),
        "C15": lambda: c15_hs_saturation(p16),
        "C16": lambda: c16_free_fermion((8, 10, 12)),
        "C17": lambda: c17_reference_E0k(p16),
    }


def run_checks(which: list[str] | None = None) -> list[CheckResult]:
    reg = _build_registry()
    ids = list(which) if which else list(reg)
    out = []
    for cid in ids:
        key = cid.upper()
        if key not in reg:
            raise ValueError(f"unknown check id {cid!r}")
        out.append(reg[key]())
    return out


def write_checks_md(results: list[CheckResult], path: str) -> None:
    lines = [
        "# CHECKS - benchmark suite verification list",
        "",
        "Every row states: what is checked, which class of errors it targets,",
        "the expected value, the measured value, and the conclusion.",
        "(auto-generated by src/checks.py::write_checks_md)",
        "",
        "| # | 校检什么 | 针对哪类错误 | 期望 | 实测 | 结论 |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.what} | {r.error_class} | {r.expected} | "
            f"{r.measured} | {'PASS' if r.passed else 'FAIL'}"
            + (f" — {r.note}" if r.note else "") + " |")
    n_pass = sum(r.passed for r in results)
    lines += ["", f"**{n_pass}/{len(results)} checks passed.**", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
