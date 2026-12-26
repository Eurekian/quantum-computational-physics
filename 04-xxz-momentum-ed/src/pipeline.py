# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""End-to-end pipeline: mandatory tasks 1-6, optional tasks 1-4, checks.

Usage (from the workspace root)::

    python3 -m src.pipeline --tasks all
    python3 -m src.pipeline --tasks 3,5,opt3,checks

Everything below writes files into results/, figures/ or results/ and is the
only module with side effects.  All outputs carry a parameter stamp.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .basis import build_index, sector_states
from .checks import run_checks, write_checks_md
from .hamiltonian import build_hamiltonian
from .observables import (corr_C, corr_szsz, local_mag_x, local_mag_z,
                          structure_factor)
from .params import H_GRID, J2_MAIN, J2_SCAN, FF_SIZES, Params
from .plotting import (fold_k, plot_correlators, plot_ek, plot_J2scan,
                       plot_mh, plot_N8_spectrum)
from .solvers import (block_spectrum, ground_energy_vs_sz, ground_state_u1,
                      reconstruct_state)
from .symmetry import (build_A, build_momentum_block, build_Y, momentum_reps,
                       orbit_data)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"


def _ensure_dirs() -> None:
    for d in (RESULTS, FIGURES, REPORTS):
        d.mkdir(exist_ok=True)


def _j2tag(J2: float) -> str:
    """File-name tag: 0.0 -> '0p0', 0.5 -> '0p5' (conventions)."""
    return f"{J2:.1f}".replace(".", "p")


def _stamp(p: Params) -> str:
    return (f"# params: N={p.N} J1={p.J1} J2={p.J2} delta={p.delta} "
            f"h={p.h} (src.pipeline, module)")


def _momentum_run(p: Params):
    """Shared machinery: orbit cache + per-k (dim, spectrum, lowest vector)."""
    states = sector_states(p.N, p.N // 2)
    index = build_index(states)
    H = build_hamiltonian(p, states, index)
    od = orbit_data(states, p.N)
    Y = build_Y(H, od.reps, index)          # H applied once to all reps
    A = build_A(od.reps, p.N, index)        # J2-independent, reusable
    per_k = []
    for k in range(p.N):
        kept, Rk = momentum_reps(od, k, p.N)
        Hk = build_momentum_block(A[kept], Y[:, kept], Rk, k, p.N)
        w, v = np.linalg.eigh(Hk)
        # copy(): a view v[:, 0] would keep the whole 10.5 MB eigenvector
        # matrix of every block alive (16 blocks x 10.5 MB of dead weight)
        per_k.append({"k": k, "dim": int(len(kept)), "evals": w,
                      "v0": v[:, 0].copy(), "kept": kept, "R": Rk})
    return p, states, index, H, od, per_k


def _k0_ground_vector(p, states, index, od, per_k):
    """Reconstructed unique k=0 block ground state (observables input)."""
    b = per_k[0]
    return reconstruct_state(b["v0"], od.reps[b["kept"]], b["R"], 0, p.N,
                             index, len(states))


# ---------------------------------------------------------------------------
# mandatory task 1: Hilbert-space dimensions
# ---------------------------------------------------------------------------
def task1_hilbert_space(N: int = 16) -> None:
    dims = {str(s - N // 2): len(sector_states(N, s)) for s in range(N + 1)}
    total = sum(dims.values())
    out = {
        "N": N,
        "sector_dims_by_Sz": dims,
        "total_dim": total,
        "full_space_dim": 2 ** N,
        "Sz0_dim": dims["0"],
        "note": "Sz_tot = n_up - N/2; sector dim = C(N, n_up)",
    }
    assert total == 2 ** N
    path = RESULTS / "task1_dimensions.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[task1] N={N}: Sz=0 dim = {dims['0']}, sum of sectors = {total} "
          f"(2^{N} = {2 ** N}) -> {path.name}")


# ---------------------------------------------------------------------------
# mandatory task 2: ground-state energies (U(1) only, iterative)
# ---------------------------------------------------------------------------
def task2_ground_state(N: int = 16) -> None:
    out = {"N": N, "J1": 1.0, "delta": 1.0, "results": {}}
    for J2 in J2_MAIN:
        p = Params(N=N, J2=J2)
        states = sector_states(N, N // 2)
        index = build_index(states)
        H = build_hamiltonian(p, states, index)
        evals, evecs, res = ground_state_u1(p, states, index, H, nev=6)
        deg = int(np.sum(np.abs(evals - evals[0]) < 1e-8))
        # cross-check: no lower state in the neighbouring Sz sectors
        neighbours = []
        for nup in (N // 2 - 1, N // 2 + 1):
            st = sector_states(N, nup)
            ix = build_index(st)
            Hn = build_hamiltonian(p, st, ix)
            ev, _, _ = ground_state_u1(p, st, ix, Hn, nev=1)
            neighbours.append(float(ev[0]))
        out["results"][f"J2={J2}"] = {
            "E0": float(evals[0]),
            "E0_per_N": float(evals[0] / N),
            "degeneracy_in_Sz0_tol1e-8": deg,
            "max_residual": float(res.max()),
            "E0_Sz_pm1": neighbours,
            "no_lower_state_in_Sz_pm1": bool(min(neighbours) > evals[0]),
            "note": ("two-fold at J2=0.5 = k=0 and k=pi dimer combinations "
                     "(SU(2) singlets); J2=0 unique singlet"),
        }
        print(f"[task2] J2={J2}: E0 = {evals[0]:.12f}, E0/N = {evals[0]/N:.12f}, "
              f"deg = {deg}, max|res| = {res.max():.1e}")
    path = RESULTS / "task2_ground_state.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[task2] -> {path.name}")


# ---------------------------------------------------------------------------
# mandatory task 3: momentum blocks at N=16
# ---------------------------------------------------------------------------
def task3_momentum_blocks(N: int = 16) -> None:
    files = []
    for J2 in J2_MAIN:
        p = Params(N=N, J2=J2)
        _, states, index, H, od, per_k = _momentum_run(p)
        dims = [b["dim"] for b in per_k]
        e0k = [float(b["evals"][0]) for b in per_k]
        gmin = min(e0k)
        ground_ks = [k for k, e in enumerate(e0k) if e - gmin < 1e-8]
        path = RESULTS / f"task3_momentum_N{N}_J2_{_j2tag(J2)}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write(_stamp(p) + "\n")
            w = csv.writer(f)
            w.writerow(["k", "K", "dim", "E0(k)"])
            for b in per_k:
                w.writerow([b["k"], f"{2*np.pi*b['k']/N:.10f}", b["dim"],
                            f"{b['evals'][0]:.12f}"])
            w.writerow([f"# sum_dim", "", sum(dims), ""])
            w.writerow([f"# ground_k(tol 1e-8)", "", ground_ks, ""])
        files.append(path.name)
        print(f"[task3] J2={J2}: sum(dim_k) = {sum(dims)} (sector dim "
              f"{len(states)}), ground k = {ground_ks}")
    print(f"[task3] -> {', '.join(files)}")


# ---------------------------------------------------------------------------
# mandatory task 4: full N=8 block table
# ---------------------------------------------------------------------------
def task4_N8_block_table() -> None:
    md = ["# N = 8 momentum-resolved spectrum (Sz = 0)", "",
          "Lowest 8 eigenvalues per block (full lists in the CSV files); "
          "the ground-state block is marked.", ""]
    for J2 in J2_MAIN:
        p = Params(N=8, J2=J2)
        _, states, index, H, od, per_k = _momentum_run(p)
        e0k = [float(b["evals"][0]) for b in per_k]
        gmin = min(e0k)
        gks = [k for k, e in enumerate(e0k) if e - gmin < 1e-8]
        path = RESULTS / f"task4_N8_blocks_J2_{_j2tag(J2)}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write(_stamp(p) + "\n")
            w = csv.writer(f)
            w.writerow(["k", "idx", "eigenvalue"])
            for b in per_k:
                for i, e in enumerate(b["evals"]):
                    w.writerow([b["k"], i, f"{e:.12f}"])
            w.writerow([f"# ground_k", gks, ""])
        md.append(f"## J2 = {J2}   (ground k = {gks}, E0 = {gmin:.12f})")
        md.append("")
        md.append("| k | dim | E0(k) | next eigenvalues ... |")
        md.append("|---|---|---|---|")
        for b in per_k:
            ev = b["evals"]
            tail = ", ".join(f"{e:.6f}" for e in ev[1:9])
            md.append(f"| {b['k']} | {b['dim']} | {ev[0]:.9f} | {tail} |")
        md.append("")
        spec_by_k = [b["evals"] for b in per_k]
        fig_name = "fig_N8_spectrum.png" if J2 == 0.0 else \
            f"fig_N8_spectrum_J2_{_j2tag(J2)}.png"
        plot_N8_spectrum(spec_by_k, FIGURES / fig_name, ground_k=gks[0])
        print(f"[task4] J2={J2}: ground k = {gks}, E0 = {gmin:.12f}; "
              f"-> {path.name}, figures/{fig_name}")
    (REPORTS / "task4_N8_blocks.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[task4] -> results/task4_N8_blocks.md")


# ---------------------------------------------------------------------------
# mandatory task 5: dispersion E(k) figure + summary
# ---------------------------------------------------------------------------
def task5_dispersion(N: int = 16) -> None:
    summary = {"N": N, "delta": 1.0, "results": {}}
    e0k_by_J2 = {}
    for J2 in J2_MAIN:
        p = Params(N=N, J2=J2)
        _, states, index, H, od, per_k = _momentum_run(p)
        e0k = np.array([float(b["evals"][0]) for b in per_k])
        e0k_by_J2[J2] = e0k
        gmin = e0k.min()
        ground_ks = [int(k) for k in np.nonzero(e0k - gmin < 1e-8)[0]]
        exc_mask = np.ones(N, bool)
        exc_mask[ground_ks] = False
        k_exc = int(np.argmin(np.where(exc_mask, e0k, np.inf)))
        summary["results"][f"J2={J2}"] = {
            "E0(k=0)": float(e0k[0]),
            "E0(k=pi=N/2)": float(e0k[N // 2]),
            "ground_ks": ground_ks,
            "lowest_excitation_k": k_exc,
            "lowest_excitation_K_over_pi": float(fold_k(np.array([k_exc]), N)[0] / np.pi),
            "gap_to_lowest_excitation": float(e0k[k_exc] - gmin),
        }
    ks = np.arange(N)
    plot_ek(ks, e0k_by_J2[0.0], e0k_by_J2[0.5], FIGURES / "fig_ek_N16.png")
    path = RESULTS / "task5_dispersion_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    r0 = summary["results"]["J2=0.0"]
    r5 = summary["results"]["J2=0.5"]
    print(f"[task5] J2=0: ground k = {r0['ground_ks']}, lowest excitation "
          f"k = {r0['lowest_excitation_k']} (K = {r0['lowest_excitation_K_over_pi']:+.2f} pi), "
          f"gap = {r0['gap_to_lowest_excitation']:.12f}")
    print(f"[task5] J2=0.5: ground k = {r5['ground_ks']}, lowest excitation "
          f"k = {r5['lowest_excitation_k']}, gap = {r5['gap_to_lowest_excitation']:.12f}")
    print(f"[task5] -> figures/fig_ek_N16.png + {path.name}")


# ---------------------------------------------------------------------------
# mandatory task 6: magnetisation
# ---------------------------------------------------------------------------
def task6_magnetization(N: int = 16) -> None:
    sz_list = list(range(-N // 2, N // 2 + 1))
    out = {"N": N, "delta": 1.0, "results": {}}
    m_curves, hsat = {}, {}
    csv_rows = [["Sz", "E0_J2_0p0", "E0_J2_0p5"]]
    for J2 in J2_MAIN:
        p = Params(N=N, J2=J2)
        # pointwise magnetisation on the unique k=0 block ground state
        _, states, index, H, od, per_k = _momentum_run(p)
        psi = _k0_ground_vector(p, states, index, od, per_k)
        mz = local_mag_z(psi, states, N).tolist()
        mx = local_mag_x(psi, states, N).tolist()
        # sector ground energies + m(h)
        E = ground_energy_vs_sz(p, N, sz_list)
        Esat = E[float(N // 2)]
        hsat[str(J2)] = max((Esat - E[float(sz)]) / (N / 2 - sz)
                            for sz in sz_list if sz < N / 2)
        h_grid = np.asarray(H_GRID)
        sz_arr = np.array([E[float(sz)] for sz in sz_list])
        sz_vals = np.array([float(sz) for sz in sz_list])
        # m(h) = argmin_Sz [E0(Sz) - h*Sz] / N (Zeeman is diagonal: no new matrix)
        choice = np.argmin(sz_arr[None, :] - h_grid[:, None] * sz_vals[None, :],
                           axis=1)
        m = sz_vals[choice] / N
        m_curves[str(J2)] = m
        out["results"][f"J2={J2}"] = {
            "Sz_i_k0_ground": mz,
            "Sx_i_k0_ground": mx,
            "max_abs_Sz_i": float(np.abs(mz).max()),
            "max_abs_Sx_i": float(np.abs(mx).max()),
            "h_sat": float(hsat[str(J2)]),
            "note": "magnetisation vanishes: SU(2) singlet; m(h) from 17 sector energies",
        }
        if J2 == 0.0:
            csv_rows += [[sz, f"{E[float(sz)]:.12f}"] for sz in sz_list]
        else:
            for i, sz in enumerate(sz_list):
                csv_rows[i + 1].append(f"{E[float(sz)]:.12f}")
    path = RESULTS / "task6_E0_vs_Sz.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(_stamp(Params(N=N)) + "\n")
        csv.writer(f).writerows(csv_rows)
    out["h_grid"] = np.asarray(H_GRID).tolist()
    out["m_of_h"] = {k: v.tolist() for k, v in m_curves.items()}
    out["h_sat"] = {k: float(v) for k, v in hsat.items()}
    plot_mh(np.asarray(H_GRID), m_curves, hsat, FIGURES / "fig_mh.png")
    jp = RESULTS / "task6_magnetization.json"
    jp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for J2 in J2_MAIN:
        r = out["results"][f"J2={J2}"]
        print(f"[task6] J2={J2}: |<Sz_i>|max = {r['max_abs_Sz_i']:.1e}, "
              f"|<Sx_i>|max = {r['max_abs_Sx_i']:.1e}, h_sat = {r['h_sat']:.12f}")
    print(f"[task6] -> task6_magnetization.json, task6_E0_vs_Sz.csv, figures/fig_mh.png")


# ---------------------------------------------------------------------------
# optional task 1: free-fermion cross-check
# ---------------------------------------------------------------------------
def opt1_free_fermion() -> None:
    rows = [["N", "ED_E0", "FF_E0", "M", "BC", "abs_diff"]]
    for N in FF_SIZES:
        p = Params(N=N, J2=0.0, delta=0.0)
        best = None
        for nup in (N // 2 - 1, N // 2, N // 2 + 1):
            st = sector_states(N, nup)
            ix = build_index(st)
            H = build_hamiltonian(p, st, ix)
            ev, _, _ = ground_state_u1(p, st, ix, H, nev=1)
            best = float(ev[0]) if best is None else min(best, float(ev[0]))
        ff = None
        for M in (N // 2 - 1, N // 2, N // 2 + 1):
            for half in (False, True):
                n = np.arange(N) + (0.5 if half else 0.0)
                E = float(np.sort(np.cos(2 * np.pi * n / N))[:M].sum())
                if ff is None or E < ff[0]:
                    ff = (E, M, "APBC" if half else "PBC")
        rows.append([N, f"{best:.12f}", f"{ff[0]:.12f}", ff[1], ff[2],
                     f"{abs(best - ff[0]):.2e}"])
        print(f"[opt1] N={N}: ED {best:.10f} vs FF {ff[0]:.10f} "
              f"(M={ff[1]}, {ff[2]}), diff {abs(best-ff[0]):.1e}")
    path = RESULTS / "opt1_free_fermion.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("# XX limit (J2=0, Delta=0): eps_k = J1 cos(k); PBC/APBC per "
                "particle-number parity, lower one wins\n")
        csv.writer(f).writerows(rows)
    print(f"[opt1] -> {path.name}")


# ---------------------------------------------------------------------------
# optional task 2: correlators and structure factor
# ---------------------------------------------------------------------------
def opt2_correlators(N: int = 16) -> None:
    data = {}
    for delta in (1.0, 0.5):
        p = Params(N=N, J2=0.0, delta=delta)
        _, states, index, H, od, per_k = _momentum_run(p)
        psi = _k0_ground_vector(p, states, index, od, per_k)
        C = corr_C(psi, states, N)
        szsz = corr_szsz(psi, states, N)
        q, S = structure_factor(C, N)
        data[delta] = {"C": C, "szsz": szsz, "q": q, "S": S,
                       "sumC": float(C.sum()),
                       "su2_dev": float(np.abs(szsz - C / 3).max())}
        print(f"[opt2] Delta={delta}: sum_r C(r) = {C.sum():+.2e}, "
              f"max|SzSz - C/3| = {data[delta]['su2_dev']:.2e}, "
              f"S(q) peak at q/pi = {q[np.argmax(S)]/np.pi:g}")
    rows = [["r", "C_delta1", "SzSz_delta1", "C_delta0.5", "SzSz_delta0.5",
             "q_over_pi", "S_delta1", "S_delta0.5"]]
    for r in range(N):
        rows.append([r,
                     f"{data[1.0]['C'][r]:.12f}", f"{data[1.0]['szsz'][r]:.12f}",
                     f"{data[0.5]['C'][r]:.12f}", f"{data[0.5]['szsz'][r]:.12f}",
                     f"{data[1.0]['q'][r]/np.pi:.6f}",
                     f"{data[1.0]['S'][r]:.12f}", f"{data[0.5]['S'][r]:.12f}"])
    path = RESULTS / "opt2_correlators.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(_stamp(Params(N=N, J2=0.0)) + "\n")
        f.write(f"# sum_r C(r): Delta=1 {data[1.0]['sumC']:.2e} (singlet rule), "
                f"Delta=0.5 {data[0.5]['sumC']:.4f} (not an SU(2) singlet)\n")
        f.write(f"# max|SzSz-C/3|: Delta=1 {data[1.0]['su2_dev']:.2e}, "
                f"Delta=0.5 {data[0.5]['su2_dev']:.4f}\n")
        csv.writer(f).writerows(rows)
    r = np.arange(N)
    plot_correlators(r, data[1.0]["C"], data[1.0]["szsz"], data[1.0]["q"],
                     data[1.0]["S"], FIGURES / "fig_Cr_Sq.png",
                     title_suffix=r" ($J_2=0$, $\Delta=1$)")
    print(f"[opt2] -> opt2_correlators.csv + figures/fig_Cr_Sq.png")


# ---------------------------------------------------------------------------
# optional task 3: J2 scan
# ---------------------------------------------------------------------------
def opt3_J2_scan(N: int = 16) -> None:
    states = sector_states(N, N // 2)
    index = build_index(states)
    od = orbit_data(states, N)
    A = build_A(od.reps, N, index)
    rows = [["J2", "E0", "k_ground", "K_over_pi"]]
    E0_list, kg_list, J2_list = [], [], []
    for J2 in J2_SCAN:
        p = Params(N=N, J2=J2)
        H = build_hamiltonian(p, states, index)
        Y = build_Y(H, od.reps, index)
        e0k = np.empty(N)
        for k in range(N):
            kept, Rk = momentum_reps(od, k, N)
            Hk = build_momentum_block(A[kept], Y[:, kept], Rk, k, N)
            e0k[k] = block_spectrum(Hk)[0]
        gmin = e0k.min()
        gks = [int(k) for k in np.nonzero(e0k - gmin < 1e-8)[0]]
        rows.append([J2, f"{gmin:.12f}", gks[0] if len(gks) == 1 else ";".join(map(str, gks)),
                     f"{fold_k(np.array([gks[0]]), N)[0]/np.pi:+.4f}"])
        J2_list.append(J2)
        E0_list.append(gmin)
        kg_list.append(gks[0])
        print(f"[opt3] J2={J2:.1f}: E0 = {gmin:.12f}, ground k = {gks}")
    # refine the k=0 -> k=pi crossing by bisection on f(J2) = E(k=0) - E(k=pi)
    def e0_pair(J2):
        p = Params(N=N, J2=J2)
        H = build_hamiltonian(p, states, index)
        Y = build_Y(H, od.reps, index)
        vals = {}
        for k in (0, N // 2):
            kept, Rk = momentum_reps(od, k, N)
            Hk = build_momentum_block(A[kept], Y[:, kept], Rk, k, N)
            vals[k] = block_spectrum(Hk)[0]
        return vals[0], vals[N // 2]
    lo, hi = 0.6, 0.7
    e0lo, e8lo = e0_pair(lo)
    if e0lo < e8lo:                    # k=0 wins at lo, k=pi wins at hi
        for _ in range(20):
            mid = (lo + hi) / 2
            e0, e8 = e0_pair(mid)
            if e0 < e8:
                lo = mid
            else:
                hi = mid
    crossing = (lo + hi) / 2
    rows.append([f"# k0-to-pi crossing (bisection)", f"{crossing:.9f}", "", ""])
    path = RESULTS / "opt3_J2scan.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(_stamp(Params(N=N)) + "\n")
        f.write(f"# ground-state momentum switches k=0 -> k=pi at J2* = {crossing:.9f} "
                f"(first-order level crossing between the two dimer-like sectors)\n")
        csv.writer(f).writerows(rows)
    plot_J2scan(J2_list, E0_list, kg_list, FIGURES / "fig_J2scan.png",
                j2_star=crossing)
    print(f"[opt3] crossing J2* = {crossing:.9f}; -> opt3_J2scan.csv + "
          f"figures/fig_J2scan.png")


# ---------------------------------------------------------------------------
# optional task 4: spin gap
# ---------------------------------------------------------------------------
def opt4_spin_gap(N: int = 16) -> None:
    out = {"N": N, "delta": 1.0, "results": {}}
    for J2 in J2_MAIN:
        p = Params(N=N, J2=J2)
        _, states, index, H, od, per_k = _momentum_run(p)
        all_e = np.sort(np.concatenate([b["evals"] for b in per_k]))
        E0, E1 = float(all_e[0]), float(all_e[1])
        st1 = sector_states(N, N // 2 + 1)          # Sz = +1
        ix1 = build_index(st1)
        H1 = build_hamiltonian(p, st1, ix1)
        ev1, _, _ = ground_state_u1(p, st1, ix1, H1, nev=1)
        ds = float(ev1[0] - E0)
        equal = abs(ds - (E1 - E0)) < 1e-8
        if J2 == 0.0:
            why = ("equal: the lowest excitation is the Sz=+1 member of the "
                   "same SU(2) triplet (Heisenberg chain, spin-wave at k=pi)")
        elif equal:
            why = "equal: same SU(2) multiplet"
        else:
            why = ("NOT equal at the MG point: E1 - E0 = 0 is the degenerate "
                   "SINGLET partner (k=0 vs k=pi dimer coverings, total S=0), "
                   "while the triplet gap Delta_s connects to the S=1 sector; "
                   "'gap' must specify which quantum numbers are being bridged")
        out["results"][f"J2={J2}"] = {
            "E0_Sz0": E0, "E1_Sz0": E1, "E1_minus_E0": E1 - E0,
            "E0_Sz1": float(ev1[0]), "spin_gap_Delta_s": ds,
            "equal_within_1e-8": bool(equal), "explanation": why,
        }
        print(f"[opt4] J2={J2}: Delta_s = {ds:.12f}, E1 - E0 = {E1-E0:.12f}, "
              f"equal = {equal}")
    path = RESULTS / "opt4_gap.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[opt4] -> {path.name}")


# ---------------------------------------------------------------------------
# checks + benchmark report
# ---------------------------------------------------------------------------
def run_checks_all() -> None:
    results = run_checks()
    write_checks_md(results, REPORTS / "CHECKS.md")
    n = sum(r.passed for r in results)
    print(f"[checks] {n}/{len(results)} checks passed -> results/CHECKS.md")
    for r in results:
        if not r.passed:
            print(f"   FAILED: {r.name}: {r.measured}")
    # data artefact of mandatory check 3 (dimer states, MG point)
    from .observables import dimer_analysis
    from .basis import translation_permutation
    N = 16
    p = Params(N=N, J2=0.5)
    states = sector_states(N, N // 2)
    index = build_index(states)
    H = build_hamiltonian(p, states, index)
    Tp = translation_permutation(states, index, N)
    r = dimer_analysis(p, H, states, index, Tp)
    payload = {
        "params": {"N": N, "J1": 1.0, "J2": 0.5, "delta": 1.0},
        "exact_E0": -3 * N / 8,
        "energies": r["energies"],
        "residual_norms": r["residuals"],
        "overlap_D0_D1": {"real": r["overlap"].real, "imag": r["overlap"].imag,
                          "abs": abs(r["overlap"]),
                          "analytic_2pow_1_minus_N_over_2": 2.0 ** (1 - N / 2)},
        "T_expectations": {
            "D0": {"real": r["T_D0"].real, "abs": abs(r["T_D0"])},
            "D0_plus_D1": {"real": r["T_plus"].real, "abs": abs(r["T_plus"])},
            "D0_minus_D1": {"real": r["T_minus"].real, "abs": abs(r["T_minus"])},
        },
        "momentum_labels": {"plus": r["k_plus"], "minus": r["k_minus"]},
        "conclusion": (
            "D0 and D1 are exact eigenstates (residual ~ machine epsilon) but "
            "NOT translation eigenstates (|<T>| = 0.0078125 << 1); the "
            "definite-momentum combinations (D0+-D1)/sqrt(2) have <T> = +-1 "
            f"and momenta k = {r['k_plus']} and k = {r['k_minus']} "
            "(0 and pi): the MG ground-state doublet."),
    }
    (RESULTS / "check3_dimer.json").write_text(json.dumps(payload, indent=2),
                                               encoding="utf-8")
    print(f"[checks] -> results/check3_dimer.json")


_TASKS = {
    "1": ("task1 Hilbert space", lambda args: task1_hilbert_space(args.N)),
    "2": ("task2 ground state (U1, iterative)", lambda args: task2_ground_state(args.N)),
    "3": ("task3 momentum blocks N16", lambda args: task3_momentum_blocks(args.N)),
    "4": ("task4 N=8 block table", lambda args: task4_N8_block_table()),
    "5": ("task5 dispersion E(k)", lambda args: task5_dispersion(args.N)),
    "6": ("task6 magnetisation m(h)", lambda args: task6_magnetization(args.N)),
    "opt1": ("opt1 free fermion", lambda args: opt1_free_fermion()),
    "opt2": ("opt2 correlators", lambda args: opt2_correlators(args.N)),
    "opt3": ("opt3 J2 scan", lambda args: opt3_J2_scan(args.N)),
    "opt4": ("opt4 spin gap", lambda args: opt4_spin_gap(args.N)),
    "checks": ("checks C01-C17", lambda args: run_checks_all()),
}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="all",
                    help="all | comma list of 1..6,opt1..opt4,checks")
    ap.add_argument("--N", type=int, default=16, help="system size (default 16)")
    args = ap.parse_args(argv)

    _ensure_dirs()
    if args.tasks.lower() == "all":
        selected = ["1", "2", "3", "4", "5", "6", "opt1", "opt2", "opt3",
                    "opt4", "checks"]
    else:
        selected = [t.strip() for t in args.tasks.split(",") if t.strip()]

    import tracemalloc
    tracemalloc.start()
    timings = []
    t_all = time.perf_counter()
    for key in selected:
        if key not in _TASKS:
            raise SystemExit(f"unknown task {key!r}; choose from {list(_TASKS)}")
        name, fn = _TASKS[key]
        t0 = time.perf_counter()
        fn(args)
        timings.append((name, time.perf_counter() - t0))
    t_total = time.perf_counter() - t_all
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()

    lines = ["module pipeline benchmark report",
             f"python: {'.'.join(map(str, __import__('sys').version_info[:3]))}",
             f"numpy {np.__version__}, params: N={args.N}, J1=1, "
             f"J2 in {{0, 0.5}} (plus scan), Delta=1", "",
             f"{'task':45s} {'time [s]':>10s}",
             "-" * 58]
    for name, dt in timings:
        lines.append(f"{name:45s} {dt:10.2f}")
    lines += ["-" * 58,
              f"{'TOTAL':45s} {t_total:10.2f}",
              f"peak traced memory: {peak:.1f} MB",
              "",
              "size guide (conventions): full-space dense N=16 would need "
              "34.4 GB; Sz=0 sector dense 1.33 GB; one momentum block 810^2 "
              "complex = 10.5 MB (~1/3300 of full dense)."]
    (RESULTS / "bench_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"[bench] total {t_total:.1f}s, peak traced mem {peak:.0f} MB -> "
          f"results/bench_report.txt")


if __name__ == "__main__":
    main()
