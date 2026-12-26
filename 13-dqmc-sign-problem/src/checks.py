# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Verification checks for the determinant QMC algorithm step"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import expm

from .ed import ed_ground_energy, ed_thermo
from .model import Lattice, hopping_matrix, hs_lambda, validate_mutant

MUTANT_ALLOWED_HS_CHECK = {
    None,
    "hs_exp_lambda",
    "hs_drop_quarter",
    "hs_same_spin_sign",
}
MUTANT_ALLOWED_FOCK_CHECK = {None, "green_transpose"}


def _base_check(
    name: str,
    what: str,
    expected: str,
    measured: Any,
    max_dev: float | None,
    tolerance: float | None,
    passed: bool,
    error_targets: str,
    blind_spots: str,
    conclusion: str | None = None,
) -> dict[str, Any]:
    if conclusion is None:
        conclusion = "PASS" if passed else "FAIL"
    return {
        "name": name,
        "what": what,
        "expected": expected,
        "measured": measured,
        "max_dev": max_dev,
        "tolerance": tolerance,
        "passed": bool(passed),
        "error_targets": error_targets,
        "blind_spots": blind_spots,
        "conclusion": conclusion,
    }


def check_hs_identity(
    dtau: float = 0.125, U: float = 4.0, mutant: str | None = None
) -> dict[str, Any]:
    """3.1(a) / check 1: compare the 4x4 diagonal matrices of the HS identity."""
    validate_mutant(mutant, MUTANT_ALLOWED_HS_CHECK)
    a = dtau * U
    lam_mut = mutant if mutant in ("hs_exp_lambda",) else None
    lam = hs_lambda(U, dtau, mutant=lam_mut)
    n_up = np.array([0.0, 1.0, 0.0, 1.0])
    n_dn = np.array([0.0, 0.0, 1.0, 1.0])
    lhs = np.exp(-a * (n_up - 0.5) * (n_dn - 0.5))
    pref = 0.5 * np.exp(-a / 4.0)
    if mutant == "hs_drop_quarter":
        pref = 0.5
    rhs = np.zeros(4, dtype=float)
    for s in (+1, -1):
        if mutant == "hs_same_spin_sign":
            expo = lam * s * (n_up + n_dn)
        else:
            expo = lam * s * (n_up - n_dn)
        rhs += pref * np.exp(expo)
    max_dev = float(np.max(np.abs(lhs - rhs)))
    # always compute the same-spin counterexample with otherwise correct parameters
    rhs_same_sign = np.zeros(4, dtype=float)
    for s in (+1, -1):
        rhs_same_sign += (0.5 * np.exp(-a / 4.0)) * np.exp(
            lam * s * (n_up + n_dn)
        )
    same_sign_dev = float(np.max(np.abs(lhs - rhs_same_sign)))
    tol = 1e-14
    passed = max_dev < tol
    return _base_check(
        name="check_hs_identity",
        what=f"HS 4x4 diagonal identity at a=dtau*U={a}",
        expected=f"max abs deviation < {tol:g}",
        measured={
            "lhs_diag": lhs.tolist(),
            "rhs_diag": rhs.tolist(),
            "max_dev": max_dev,
            "same_sign_counterexample_dev": same_sign_dev,
            "lambda": lam,
        },
        max_dev=max_dev,
        tolerance=tol,
        passed=passed,
        error_targets=(
            "lambda relation (exp vs cosh), missing exp(-a/4), missing 1/2, "
            "same-sign spin coupling, wrong exponent sign"
        ),
        blind_spots=(
            "Does not test K/mu placement in B_l, determinant weight, Metropolis sampling, "
            "or Green-function time-slice/index conventions (pure single-site algebra)."
        ),
    )


def build_fock_bilinear(h: np.ndarray) -> np.ndarray:
    """Build sum_{p,q} h[p,q] c^dag_p c_q in the 2^N Fock space (N = h.shape[0])."""
    h = np.asarray(h, dtype=complex)
    N = h.shape[0]
    dim = 1 << N
    states = np.arange(dim, dtype=np.int64)
    try:
        pop = np.bitwise_count(states.astype(np.uint64)).astype(np.int64)
    except AttributeError:
        pop = np.array([bin(int(v)).count("1") for v in states], dtype=np.int64)
    H = np.zeros((dim, dim), dtype=complex)
    for p in range(N):
        for q in range(N):
            coeff = h[p, q]
            if abs(coeff) == 0.0:
                continue
            occ_q = ((states >> q) & 1).astype(bool)
            low_q = states & ((1 << q) - 1)
            ph_q = np.where(pop[low_q] % 2 == 0, 1.0, -1.0)
            mid = states & ~(1 << q)
            occ_p = ((mid >> p) & 1).astype(bool)
            valid = occ_q & (~occ_p)
            low_p = mid & ((1 << p) - 1)
            ph_p = np.where(pop[low_p] % 2 == 0, 1.0, -1.0)
            out = np.where(valid, mid | (1 << p), 0)
            ph = np.where(valid, ph_q * ph_p, 0.0)
            for idx in np.nonzero(valid)[0]:
                H[out[idx], idx] += coeff * ph[idx]
    return H


def check_fock_trace(
    N: int = 4, seed: int = 2026, phi: float = 0.7, mutant: str | None = None
) -> dict[str, Any]:
    """3.1(b): Fock trace = det(I+e^{-h}); complex Peierls test for G index convention."""
    validate_mutant(mutant, MUTANT_ALLOWED_FOCK_CHECK)
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    h = 0.5 * (A + A.conj().T)
    HF = build_fock_bilinear(h)
    Zf = np.trace(expm(-HF))
    Zd = np.linalg.det(np.eye(N) + expm(-h))
    trace_dev = float(abs(Zf - Zd))
    # algorithm step also asks for an explicit spectral trace.
    z_eig = float(np.sum(np.exp(-np.linalg.eigvalsh(HF))))
    eig_dev = float(abs(z_eig - Zd))

    # Complex Peierls phase on bond (0,1) of a periodic chain: G is NOT symmetric.
    h_phase = np.zeros((N, N), dtype=complex)
    t = 1.0
    for i in range(N):
        j = (i + 1) % N
        phase = phi if (i == 0 and j == 1) else 0.0
        h_phase[i, j] += -t * np.exp(1j * phase)
        h_phase[j, i] += -t * np.exp(-1j * phase)
    HFp = build_fock_bilinear(h_phase)
    rho = expm(-HFp)
    Zp = np.trace(rho)
    rho = rho / Zp
    M = expm(-h_phase)
    G = M @ np.linalg.inv(np.eye(N) + M)
    if mutant == "green_transpose":
        G = G.T
    max_dev_gji = 0.0
    max_dev_gij = 0.0
    # correct formula: <c^dag_i c_j> = G_{j i}
    for i in range(N):
        for j in range(N):
            hij = np.zeros((N, N), dtype=complex)
            hij[i, j] = 1.0
            O = build_fock_bilinear(hij)
            val = np.trace(rho @ O)
            max_dev_gji = max(max_dev_gji, float(abs(val - G[j, i])))
            max_dev_gij = max(max_dev_gij, float(abs(val - G[i, j])))
    # discriminator from the correct (untransposed) G
    M0 = expm(-h_phase)
    G0 = M0 @ np.linalg.inv(np.eye(N) + M0)
    if mutant == "green_transpose":
        G0 = G0.T
    discriminator = float(np.max(np.abs(G0 - G0.T)))
    tol = 1e-12
    passed = (max(trace_dev, eig_dev) < tol) and (max_dev_gji < tol) and (discriminator > 1e-2)
    return _base_check(
        name="check_fock_trace",
        what=(
            "Tr_Fock[exp(-sum c^dag h c)] = det(I+exp(-h)) for random Hermitian h (dim 16); "
            "complex Peierls h tests <c^dag_i c_j> = G_{ji}"
        ),
        expected=(
            f"trace deviation < {tol:g}; Green index deviation < {tol:g}; "
            "non-symmetry discriminator max|G-G^T| > 1e-2"
        ),
        measured={
            "trace_dev": trace_dev, "trace_eig_dev": eig_dev, "Z_eig": z_eig,
            "green_dev_vs_Gji": max_dev_gji,
            "green_dev_vs_Gij_wrong": max_dev_gij,
            "discriminator_max_G_minus_GT": discriminator,
            "Zf": [float(Zf.real), float(Zf.imag)],
            "Zd": [float(Zd.real), float(Zd.imag)],
        },
        max_dev=max(trace_dev, eig_dev, max_dev_gji),
        tolerance=tol,
        passed=passed,
        error_targets=(
            "determinant vs inverse, missing identity in det(I+M), wrong Fock dimension/JW sign, "
            "transposed Green-function index convention"
        ),
        blind_spots=(
            "Does not test HS lambda, Trotter/chemical potential in B_l, Metropolis sampling, "
            "ratio time-slice, or overall weight constants."
        ),
    )


def check_ed_baseline(
    lat_dimer: Lattice,
    lat_chain: Lattice,
    beta: float = 4.0,
) -> dict[str, Any]:
    """3.3(a) baseline: N=2 dimer Eq.(8) and U=0 free-fermion Eq.(9)."""
    e_dimer = ed_ground_energy(lat_dimer, U=4.0, mu=0.0, t=1.0)
    e_dimer_ref = -np.sqrt(4.0**2 / 4.0 + 4.0 * 1.0**2)
    dev_dimer = float(abs(e_dimer - e_dimer_ref))
    tol_dimer = 1e-6
    passed_dimer = dev_dimer < tol_dimer

    ed_u0 = ed_thermo(lat_chain, U=0.0, beta=beta, mu=0.0, t=1.0)
    e_u0_ref = float(-4 * np.tanh(beta))  # N=4 periodic, levels -2,0,0,2
    dev_u0 = float(abs(ed_u0["E"] - e_u0_ref))
    tol_u0 = 1e-6
    passed_u0 = dev_u0 < tol_u0

    passed = passed_dimer and passed_u0
    return {
        "name": "check_ed_baseline",
        "what": "N=2 dimer ground energy Eq.(8) and N=4 U=0 free-fermion thermal energy Eq.(9)",
        "expected": {
            "dimer_E0": -2.8284271247461903,
            "dimer_tol": tol_dimer,
            "U0_E": e_u0_ref,
            "U0_tol": tol_u0,
        },
        "measured": {
            "dimer_E0": e_dimer,
            "dimer_dev": dev_dimer,
            "U0_E_ed": ed_u0["E"],
            "U0_dev": dev_u0,
            "U0_n": ed_u0["n"],
            "U0_d": ed_u0["d"],
            "ed_u0_herm_err": ed_u0["herm_err"],
        },
        "max_dev": max(dev_dimer, dev_u0),
        "tolerance": max(tol_dimer, tol_u0),
        "passed": bool(passed),
        "error_targets": (
            "Jordan-Wigner sign, interaction (n-1/2) shift, N=2 double-counted bond, "
            "periodic boundary condition, missing -mu N, canonical vs grand canonical, thermal weights"
        ),
        "blind_spots": (
            "Pure ED checks; blind to DQMC/HS/Trotter/sampling/ratio/reweighting."
        ),
        "conclusion": "PASS" if passed else "FAIL",
        "details": {
            "dimer_check": {
                "passed": passed_dimer,
                "measured": e_dimer,
                "dev": dev_dimer,
            },
            "u0_check": {
                "passed": passed_u0,
                "measured": ed_u0["E"],
                "dev": dev_u0,
            },
        },
    }


# ---------------------------------------------------------------------------
# M2/M3 checks: weights, ratio formula, half filling, ED comparison
# ---------------------------------------------------------------------------
from .dqmc import (  # noqa: E402
    ALL_RUN_MUTANTS,
    DQMCParams,
    green_from_M,
    green_slice,
    prepare_context,
    ratio_bruteforce,
    ratio_formula,
    run_dqmc,
    weight_and_sign,
)
from .model import B_slice, make_chain, product_B, transfer_matrix  # noqa: E402
from scipy.linalg import expm  # noqa: E402

MUTANT_ALLOWED_RATIO_CHECK = {
    None,
    "ratio_one_minus_G",
    "ratio_missing_factor2",
    "ratio_wrong_slice_G0",
}


def check_u0_weight(
    params: DQMCParams, n_configs: int = 8, mutant: str | None = None
) -> dict[str, Any]:
    """3.1(c): at U=0, lambda=0 and w(s) is s-independent = det(I+e^{-beta(K-mu I)})^2."""
    validate_mutant(mutant, ALL_RUN_MUTANTS)
    if params.U != 0.0:
        raise ValueError("check_u0_weight requires U=0")
    N = params.lat.N
    M_exact = expm(-params.beta * (hopping_matrix(N, params.lat.bonds, params.t) - params.mu * np.eye(N)))
    target = float(np.linalg.det(np.eye(N) + M_exact) ** 2)
    rng = np.random.default_rng(params.seed + 17)
    weights = []
    signs = []
    for _ in range(n_configs):
        s = (rng.integers(0, 2, size=(params.L, N)).astype(float) * 2.0 - 1.0)
        w = weight_and_sign(params, s, mutant=mutant)
        weights.append(w["abs_w"])
        signs.append(int(w["sign"]))
    weights = np.asarray(weights, dtype=float)
    max_rel_dev = float(np.max(np.abs(weights / target - 1.0)))
    spread = float(np.max(np.abs(weights / weights[0] - 1.0)))
    lam = float(hs_lambda(params.U, params.dtau, mutant=("hs_exp_lambda" if mutant == "hs_exp_lambda" else None)))
    tol = 1e-10
    passed = (max_rel_dev < tol) and (spread < tol) and all(s == 1 for s in signs) and (abs(lam) < 1e-15)
    return _base_check(
        name="check_u0_weight",
        what="U=0: lambda=0 and w(s) independent of s, equals det(I+e^{-beta(K-mu I)})^2",
        expected=f"lambda=0; max relative weight deviation < {tol:g}; all weights equal; sign=+1",
        measured={
            "lambda": lam,
            "target_weight": target,
            "weights": weights.tolist(),
            "max_rel_dev": max_rel_dev,
            "spread": spread,
            "signs": signs,
            "mu": params.mu,
        },
        max_dev=max_rel_dev,
        tolerance=tol,
        passed=passed,
        error_targets=(
            "wrong boundary condition / double-counted bonds, wrong epsilon_k, n_F temperature/mu, "
            "mu missing from B_l, determinant structure, lambda not zero at U=0"
        ),
        blind_spots=(
            "Blind to Green-function transpose (G symmetric at U=0), constants outside the tested determinant product, "
            "HS lambda at U>0, sign reweighting (sign=1), and ratio/fast-update formulas."
        ),
    )


def check_u0_dqmc(
    params: DQMCParams, mutant: str | None = None
) -> dict[str, Any]:
    """Check 2: DQMC energy at U=0 equals free-fermion -3.997317198956."""
    validate_mutant(mutant, ALL_RUN_MUTANTS)
    res = run_dqmc(params, mutant=mutant)
    if params.U != 0:
        raise ValueError("free check requires U=0")
    eps, vec = np.linalg.eigh(hopping_matrix(params.lat.N, params.lat.bonds, params.t))
    eps -= params.mu
    occ = 0.5 * (1.0 - np.tanh(params.beta * eps / 2))
    e_ref = float(2 * np.dot(eps, occ))
    dens = (vec ** 2) @ occ
    n_ref, d_ref = float(2 * dens.mean()), float(np.mean(dens**2))
    e_meas = res["dqmc"]["E"]["mean"]
    dev = float(abs(e_meas - e_ref))
    tol = 1e-6
    n_meas = res["dqmc"]["n"]["mean"]
    d_meas = res["dqmc"]["d"]["mean"]
    # Free spin species factorize at each site.
    extra_ok = (abs(n_meas - n_ref) < 1e-8) and (abs(d_meas - d_ref) < 1e-8)
    passed = (dev < tol) and extra_ok
    return _base_check(
        name="check_u0_dqmc",
        what=f"U=0 DQMC vs free spectrum at N={params.lat.N}, beta={params.beta}, mu={params.mu}",
        expected=f"|E - ({e_ref})| < {tol:g}; n={n_ref:g}; d={d_ref:g}",
        measured={
            "E_dqmc": e_meas,
            "E_ref": e_ref,
            "dev": dev,
            "n": n_meas,
            "d": d_meas,
            "acceptance_rate": res["acceptance_rate"],
            "sign_mean": res["sign"]["mean"],
            "n_therm": res["n_therm"],
            "n_meas": res["n_meas"],
        },
        max_dev=dev,
        tolerance=tol,
        passed=passed,
        error_targets=(
            "periodic vs antiperiodic boundary, n_F beta/mu, double-counted bond, "
            "wrong det structure, mu placement in B_l, measurement formula"
        ),
        blind_spots=(
            "Blind to transpose (G symmetric at U=0), constants outside the tested determinant product, "
            "HS lambda at U>0, sign reweighting (sign=1), ratio/fast update."
        ),
    )


def check_ratio_formula(
    N: int = 4,
    L: int = 6,
    n_trials: int = 40,
    seed: int = 2026,
    mutant: str | None = None,
    dtau: float = 0.125,
    U: float = 4.0,
    mu: float = 0.3,
    n_configs: int = 5,
) -> dict[str, Any]:
    """3.2(b) / check 5: test det ratio formula on L=6 configs, 40 random flip proposals."""
    validate_mutant(mutant, MUTANT_ALLOWED_RATIO_CHECK)
    if U <= 0:
        raise ValueError("the four candidate test requires repulsive U>0")
    lat = make_chain(N)
    beta = L * dtau
    params = DQMCParams(
        lat=lat, t=1.0, U=U, beta=beta, dtau=dtau, mu=mu,
        n_therm=0, n_meas=2, n_bins=2, seed=seed, param_stamp="ratio-check"
    )
    lam = hs_lambda(U, dtau)
    A = transfer_matrix(lat.K, mu, dtau)
    rng = np.random.default_rng(seed)
    flips_per_cfg = int(np.ceil(n_trials / n_configs))
    trials = []
    cand_names = ("Gl_ii", "G0_ii", "one_minus_Gl_ii", "one_minus_G0_ii")
    cand_dev = {name: 0.0 for name in cand_names}
    selected_dev = 0.0
    for cfg in range(n_configs):
        s = (rng.integers(0, 2, size=(L, N)).astype(float) * 2.0 - 1.0)
        # B slices and slice Green functions (default physical construction)
        Bs_up = [B_slice(A, lam, s[l], +1) for l in range(L)]
        Bs_dn = [B_slice(A, lam, s[l], -1) for l in range(L)]
        G0_up = green_from_M(product_B(Bs_up))
        G0_dn = green_from_M(product_B(Bs_dn))
        for _ in range(flips_per_cfg):
            if len(trials) >= n_trials:
                break
            l = int(rng.integers(0, L))
            i = int(rng.integers(0, N))
            s_old = float(s[l, i])
            brute = ratio_bruteforce(params, s, l, i)
            Gl_up = green_slice(Bs_up, l)
            Gl_dn = green_slice(Bs_dn, l)
            X = {
                "Gl_ii": (float(Gl_up[i, i]), float(Gl_dn[i, i])),
                "G0_ii": (float(G0_up[i, i]), float(G0_dn[i, i])),
                "one_minus_Gl_ii": (1.0 - float(Gl_up[i, i]), 1.0 - float(Gl_dn[i, i])),
                "one_minus_G0_ii": (1.0 - float(G0_up[i, i]), 1.0 - float(G0_dn[i, i])),
            }
            f_up = float(np.exp(-2.0 * (+1) * lam * s_old) - 1.0)
            f_dn = float(np.exp(-2.0 * (-1) * lam * s_old) - 1.0)
            pred = {}
            for name in cand_names:
                xu, xd = X[name]
                pu = 1.0 + f_up * xu
                pd = 1.0 + f_dn * xd
                dev = max(
                    abs(pu - brute["R_up"]),
                    abs(pd - brute["R_dn"]),
                    abs(pu * pd - brute["R"]),
                )
                pred[name] = (pu, pd, dev)
                cand_dev[name] = max(cand_dev[name], dev)
            # selected prediction under mutant (None -> Gl_ii)
            if mutant in (None, "ratio_one_minus_G", "ratio_missing_factor2"):
                pu = ratio_formula(float(Gl_up[i, i]), +1, lam, s_old, mutant=mutant)
                pd = ratio_formula(float(Gl_dn[i, i]), -1, lam, s_old, mutant=mutant)
                dev_sel = max(
                    abs(pu - brute["R_up"]),
                    abs(pd - brute["R_dn"]),
                    abs(pu * pd - brute["R"]),
                )
            elif mutant == "ratio_wrong_slice_G0":
                pu = ratio_formula(float(G0_up[i, i]), +1, lam, s_old, mutant=None)
                pd = ratio_formula(float(G0_dn[i, i]), -1, lam, s_old, mutant=None)
                dev_sel = max(
                    abs(pu - brute["R_up"]),
                    abs(pd - brute["R_dn"]),
                    abs(pu * pd - brute["R"]),
                )
            else:
                raise AssertionError("unreachable")
            selected_dev = max(selected_dev, dev_sel)
            trials.append({
                "config": cfg, "l": l, "i": i, "s_old": s_old,
                "R_up_brute": brute["R_up"], "R_dn_brute": brute["R_dn"],
                "R_brute": brute["R"], "R_pred_selected": pu * pd,
                "dev_selected": dev_sel,
            })
    tol = 1e-8
    wrong_candidates = [n for n in cand_names if n != "Gl_ii"]
    min_wrong_dev = min(cand_dev[n] for n in wrong_candidates)
    discriminative = min_wrong_dev > 1e-2
    # A mutant must fail by its numerical error, never by its label.
    passed = (selected_dev < tol) and discriminative
    return {
        "name": "check_ratio_formula",
        "what": (
            "det ratio formula on L=6 random configs, 40 random flip proposals: "
            "identify X as (G_l)_{ii} (not G_0, not 1-G)"
        ),
        "expected": (
            "selected X=(G_l)_{ii} max deviation < 1e-8; wrong candidates (G_0, 1-G_l, 1-G_0) "
            "must deviate > 1e-2 so the test is discriminative"
        ),
        "measured": {
            "n_trials": len(trials),
            "n_configs": n_configs,
            "candidate_max_dev": cand_dev,
            "selected_dev": selected_dev,
            "min_wrong_candidate_dev": min_wrong_dev,
            "determined_X": "(G_l)_{ii}: diagonal of the slice-l Green function G_l = C_l(I+C_l)^{-1}",
            "not_G0": True,
            "not_one_minus_G": True,
            "trials": trials,
        },
        "max_dev": selected_dev,
        "tolerance": tol,
        "passed": bool(passed),
        "error_targets": (
            "wrong time slice (G_0 instead of G_l), G replaced by 1-G, missing factor 2 "
            "in exp(-2 sigma lambda s), using flipped s, wrong B product/order"
        ),
        "blind_spots": (
            "Diagonal only, so blind to Green-function transpose; blind to sign reweighting, "
            "Metropolis acceptance implementation, measurement formulas, and ED."
        ),
        "conclusion": "PASS" if passed else "FAIL",
    }


def check_half_filling(result_mu0: dict[str, Any]) -> dict[str, Any]:
    """Check 4: at mu=0, <N>=4 (dev<1e-3) and all signs +1 (mean sign=1)."""
    n_mean = float(result_mu0["dqmc"]["N"]["mean"])
    n_err = float(result_mu0["dqmc"]["N"]["err_bin"])
    sign_mean = float(result_mu0["sign"]["mean"])
    sign_err = float(result_mu0["sign"]["err_bin"])
    dev_n = abs(n_mean - 4.0)
    tol_n = 1e-3
    passed = (dev_n < tol_n) and (sign_mean == 1.0) and (sign_err == 0.0)
    return _base_check(
        name="check_half_filling",
        what="mu=0 half filling: <N>=4 and <sign>=1 exactly (all samples sign=+1)",
        expected="|<N>-4| < 1e-3; <sign> == 1.0 with zero error (all samples +1)",
        measured={
            "N_mean": n_mean,
            "N_err_bin": n_err,
            "N_dev": dev_n,
            "sign_mean": sign_mean,
            "sign_err_bin": sign_err,
            "n_per_site": float(result_mu0["dqmc"]["n"]["mean"]),
        },
        max_dev=dev_n,
        tolerance=tol_n,
        passed=bool(passed),
        error_targets=(
            "particle-hole transformation bugs, asymmetric spin lambda sign in B_l, "
            "wrong sign weight/sampling, missing spin species"
        ),
        blind_spots=(
            "mu sign flip is invisible at mu=0 (need non-zero mu ED comparison); "
            "overall weight constant; Green transpose; ratio formula if main uses full recompute."
        ),
        conclusion="PASS" if passed else "FAIL",
    )


def check_ed_comparison(
    dqmc_results: dict[float, dict[str, Any]],
    ed_results: dict[float, dict[str, Any]],
) -> dict[str, Any]:
    """Check 3(b): four-mu DQMC vs ED comparison for E, n, d."""
    tol_E, tol_n, tol_d = 0.15, 0.01, 0.01
    rows = []
    all_pass = True
    max_E = max_n = max_d = 0.0
    for mu in sorted(ed_results.keys()):
        if mu not in dqmc_results:
            raise KeyError(f"missing DQMC result for mu={mu}")
        dres = dqmc_results[mu]
        d = dres["dqmc"]
        e = ed_results[mu]
        dE = float(d["E"]["mean"] - e["E"])
        dn = float(d["n"]["mean"] - e["n"])
        dd = float(d["d"]["mean"] - e["d"])
        e_err = float(d["E"]["err_bin"])
        n_err = float(d["n"]["err_bin"])
        d_err = float(d["d"]["err_bin"])
        ok = (abs(dE) <= tol_E) and (abs(dn) <= tol_n) and (abs(dd) <= tol_d)
        all_pass = all_pass and ok
        max_E = max(max_E, abs(dE))
        max_n = max(max_n, abs(dn))
        max_d = max(max_d, abs(dd))
        rows.append({
            "mu": mu,
            "E_dqmc": d["E"]["mean"], "E_err": e_err, "E_ed": e["E"], "dE": dE,
            "n_dqmc": d["n"]["mean"], "n_err": n_err, "n_ed": e["n"], "dn": dn,
            "d_dqmc": d["d"]["mean"], "d_err": d_err, "d_ed": e["d"], "dd": dd,
            "E_passed": abs(dE) <= tol_E,
            "n_passed": abs(dn) <= tol_n,
            "d_passed": abs(dd) <= tol_d,
            "passed": ok,
        })
    return {
        "name": "check_ed_comparison",
        "what": "DQMC vs grand-canonical ED at four mu (beta=4, U=4, dtau=0.125)",
        "expected": f"|dE| <= {tol_E}, |dn| <= {tol_n}, |dd| <= {tol_d} for all mu",
        "measured": {
            "rows": rows,
            "max_abs_dE": max_E,
            "max_abs_dn": max_n,
            "max_abs_dd": max_d,
        },
        "max_dev": max(max_E, max_n, max_d),
        "tolerance": {"E": tol_E, "n": tol_n, "d": tol_d},
        "passed": bool(all_pass),
        "error_targets": (
            "missing -mu N in energy, mu position/sign in B_l, wrong reweighting, "
            "canonical vs grand canonical ensemble, wrong beta/bonds/sign, Trotter implementation"
        ),
        "blind_spots": (
            "Blind to overall weight constant, Green transpose, HS constant exp(-a/4), "
            "and factors affecting only Z/free energy; ratio formula if main uses full recompute."
        ),
        "conclusion": "PASS" if all_pass else "FAIL",
    }


def run_mutant_suite(
    seed: int = 4242,
    include_short_dqmc_runs: bool = True,
) -> dict[str, Any]:
    """Deliberate-error suite: verify checks fail for the right mutants and are blind as documented."""
    lat = make_chain(4)

    def _short_params(mu: float, s: int) -> DQMCParams:
        return DQMCParams(
            lat=lat, t=1.0, U=4.0, beta=4.0, dtau=0.125, mu=mu,
            n_therm=60, n_meas=200, n_bins=20, seed=s, param_stamp="mutant-suite",
        )

    out: dict[str, Any] = {"cases": {}, "all_targeted_checks_sensitive": True}

    # --- Required mutant 1: flip the lambda sign of ONE spin (down) ---
    if include_short_dqmc_runs:
        r_flip = run_dqmc(_short_params(0.0, seed + 1), mutant="flip_spin_lam_sign")
        hf_flip = check_half_filling(r_flip)
    else:
        r_flip = None
        hf_flip = None
    # both spins flipped simultaneously == global s -> -s, weight invariant
    p_w = DQMCParams(lat=lat, U=4.0, beta=4.0, dtau=0.125, mu=0.3,
                     n_therm=0, n_meas=2, n_bins=2, seed=seed)
    rng = np.random.default_rng(seed + 11)
    s_rand = (rng.integers(0, 2, size=(32, 4)).astype(float) * 2.0 - 1.0)
    w_plus = weight_and_sign(p_w, s_rand)
    w_minus = weight_and_sign(p_w, -s_rand)
    both_flip_rel = abs(w_plus["w"] - w_minus["w"]) / abs(w_plus["w"])
    if include_short_dqmc_runs:
        sens1 = (not hf_flip["passed"]) and (hf_flip["measured"]["N_dev"] > 1e-3)
        out["cases"]["flip_spin_lam_sign_one_spin"] = {
            "targeted_check": "check_half_filling (mu=0)",
            "expected_to_fail": True,
            "failed_as_expected": bool(sens1),
            "evidence": {
                "short_run_sign_mean": r_flip["sign"]["mean"],
                "short_run_N_mean": hf_flip["measured"]["N_mean"],
                "short_run_N_dev": hf_flip["measured"]["N_dev"],
                "short_run_half_check_passed": hf_flip["passed"],
                "note": "same-sign coupling without density shift: particle count near 8 instead of 4",
            },
        }
        out["all_targeted_checks_sensitive"] &= bool(sens1)
    out["cases"]["both_spins_flip_invariant"] = {
        "targeted_check": "weight invariance under s -> -s (complementarity demo)",
        "expected_to_fail": False,
        "relative_change": float(both_flip_rel),
        "invariant_as_expected": bool(both_flip_rel < 1e-12),
    }

    out["all_targeted_checks_sensitive"] &= bool(both_flip_rel < 1e-12)

    # --- Required mutant 2: remove mu from B_l ---
    if include_short_dqmc_runs:
        r_drop = run_dqmc(_short_params(1.2, seed + 2), mutant="drop_mu_from_B")
        ed12 = ed_thermo(lat, U=4.0, beta=4.0, mu=1.2)
        dE = abs(r_drop["dqmc"]["E"]["mean"] - ed12["E"])
        dn = abs(r_drop["dqmc"]["n"]["mean"] - ed12["n"])
        sens2 = (dE > 0.15) or (dn > 0.01)
        # mu=0 is blind to the mutation: weight identical to default
        s_test = rng.integers(0, 2, size=(32, 4)).astype(float) * 2.0 - 1.0
        p0 = DQMCParams(lat=lat, U=4.0, beta=4.0, dtau=0.125, mu=0.0,
                        n_therm=0, n_meas=2, n_bins=2, seed=seed)
        w0_default = weight_and_sign(p0, s_test)
        w0_drop = weight_and_sign(p0, s_test, mutant="drop_mu_from_B")
        blind_mu0 = abs(w0_default["w"] - w0_drop["w"]) / abs(w0_default["w"])
        out["cases"]["drop_mu_from_B"] = {
            "targeted_check": "DQMC vs ED at nonzero mu (mu=1.2 short run)",
            "expected_to_fail": True,
            "failed_as_expected": bool(sens2),
            "evidence": {
                "short_run_E": r_drop["dqmc"]["E"]["mean"],
                "ED_E_mu1.2": ed12["E"],
                "abs_dE": dE,
                "short_run_n": r_drop["dqmc"]["n"]["mean"],
                "ED_n_mu1.2": ed12["n"],
                "abs_dn": dn,
                "mu0_weight_relative_change": float(blind_mu0),
                "note": "mu=0 is blind to this mutant; mu!=0 catches it",
            },
        }
        out["all_targeted_checks_sensitive"] &= bool(sens2)

    # --- Required mutant 3: G -> 1-G in ratio formula ---
    r_ratio = check_ratio_formula(mutant="ratio_one_minus_G")
    sens3 = (not r_ratio["passed"]) and (r_ratio["measured"]["selected_dev"] > 1e-2)
    out["cases"]["ratio_one_minus_G"] = {
        "targeted_check": "check_ratio_formula",
        "expected_to_fail": True,
        "failed_as_expected": bool(sens3),
        "evidence": {
            "selected_dev": r_ratio["measured"]["selected_dev"],
            "candidate_max_dev": r_ratio["measured"]["candidate_max_dev"],
            "passed": r_ratio["passed"],
        },
    }
    out["all_targeted_checks_sensitive"] &= bool(sens3)

    # --- Extra mutants ---
    r_m2 = check_ratio_formula(mutant="ratio_missing_factor2")
    out["cases"]["ratio_missing_factor2"] = {
        "targeted_check": "check_ratio_formula",
        "expected_to_fail": True,
        "failed_as_expected": bool((not r_m2["passed"]) and r_m2["measured"]["selected_dev"] > 1e-2),
        "evidence": {"selected_dev": r_m2["measured"]["selected_dev"]},
    }
    out["all_targeted_checks_sensitive"] &= out["cases"]["ratio_missing_factor2"]["failed_as_expected"]

    r_ws = check_ratio_formula(mutant="ratio_wrong_slice_G0")
    out["cases"]["ratio_wrong_slice_G0"] = {
        "targeted_check": "check_ratio_formula",
        "expected_to_fail": True,
        "failed_as_expected": bool((not r_ws["passed"]) and r_ws["measured"]["selected_dev"] > 1e-2),
        "evidence": {"selected_dev": r_ws["measured"]["selected_dev"]},
    }
    out["all_targeted_checks_sensitive"] &= out["cases"]["ratio_wrong_slice_G0"]["failed_as_expected"]

    r_q = check_hs_identity(mutant="hs_drop_quarter")
    out["cases"]["hs_drop_quarter"] = {
        "targeted_check": "check_hs_identity",
        "expected_to_fail": True,
        "failed_as_expected": bool((not r_q["passed"]) and r_q["max_dev"] > 1e-2),
        "evidence": {"max_dev": r_q["max_dev"]},
        "note": "global constant in weight does not affect normalized DQMC observables; only HS identity/check1 catches it",
    }
    out["all_targeted_checks_sensitive"] &= out["cases"]["hs_drop_quarter"]["failed_as_expected"]

    r_tr = check_fock_trace(mutant="green_transpose")
    out["cases"]["green_transpose"] = {
        "targeted_check": "check_fock_trace (complex Peierls h)",
        "expected_to_fail": True,
        "failed_as_expected": bool((not r_tr["passed"]) and r_tr["measured"]["green_dev_vs_Gji"] > 1e-2),
        "evidence": {
            "green_dev_vs_Gji": r_tr["measured"]["green_dev_vs_Gji"],
            "discriminator": r_tr["measured"]["discriminator_max_G_minus_GT"],
        },
    }
    out["all_targeted_checks_sensitive"] &= out["cases"]["green_transpose"]["failed_as_expected"]

    if include_short_dqmc_runs:
        r_nomu = run_dqmc(_short_params(1.2, seed + 3), mutant="missing_mu_in_energy")
        ed12 = ed_thermo(lat, U=4.0, beta=4.0, mu=1.2)
        dE = abs(r_nomu["dqmc"]["E"]["mean"] - ed12["E"])
        sens_nomu = dE > 0.15
        out["cases"]["missing_mu_in_energy"] = {
            "targeted_check": "ED comparison at mu=1.2",
            "expected_to_fail": True,
            "failed_as_expected": bool(sens_nomu),
            "evidence": {"abs_dE": dE, "E_short_run": r_nomu["dqmc"]["E"]["mean"], "ED_E": ed12["E"]},
            "note": "mu=0 is blind to missing -mu N in energy; mu!=0 catches it",
        }
        out["all_targeted_checks_sensitive"] &= bool(sens_nomu)

    # no_reweight synthetic (sign correlation)
    from .dqmc import analyze_reweighted
    n_bins = 20
    signs = np.array([1.0] * 75 + [-1.0] * 25).repeat(n_bins)
    obs = np.array([2.0] * 75 + [0.0] * 25).repeat(n_bins)
    rw = analyze_reweighted({"O": obs}, signs, n_bins=n_bins)
    nv = analyze_reweighted({"O": obs}, signs, n_bins=n_bins, mutant="no_reweight")
    bias = abs(rw["observables"]["O"]["mean"] - nv["observables"]["O"]["mean"])
    out["cases"]["no_reweight"] = {
        "targeted_check": "synthetic sign-correlated reweighting",
        "expected_to_fail": True,
        "failed_as_expected": bool(bias > 1e-2),
        "evidence": {
            "reweighted_mean": rw["observables"]["O"]["mean"],
            "naive_mean": nv["observables"]["O"]["mean"],
            "bias": bias,
        },
    }
    out["all_targeted_checks_sensitive"] &= out["cases"]["no_reweight"]["failed_as_expected"]

    # unknown mutant must raise ValueError
    raised = False
    try:
        weight_and_sign(p_w, s_rand, mutant="definitely_unknown_mutant")
    except ValueError:
        raised = True
    out["cases"]["unknown_mutant_raises"] = {
        "targeted_check": "mutant keyword validation",
        "expected_to_fail": True,
        "failed_as_expected": bool(raised),
        "evidence": {"raised_ValueError": raised},
    }
    out["all_targeted_checks_sensitive"] &= bool(raised)
    return out
