# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Determinant QMC core: weights, Green functions, ratio formula, sampling, measurement.

Conventions: model conventions.
Main sampling uses full recomputation of the determinant weight at every proposal
(direct update); the rank-one ratio formula is verified in
checks.check_ratio_formula and implemented in the fast-update optional task.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .model import Lattice, hopping_matrix, hs_lambda, transfer_matrix, validate_mutant

ALL_RUN_MUTANTS = {
    None,
    "hs_exp_lambda",
    "flip_spin_lam_sign",
    "drop_mu_from_B",
    "missing_mu_in_energy",
    "no_reweight",
    "b_product_reverse",
}
MUTANT_BUILD = {None, "flip_spin_lam_sign", "b_product_reverse"}


@dataclass(frozen=True)
class DQMCParams:
    lat: Lattice
    t: float = 1.0
    U: float = 4.0
    beta: float = 4.0
    dtau: float = 0.125
    mu: float = 0.0
    n_therm: int = 600
    n_meas: int = 2000
    n_bins: int = 20
    seed: int = 2026
    param_stamp: str = ""

    def __post_init__(self) -> None:
        if self.dtau <= 0 or self.beta <= 0:
            raise ValueError("beta and dtau must be positive")
        L = int(round(self.beta / self.dtau))
        if L <= 0:
            raise ValueError("L must be positive")
        if abs(L * self.dtau - self.beta) > 1e-9:
            raise ValueError(
                f"beta={self.beta} is not an integer multiple of dtau={self.dtau}"
            )
        if self.n_bins < 2 or self.n_meas < self.n_bins:
            raise ValueError("need n_bins>=2 and n_meas>=n_bins")
        if self.n_therm < 0:
            raise ValueError("n_therm must be nonnegative")

    @property
    def L(self) -> int:
        return int(round(self.beta / self.dtau))


def prepare_context(params: DQMCParams, mutant: str | None = None) -> dict[str, Any]:
    validate_mutant(mutant, ALL_RUN_MUTANTS)
    lat = params.lat
    A = transfer_matrix(
        hopping_matrix(lat.N, lat.bonds, params.t),
        params.mu,
        params.dtau,
        mutant=("drop_mu_from_B" if mutant == "drop_mu_from_B" else None),
    )
    lam = hs_lambda(
        params.U,
        params.dtau,
        mutant=("hs_exp_lambda" if mutant == "hs_exp_lambda" else None),
    )
    return {
        "lat": lat,
        "N": lat.N,
        "L": params.L,
        "A": A,
        "lam": lam,
        "U": params.U,
        "beta": params.beta,
        "dtau": params.dtau,
        "mu": params.mu,
        "t": params.t,
        "ep": float(np.exp(lam)),
        "em": float(np.exp(-lam)),
    }


def _build_M(
    s: np.ndarray,
    sigma: int,
    lam: float,
    A: np.ndarray,
    ep: float,
    em: float,
    U: float,
    mutant: str | None = None,
) -> np.ndarray:
    """Build M^sigma = B_{L-1}...B_0 using precomputed exp(+-lambda)."""
    validate_mutant(mutant, MUTANT_BUILD)
    N = A.shape[0]
    L = s.shape[0]
    sig = sigma if U > 0 else +1
    if mutant == "flip_spin_lam_sign" and sigma == -1 and U > 0:
        sig = +1
    M = np.eye(N, dtype=float)
    reverse = mutant == "b_product_reverse"
    order = range(L) if reverse else range(L - 1, -1, -1)
    for l in order:
        row = s[l]
        if sig == +1:
            d = np.where(row > 0, ep, em)
        else:
            d = np.where(row > 0, em, ep)
        B = A * d[None, :]
        M = M @ B
    return M


def _signed_exp(sign: int, logabs: float) -> float:
    """Return sign * exp(logabs) safely; preserve the individual sign on overflow."""
    if logabs >= 700.0:
        return float(sign) * float("inf")
    return float(sign) * float(np.exp(logabs))


def weight_from_context(
    ctx: Mapping[str, Any], s: np.ndarray, mutant: str | None = None
) -> dict[str, Any]:
    """Compute w(s) including sign/log|w| from precomputed context."""
    validate_mutant(mutant, MUTANT_BUILD)
    lam = ctx["lam"]
    A = ctx["A"]
    U = ctx["U"]
    ep = ctx["ep"]
    em = ctx["em"]
    N = ctx["N"]
    I = np.eye(N)
    M_up = _build_M(s, +1, lam, A, ep, em, U, mutant=mutant)
    if U > 0:
        M_dn = _build_M(s, -1, lam, A, ep, em, U, mutant=mutant)
    else:
        M_dn = M_up.copy()
    su, lu = np.linalg.slogdet(I + M_up)
    sd, ld = np.linalg.slogdet(I + M_dn)
    su_i = int(np.round(su.real)) if np.isreal(su) else int(np.sign(su.real))
    sd_i = int(np.round(sd.real)) if np.isreal(sd) else int(np.sign(sd.real))
    if U < 0:
        log_scalar = -lam * float(np.sum(s))
    else:
        log_scalar = 0.0
    logabs = float(lu + ld + log_scalar)
    sign_prod = su_i * sd_i
    if sign_prod == 0:
        abs_w = 0.0
        w = 0.0
    else:
        # keep exp within double range
        abs_w = float(np.exp(logabs)) if logabs < 700.0 else float("inf")
        w = sign_prod * abs_w
    return {
        "M_up": M_up,
        "M_dn": M_dn,
        "logabs_up": float(lu),
        "logabs_dn": float(ld),
        "logabs_scalar": float(log_scalar),
        "logabs": logabs,
        "abs_w": abs_w,
        "w": w,
        "sign": int(sign_prod),
        "det_up": _signed_exp(su_i, float(lu)),
        "det_dn": _signed_exp(sd_i, float(ld)),
    }


def weight_and_sign(
    params: DQMCParams, s: np.ndarray, mutant: str | None = None
) -> dict[str, Any]:
    validate_mutant(mutant, ALL_RUN_MUTANTS)
    ctx = prepare_context(params, mutant=mutant)
    bmut = mutant if mutant in ("flip_spin_lam_sign", "b_product_reverse") else None
    res = weight_from_context(ctx, s, mutant=bmut)
    res["lam"] = ctx["lam"]
    res["L"] = ctx["L"]
    return res


def green_from_M(M: np.ndarray, mutant: str | None = None) -> np.ndarray:
    """G = I - (I+M)^{-1} = M(I+M)^{-1}."""
    validate_mutant(mutant, {None, "green_transpose"})
    N = M.shape[0]
    I = np.eye(N)
    G = I - np.linalg.inv(I + M)
    if mutant == "green_transpose":
        G = G.T
    return G


def green_all(
    params: DQMCParams, s: np.ndarray, mutant: str | None = None
) -> dict[str, Any]:
    validate_mutant(mutant, ALL_RUN_MUTANTS)
    ctx = prepare_context(params, mutant=mutant)
    bmut = mutant if mutant in ("flip_spin_lam_sign", "b_product_reverse") else None
    w = weight_from_context(ctx, s, mutant=bmut)
    G_up = green_from_M(w["M_up"])
    G_dn = green_from_M(w["M_dn"])
    return {
        "G_up": G_up,
        "G_dn": G_dn,
        "M_up": w["M_up"],
        "M_dn": w["M_dn"],
        "w": w,
    }


def _ordered_product(seq: list[np.ndarray], reverse: bool = False) -> np.ndarray:
    """Normal: seq[-1] @ ... @ seq[0]; reverse: seq[0] @ ... @ seq[-1]."""
    if len(seq) == 0:
        raise ValueError("empty sequence")
    N = seq[0].shape[0]
    M = np.eye(N, dtype=float)
    iterable = reversed(seq) if reverse else seq
    for B in iterable:
        M = B @ M
    return M


def compute_C_l(
    Bs: list[np.ndarray], l: int, mutant: str | None = None
) -> np.ndarray:
    """C_l = B_{l-1}...B_0 B_{L-1}...B_l."""
    validate_mutant(mutant, {None, "b_product_reverse"})
    L = len(Bs)
    if not (0 <= l < L):
        raise ValueError(f"slice l={l} out of range for L={L}")
    reverse = mutant == "b_product_reverse"
    N = Bs[0].shape[0]
    first = np.eye(N, dtype=float) if l == 0 else _ordered_product(Bs[:l], reverse=reverse)
    second = _ordered_product(Bs[l:], reverse=reverse)
    return first @ second


def green_slice(
    Bs: list[np.ndarray], l: int, mutant: str | None = None
) -> np.ndarray:
    validate_mutant(mutant, {None, "green_transpose", "b_product_reverse"})
    cmut = "b_product_reverse" if mutant == "b_product_reverse" else None
    C = compute_C_l(Bs, l, mutant=cmut)
    gmut = "green_transpose" if mutant == "green_transpose" else None
    return green_from_M(C, mutant=gmut)


def ratio_formula(
    G_diag_i: float,
    sigma: int,
    lam: float,
    s_old: float,
    mutant: str | None = None,
) -> float:
    """R^sigma = 1 + f^sigma * (G_l)_{ii}, f = exp(-2 sigma lam s_old) - 1."""
    validate_mutant(mutant, {None, "ratio_one_minus_G", "ratio_missing_factor2"})
    if mutant == "ratio_missing_factor2":
        f = float(np.exp(-sigma * lam * s_old) - 1.0)
    else:
        f = float(np.exp(-2.0 * sigma * lam * s_old) - 1.0)
    X = (1.0 - G_diag_i) if mutant == "ratio_one_minus_G" else G_diag_i
    return 1.0 + f * X


def ratio_bruteforce(
    params: DQMCParams, s: np.ndarray, l: int, i: int
) -> dict[str, Any]:
    """Brute-force det ratios for flipping s[l,i] -> -s[l,i]."""
    L, N = s.shape
    if not (0 <= l < L and 0 <= i < N):
        raise ValueError(f"invalid flip site (l={l}, i={i})")
    old = weight_and_sign(params, s)
    s_new = s.copy()
    s_new[l, i] = -s_new[l, i]
    new = weight_and_sign(params, s_new)
    R_up = new["det_up"] / old["det_up"]
    R_dn = new["det_dn"] / old["det_dn"]
    # Attractive density HS has the extra scalar exp(-lambda sum s).
    scalar_ratio = float(np.exp(new["logabs_scalar"] - old["logabs_scalar"]))
    return {
        "R_up": float(R_up),
        "R_dn": float(R_dn),
        "R": float(R_up * R_dn * scalar_ratio),
        "old_sign": old["sign"],
        "new_sign": new["sign"],
    }


def sweep_full_recompute(
    s: np.ndarray,
    cached: dict[str, Any],
    ctx: Mapping[str, Any],
    rng: np.random.Generator,
    mutant_build: str | None = None,
) -> tuple[dict[str, Any], int]:
    """One sweep: L*N random single-site proposals with full weight recomputation.

    Updates ``s`` in place; returns (cached_weight, accepted_count).
    """
    L, N = s.shape
    accepted = 0
    for _ in range(L * N):
        l = int(rng.integers(0, L))
        i = int(rng.integers(0, N))
        s[l, i] = -s[l, i]
        new = weight_from_context(ctx, s, mutant=mutant_build)
        log_ratio = new["logabs"] - cached["logabs"]
        if log_ratio >= 0.0:
            accept = True
        elif log_ratio == -np.inf:
            accept = False
        else:
            accept = bool(rng.random() < np.exp(log_ratio))
        if accept:
            cached = new
            accepted += 1
        else:
            s[l, i] = -s[l, i]
    return cached, accepted


def observable_from_G(
    G_up: np.ndarray,
    G_dn: np.ndarray,
    lat: Lattice,
    mu: float,
    t: float,
    U: float,
    mutant: str | None = None,
) -> dict[str, float]:
    validate_mutant(mutant, {None, "missing_mu_in_energy"})
    N = lat.N
    Gu = np.asarray(G_up.real, dtype=float)
    Gd = np.asarray(G_dn.real, dtype=float)
    K = 0.0
    for i, j in lat.bonds:
        K += -t * ((Gu[i, j] + Gu[j, i]) + (Gd[i, j] + Gd[j, i]))
    du = np.diag(Gu)
    dd = np.diag(Gd)
    V = float(U * np.sum(du * dd - 0.5 * (du + dd) + 0.25))
    Ntot = float(np.sum(du + dd))
    n = Ntot / N
    d = float(np.sum(du * dd) / N)
    E = float(K + V - (0.0 if mutant == "missing_mu_in_energy" else mu * Ntot))
    return {"K": float(K), "V": V, "N": Ntot, "n": n, "d": d, "E": E}


def analyze_reweighted(
    obs: Mapping[str, np.ndarray],
    signs: np.ndarray,
    n_bins: int,
    mutant: str | None = None,
) -> dict[str, Any]:
    """Full-sample reweighted ratio for central values; bin ratios for error bars.

    The jackknife error is NaN if the full ratio or any leave-one-bin-out
    ratio is undefined; dropping a replicate would invalidate its normalization.
    """
    validate_mutant(mutant, {None, "no_reweight"})
    signs = np.asarray(signs, dtype=float)
    M = len(signs)
    if M < n_bins or n_bins < 2:
        raise ValueError("need n_meas >= n_bins >= 2")
    chunks = np.array_split(np.arange(M), n_bins)
    sign_mean = float(np.mean(signs))
    sign_bin_means = np.array([np.mean(signs[idx]) for idx in chunks], dtype=float)
    sign_err = float(np.std(sign_bin_means, ddof=1) / np.sqrt(n_bins))
    out: dict[str, Any] = {
        "sign": {
            "mean": sign_mean,
            "err_bin": sign_err,
            "bin_means": sign_bin_means.tolist(),
        },
        "n_bins": n_bins,
        "n_meas": M,
        "observables": {},
    }
    total_den = float(np.sum(signs))
    for key, arr in obs.items():
        arr = np.asarray(arr, dtype=float)
        if mutant == "no_reweight":
            central = float(np.mean(arr))
            bin_vals = np.array([np.mean(arr[idx]) for idx in chunks])
            stderr_bin = float(np.std(bin_vals, ddof=1) / np.sqrt(n_bins))
            # jackknife over bins for mean
            jk = (M * central - np.array([np.sum(arr[idx]) for idx in chunks])) / (M - np.array([len(idx) for idx in chunks]))
            jk_mean = float(np.mean(jk))
            stderr_jk = float(np.sqrt((n_bins - 1) / n_bins * np.sum((jk - jk_mean) ** 2)))
            out["observables"][key] = {
                "mean": central,
                "err_bin": stderr_bin,
                "err_jackknife": stderr_jk,
                "bin_values": bin_vals.tolist(),
                "no_reweight": True,
            }
            continue
        if total_den == 0.0:
            central = float("nan")
        else:
            central = float(np.dot(signs, arr) / total_den)
        bin_vals = []
        for idx in chunks:
            den_b = float(np.sum(signs[idx]))
            num_b = float(np.dot(signs[idx], arr[idx]))
            bin_vals.append(num_b / den_b if den_b != 0.0 else np.nan)
        bin_vals = np.asarray(bin_vals, dtype=float)
        # Do not discard singular bins and still divide by sqrt(all bins).
        stderr_bin = (float(np.std(bin_vals, ddof=1) / np.sqrt(n_bins))
                      if total_den != 0 and np.isfinite(bin_vals).all() else float("nan"))
        # jackknife leave-one-bin-out ratios
        nums_b = np.array([np.dot(signs[idx], arr[idx]) for idx in chunks])
        dens_b = np.array([np.sum(signs[idx]) for idx in chunks])
        jk = []
        for b in range(n_bins):
            den_rest = total_den - dens_b[b]
            num_rest = float(np.sum(signs * arr)) - nums_b[b]
            jk.append(num_rest / den_rest if den_rest != 0.0 else np.nan)
        jk = np.asarray(jk, dtype=float)
        if total_den == 0.0 or np.isnan(jk).any():
            stderr_jk = float("nan")
        else:
            jk_mean = float(np.mean(jk))
            stderr_jk = float(
                np.sqrt((n_bins - 1) / n_bins * np.sum((jk - jk_mean) ** 2))
            )
        out["observables"][key] = {
            "mean": central,
            "err_bin": stderr_bin,
            "err_jackknife": stderr_jk,
            "bin_values": bin_vals.tolist(),
        }
    return out


def run_dqmc(
    params: DQMCParams,
    mutant: str | None = None,
    collect_trace: bool = False,
) -> dict[str, Any]:
    validate_mutant(mutant, ALL_RUN_MUTANTS)
    ctx = prepare_context(params, mutant=mutant)
    L = params.L
    N = params.lat.N
    bmut = mutant if mutant in ("flip_spin_lam_sign", "b_product_reverse") else None
    rng = np.random.default_rng(params.seed)
    s = (rng.integers(0, 2, size=(L, N)).astype(float) * 2.0 - 1.0)
    cached = weight_from_context(ctx, s, mutant=bmut)
    accepted_total = 0
    tried_total = 0
    for _ in range(params.n_therm):
        cached, acc = sweep_full_recompute(s, cached, ctx, rng, mutant_build=bmut)
        accepted_total += acc
        tried_total += L * N
    keys = ("K", "V", "N", "n", "d", "E")
    obs = {k: np.zeros(params.n_meas, dtype=float) for k in keys}
    signs = np.zeros(params.n_meas, dtype=int)
    omut = "missing_mu_in_energy" if mutant == "missing_mu_in_energy" else None
    acc_meas = 0
    tried_meas = 0
    for m in range(params.n_meas):
        cached, acc = sweep_full_recompute(s, cached, ctx, rng, mutant_build=bmut)
        accepted_total += acc
        tried_total += L * N
        acc_meas += acc
        tried_meas += L * N
        G_up = green_from_M(cached["M_up"])
        G_dn = green_from_M(cached["M_dn"])
        o = observable_from_G(
            G_up, G_dn, params.lat, params.mu, params.t, params.U, mutant=omut
        )
        for k in keys:
            obs[k][m] = o[k]
        signs[m] = int(cached["sign"])
    anal = analyze_reweighted(
        obs,
        signs,
        params.n_bins,
        mutant=("no_reweight" if mutant == "no_reweight" else None),
    )
    result: dict[str, Any] = {
        "param_stamp": params.param_stamp,
        "lattice": params.lat.name,
        "N": N,
        "L": L,
        "t": params.t,
        "U": params.U,
        "beta": params.beta,
        "dtau": params.dtau,
        "mu": params.mu,
        "n_therm": params.n_therm,
        "n_meas": params.n_meas,
        "n_bins": params.n_bins,
        "seed": params.seed,
        "mutant": mutant,
        "acceptance_rate": float(accepted_total / tried_total) if tried_total else 0.0,
        "acceptance_rate_measure": float(acc_meas / tried_meas) if tried_meas else 0.0,
        "sign": anal["sign"],
        "dqmc": anal["observables"],
    }
    if collect_trace:
        result["samples"] = {
            "signs": signs.tolist(),
            **{k: obs[k].tolist() for k in keys},
        }
    return result


def diagnose_conditioning(
    params: DQMCParams, s: np.ndarray, mutant: str | None = None
) -> dict[str, Any]:
    """Compare log-scale slogdet weight with naive det and record condition numbers."""
    validate_mutant(mutant, ALL_RUN_MUTANTS)
    ctx = prepare_context(params, mutant=mutant)
    bmut = mutant if mutant in ("flip_spin_lam_sign", "b_product_reverse") else None
    w = weight_from_context(ctx, s, mutant=bmut)
    N = params.lat.N
    I = np.eye(N)
    det_up_naive = float(np.linalg.det(I + w["M_up"]))
    det_dn_naive = float(np.linalg.det(I + w["M_dn"]))
    cond_up = float(np.linalg.cond(I + w["M_up"]))
    cond_dn = float(np.linalg.cond(I + w["M_dn"]))
    prod_naive = det_up_naive * det_dn_naive
    naive_sign = int(np.sign(prod_naive)) if prod_naive != 0 else 0
    return {
        "sign_slogdet": int(w["sign"]),
        "sign_naive": naive_sign,
        "det_up_naive": det_up_naive,
        "det_dn_naive": det_dn_naive,
        "logabs_up": w["logabs_up"],
        "logabs_dn": w["logabs_dn"],
        "cond_up": cond_up,
        "cond_dn": cond_dn,
        "max_cond": max(cond_up, cond_dn),
        "log10_abs_w": w["logabs"] / np.log(10.0),
    }


def green_slices_all(Bs: list[np.ndarray]) -> np.ndarray:
    """Return array of G_l for l=0..L-1 in O(L) matrix products.

    C_l = (B_{l-1}...B_0)(B_{L-1}...B_l) = P_l Q_l with
    P_0=I, P_{l+1}=B_l P_l and Q_L=I, Q_l=Q_{l+1} B_l.
    """
    L = len(Bs)
    N = Bs[0].shape[0]
    P = [None] * L
    Q = [None] * L
    I = np.eye(N)
    cur = I
    for l in range(L):
        P[l] = cur
        cur = Bs[l] @ cur  # P_{l+1}
    cur = I
    for l in range(L - 1, -1, -1):
        cur = cur @ Bs[l]  # Q_l = Q_{l+1} B_l
        Q[l] = cur
    Gs = np.empty((L, N, N), dtype=float)
    for l in range(L):
        C = P[l] @ Q[l]
        Gs[l] = I - np.linalg.inv(I + C)
    return Gs
