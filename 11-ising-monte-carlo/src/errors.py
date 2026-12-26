# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""errors.py -- autocorrelation time (Sokal window), data blocking,
per-chain and multi-chain error estimates.

tau_int = 1/2 + sum_{t=1}^{W} C(t)/C(0),  W chosen self-consistently with W >= c*tau.
Corrected error = naive * sqrt(2*tau_int).
Four chains are independent Markov chains: combine means, error from the
scatter of the four chain means (not by concatenating series).
"""
from __future__ import annotations
import numpy as np
from scipy.fft import next_fast_len, rfft, irfft

_MUTANTS = {"none", "ignore_tau", "no_block_plateau"}


def _validate_mutant(mutant: str) -> None:
    if mutant not in _MUTANTS:
        raise ValueError(f"unknown mutant {mutant!r}; valid values are {sorted(_MUTANTS)}")


def _acf(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size
    x = x - x.mean()
    var = (x * x).mean()
    if var <= 0:
        return np.r_[1.0, np.full(n - 1, np.nan)]
    nfft = next_fast_len(2 * n)
    f = rfft(x, nfft)
    ac = irfft(f * np.conj(f), nfft)[:n]
    ac = ac / (n - np.arange(n))
    return ac / var


def tau_int(x, c: float = 6.0, max_frac: float = 0.1, mutant: str = "none") -> dict:
    """Sokal window with stability across three consecutive candidate windows.

    Each candidate in the stable run must independently meet W >= c*tau.
    An unresolved estimate is still returned for diagnostics; it is not valid
    just because a finite correction factor can be computed from it.
    """
    _validate_mutant(mutant)
    if not np.isfinite(c) or c <= 0 or not 0 < max_frac < 1:
        raise ValueError("expected c > 0 and 0 < max_frac < 1")
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size
    if not np.all(np.isfinite(x)) or (n and np.all(x == x[0])):
        return {"tau": 0.5, "W": 0, "ok": False, "capped": False,
                "n": n, "acf": np.array([1.0]), "status": "degenerate"}
    if n < 8:
        return {"tau": 0.5, "W": 0, "ok": False, "capped": True,
                "n": n, "acf": np.array([1.0]), "status": "too_short"}
    ac = _acf(x)
    wmax = min(n - 1, max(1, int(max_frac * n)))
    sums = 0.5 + np.cumsum(ac[1:wmax + 1])
    W = 1
    recent = []
    while True:
        tau_raw = float(sums[W - 1])
        tau = max(0.5, tau_raw)  # conservative floor, not a physical lower bound
        if W >= c * tau:
            recent = (recent + [tau_raw])[-3:]
            if (len(recent) == 3 and min(recent) > 0
                    and max(recent) - min(recent) <= 0.02 * recent[-1]):
                return {"tau": tau, "W": W, "ok": True, "capped": False,
                        "n": n, "acf": ac, "status": "stable"}
        else:
            recent = []
        if W == wmax:
            return {"tau": tau, "W": W, "ok": False, "capped": True,
                    "n": n, "acf": ac, "status": "capped"}
        # Grow by roughly sqrt(2): a three-window run spans about a factor
        # of two in lag, without jumping far into the noisy ACF tail.
        W = min(max(W + 1, int(np.ceil(np.sqrt(2.0) * W))), wmax)


def _sizes(n: int, max_blocks: int = 32):
    smax = max(1, n // max_blocks)
    sizes = []
    b = 1
    while b <= smax:
        sizes.append(b)
        b *= 2
    return sizes


def blocking_error(x, sizes=None, mutant: str = "none") -> tuple[np.ndarray, np.ndarray]:
    _validate_mutant(mutant)
    if mutant == "no_block_plateau":
        sizes = [1]
    x = np.asarray(x, dtype=np.float64).ravel()
    if sizes is None:
        sizes = _sizes(x.size)
    bs, es = [], []
    for b in sizes:
        nb = x.size // b
        if nb < 2:
            continue
        y = x[: nb * b].reshape(nb, b).mean(axis=1)
        bs.append(b)
        es.append(float(y.std(ddof=1) / np.sqrt(nb)))
    return np.asarray(bs), np.asarray(es)


def _block_quantities(E, M, N, beta, sizes):
    """Block estimates of u, Cv, absm, chi (per-block raw moments)."""
    E = np.asarray(E, dtype=np.float64).ravel()
    M = np.asarray(M, dtype=np.float64).ravel()
    m = M / N
    out = {}
    for q in ("u", "Cv", "absm", "chi"):
        bs, es, vs = [], [], []
        for b in sizes:
            nb = E.size // b
            if nb < 2:
                continue
            Eb = E[: nb * b].reshape(nb, b)
            mb = m[: nb * b].reshape(nb, b)
            mu = Eb.mean(axis=1)
            m2 = (Eb * Eb).mean(axis=1)
            a2 = (mb * mb).mean(axis=1)
            aa = np.abs(mb).mean(axis=1)
            if q == "u":
                vals = mu / N
            elif q == "Cv":
                vals = beta * beta / N * (m2 - mu * mu)
            elif q == "absm":
                vals = aa
            else:
                vals = beta * N * (a2 - aa * aa)
            bs.append(b)
            es.append(float(vals.std(ddof=1) / np.sqrt(nb)))
            vs.append(float(vals.mean()))
        out[q] = {"sizes": np.asarray(bs), "err": np.asarray(es), "value": np.asarray(vs)}
    return out


def blocking_plateau(sizes, errs, n: int, tau: float) -> dict:
    """Check the three largest adjacent scales, each with >=32 full blocks.

    The smallest of the three scales must be at least 8*tau. The test is
    descriptive (these errors are correlated), not a confidence interval.
    Keep the last finite-scale estimate separately from the plateau verdict.
    """
    sizes = np.asarray(sizes)
    errs = np.asarray(errs)
    candidate = float(errs[-1]) if errs.size else float("nan")
    status = "insufficient_scales"
    size = None
    if not np.isfinite(tau):
        status = "invalid_tau"
    elif sizes.size >= 3 and np.all(sizes[-2:] == 2 * sizes[-3:-1]):
        b = sizes[-3:]
        e = errs[-3:]
        if n // b[-1] < 32 or b[0] < 8 * tau:
            status = "insufficient_scale_or_blocks"
        elif not np.all(np.isfinite(e) & (e > 0)):
            status = "invalid_errors"
        elif e.max() / e.min() > 1.25:
            status = "unstable"
        else:
            status = "stable"
            candidate = float(np.median(e))
            size = [int(v) for v in b]
    return {"estimate": candidate, "status": status, "ok": status == "stable",
            "sizes": size}


def _chain_error(E, M, N: int, beta: float, mutant: str) -> dict:
    E = np.asarray(E, dtype=np.float64).ravel()
    M = np.asarray(M, dtype=np.float64).ravel()
    n = E.size
    m = M / N
    absm = np.abs(m)
    tE = tau_int(E, mutant=mutant)
    tm = tau_int(absm, mutant=mutant)
    meanE = E.mean()
    A = E * E - 2.0 * meanE * E
    mean_abs = absm.mean()
    B = m * m - 2.0 * mean_abs * absm
    naive = {
        "u": E.std(ddof=1) / N / np.sqrt(n),
        "Cv": beta * beta / N * (A.std(ddof=1) / np.sqrt(n)),
        "absm": absm.std(ddof=1) / np.sqrt(n),
        "chi": beta * N * (B.std(ddof=1) / np.sqrt(n)),
    }
    tA = tau_int(A, mutant=mutant)
    tB = tau_int(B, mutant=mutant)
    windows = {"u": tE, "Cv": tA, "absm": tm, "chi": tB}
    taus = {q: t["tau"] for q, t in windows.items()}
    corrected = {}
    for q in naive:
        if mutant == "ignore_tau":
            corrected[q] = naive[q]
        else:
            corrected[q] = naive[q] * np.sqrt(2.0 * taus[q])
    vals = {
        "u": meanE / N,
        "Cv": beta * beta / N * (np.mean(E * E) - meanE * meanE),
        "absm": mean_abs,
        "chi": beta * N * (np.mean(m * m) - mean_abs * mean_abs),
        "U": 1.0 - np.mean(m ** 4) / (3.0 * np.mean(m * m) ** 2),
    }
    sizes = _sizes(n)
    influence = {"u": E / N, "Cv": beta * beta / N * A,
                 "absm": absm, "chi": beta * N * B}
    blk = _block_quantities(E, M, N, beta, sizes if mutant != "no_block_plateau" else [1])
    # Keep per-block moment values for existing callers, but use the same
    # linearized series for the naive, autocorrelation and blocking errors.
    for q, x in influence.items():
        blk[q]["sizes"], blk[q]["err"] = blocking_error(x, sizes, mutant)
        blk[q]["plateau"] = blocking_plateau(blk[q]["sizes"], blk[q]["err"], n, taus[q])
    out = {
        "n": n,
        "tau_E": tE["tau"], "W_E": tE["W"], "tau_ok_E": tE["ok"], "tau_capped_E": tE["capped"],
        "tau_absm": tm["tau"], "W_absm": tm["W"], "tau_ok_absm": tm["ok"], "tau_capped_absm": tm["capped"],
        "block": blk,
        "accept_rate": None,
    }
    for q in ("u", "Cv", "absm", "chi"):
        out[q] = float(vals[q])
        out[q + "_naive"] = float(naive[q])
        out[q + "_corrected"] = float(corrected[q])
        out[q + "_blocking"] = blk[q]["plateau"]["estimate"]
        out[q + "_tau"] = float(taus[q])
        out[q + "_window"] = {key: windows[q][key] for key in ("W", "status", "ok", "capped")}
    out["U"] = float(vals["U"])
    out["U_naive"] = float("nan")
    out["U_corrected"] = float("nan")
    out["U_blocking"] = float("nan")
    out["U_tau"] = float(taus["chi"])
    return out


def chain_error(E, M, L: int, beta: float, mutant: str = "none") -> dict:
    """Naive, tau-corrected and blocking errors for one 2D chain (N=L^2)."""
    _validate_mutant(mutant)
    return _chain_error(E, M, L * L, beta, mutant)


def chain_error_1d(E, M, N: int, beta: float, mutant: str = "none") -> dict:
    """Same estimates for a 1D chain of N sites."""
    _validate_mutant(mutant)
    return _chain_error(E, M, N, beta, mutant)


def combine_chains(per_chain: list[dict], mutant: str = "none") -> dict:
    """Combine independent chains: mean of chain means, SEM over chains."""
    _validate_mutant(mutant)
    k = len(per_chain)
    out = {"n_chains": k}
    for q in ("u", "Cv", "absm", "chi", "U"):
        xs = np.array([d[q] for d in per_chain], dtype=float)
        out[q] = float(xs.mean())
        out[q + "_err"] = float(xs.std(ddof=1) / np.sqrt(k)) if k > 1 else float("nan")
        out[q + "_chain"] = xs
        for kind in ("naive", "corrected", "blocking"):
            key = f"{q}_{kind}"
            if key in per_chain[0]:
                ys = np.array([d[key] for d in per_chain], dtype=float)
                ys = ys[np.isfinite(ys)]
                if ys.size:
                    out[key + "_mean"] = float(ys.mean())
    for key in ("tau_E", "tau_absm", "W_E", "W_absm"):
        ys = np.array([d[key] for d in per_chain if d.get(key) is not None], dtype=float)
        if ys.size:
            out[key + "_mean"] = float(ys.mean())
    ys = np.array([d["accept_rate"] for d in per_chain if d.get("accept_rate") is not None], dtype=float)
    if ys.size:
        out["accept_rate_mean"] = float(ys.mean())
    return out
