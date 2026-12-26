# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Binning / error analysis / replica merging.  Pure numpy, no engine imports."""
from __future__ import annotations

import numpy as np


def tau_int(x, maxlag=None):
    """Integrated autocorrelation time, using a first-small-ACF window."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 10:
        return 0.5, 0.0
    x = x - x.mean()
    var = (x * x).mean()
    if var <= 0:
        return 0.5, 0.0
    if maxlag is None:
        maxlag = min(n // 5, 2000)
    acf = np.empty(maxlag + 1)
    for t in range(maxlag + 1):
        acf[t] = (x[:n - t] * x[t:]).mean() / var
    # First t with |acf(t)| < 6 times the implemented noise proxy.
    w = maxlag
    for t in range(1, maxlag + 1):
        sig = np.sqrt((1.0 + 2.0 * acf[1:t + 1].sum()) / n)
        if abs(acf[t]) < 6.0 * sig:
            w = t
            break
    tau = 0.5 + acf[1:w + 1].sum()
    return float(tau), float(2.0 * (2 * w + 1) * tau * tau / n)


def bin_means(bins, N, beta, nb, mutant=None):
    """Per-bin estimates from the (nbin, 5+N) accumulator array."""
    cnt = bins[:, 4]
    good = cnt > 0
    n = bins[good, 0] / cnt[good]
    n2 = bins[good, 1] / cnt[good]
    if mutant == "omit_Nb4":
        E = -n / beta                       # injected defect: constant dropped
    else:
        E = -n / beta + nb / 4.0
    if mutant == "cv_no_minus_n":
        cv = (n2 - n * n) / N               # injected defect: -<n> dropped
    else:
        cv = (n2 - n * n - n) / N
    out = {"n": n, "n2": n2, "E": E, "cv": cv, "cnt": cnt[good], "nbins": int(good.sum())}
    # correlation: acc averaged per bin, then S_rot = acc / N
    cc = bins[good, 3]
    if (cc > 0).any():
        acc = bins[good, 5:] / cc[:, None]
        S_rot = acc / N
        # The staggered rotation is about z and leaves S^z correlations (and
        # hence S(q)) invariant: S_phys == S_rot.  (Only S^x/S^y flip sign.)
        if mutant == "corr_extra_stagger":       # injected defect
            S_phys = S_rot[:, [(k + N // 2) % N for k in range(N)]]
        else:
            S_phys = S_rot
        out["S_phys"] = S_phys
        out["S_rot"] = S_rot
        out["q"] = 2 * np.pi * np.arange(N) / N
        # C(r) = (1/N) sum_k exp(-i q_k r) S(q_k)  (physical basis)
        # S(q) = sum_r exp(+i q r) C(r)  ->  C = fft(S)/N (numpy fft uses exp(-i q r))
        C = np.fft.fft(S_phys, axis=1).real / N
        out["C"] = C
    return out


def mean_err(values):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    m = len(v)
    if m == 0:
        return float("nan"), float("nan")
    if m == 1:
        return float(v[0]), float("nan")
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(m))


def pooled_cv(n, n2, cnt, N):
    """Specific heat from pooled moments, with equal-block delete-one jackknife.

    n and n2 are block means; cnt gives the number of measurements in each
    nonempty block. Unequal blocks require a different jackknife weighting.
    The point estimate uses all blocks (no jackknife bias correction).
    """
    n, n2, cnt = (np.asarray(v, dtype=np.float64) for v in (n, n2, cnt))
    m = len(n)
    if m == 0:
        return float("nan"), float("nan")
    if not np.all(cnt == cnt[0]) or cnt[0] <= 0:
        raise ValueError("specific heat jackknife requires equal positive block counts")
    a, b = n.mean(), n2.mean()
    cv = (b - a * a - a) / N
    if m == 1:
        return float(cv), float("nan")
    a_loo = (n.sum() - n) / (m - 1)
    b_loo = (n2.sum() - n2) / (m - 1)
    cv_loo = (b_loo - a_loo * a_loo - a_loo) / N
    err = np.sqrt((m - 1) / m * np.sum((cv_loo - cv_loo.mean()) ** 2))
    return float(cv), float(err)


def merge(per_replica: list[dict], N, keys=("E", "cv", "n", "n2")):
    """Merge independent replicas' blocks; jackknife the nonlinear cv estimator."""
    res = {}
    for k in keys:
        if k == "cv":
            n, n2, cnt = (np.concatenate([r[key] for r in per_replica])
                          for key in ("n", "n2", "cnt"))
            m, e = pooled_cv(n, n2, cnt, N)
            nbin = len(n)
        else:
            vals = np.concatenate([r[k] for r in per_replica])
            m, e = mean_err(vals)
            nbin = len(vals)
        res[k] = m
        res[k + "_err"] = e
        res[k + "_nbin"] = nbin
    if "S_phys" in per_replica[0]:
        S = np.concatenate([r["S_phys"] for r in per_replica], axis=0)
        res["S_phys"] = S.mean(axis=0)
        res["S_phys_err"] = S.std(axis=0, ddof=1) / np.sqrt(S.shape[0])
        C = np.fft.fft(S, axis=1).real / S.shape[1]
        res["C"] = C.mean(axis=0)
        res["C_err"] = C.std(axis=0, ddof=1) / np.sqrt(C.shape[0])
        res["q"] = per_replica[0]["q"]
        res["nc"] = S.shape[0]
    return res
