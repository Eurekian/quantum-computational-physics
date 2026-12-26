# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Exact enumeration of the fixed-M SSE measure for tiny systems.

Not a sampler: every operator string and every initial state is summed with its
exact weight W = (beta/2)^n (M-n)!/M!.  Ground truth for the Monte Carlo engine
(check C9).  Independent of src/ (own bond handling, own propagation).
"""
from __future__ import annotations

import math

import numpy as np


def alphabet(nb):
    al = [0]
    for b in range(1, nb + 1):
        al.append(2 * b)
        al.append(2 * b + 1)
    return np.array(al, dtype=np.int64)


def enumerate_measure(N, bonds, beta, M, chunk=2000):
    bonds = np.asarray(bonds)
    nb = len(bonds)
    al = alphabet(nb)
    na = len(al)
    dim = 1 << N
    states = np.arange(dim, dtype=np.int64)
    sig0 = np.empty((N, dim), dtype=np.int8)
    for i in range(N):
        sig0[i] = 1 - 2 * ((states >> i) & 1)
    logfact = np.array([math.lgamma(k + 1) for k in range(M + 1)])
    total = na ** M
    rows = np.arange(N)

    Z = Sn = Sn2 = 0.0
    accC = np.zeros(N)
    accS = np.zeros(N)

    for start in range(0, total, chunk):
        stop = min(start + chunk, total)
        C = stop - start
        idx = np.arange(start, stop, dtype=np.int64)
        digits = np.empty((C, M), dtype=np.int64)
        x = idx.copy()
        for p in range(M):
            digits[:, p] = al[x % na]
            x //= na
        n = (digits != 0).sum(axis=1)
        wt = (0.5 * beta) ** n * np.exp(logfact[M - n] - logfact[M])

        sig = np.broadcast_to(sig0[None, :, :], (C, N, dim)).copy()
        valid = np.ones((C, dim), dtype=bool)
        sumsC = np.zeros((C, dim, N))
        sumsS = np.zeros((C, dim, N))
        ir = np.arange(C)

        for p in range(M):
            op = digits[:, p]
            nz = op != 0
            b = np.clip((op >> 1) - 1, 0, nb - 1)
            bi, bj = bonds[b, 0], bonds[b, 1]
            si = sig[ir, bi, :]
            sj = sig[ir, bj, :]
            anti = si != sj
            valid &= (~nz)[:, None] | anti
            act = nz[:, None] & valid[:, :]
            O = 0.25 * sig[:, 0, :][:, :, None] * sig.transpose(0, 2, 1)   # (C,dim,r)
            sumsC += np.where(act[:, :, None], O, 0.0)
            m = np.fft.fft(sig, axis=1)                                    # (C,N,dim)
            sumsS += np.where(act[:, :, None], (0.25 * np.abs(m) ** 2).transpose(0, 2, 1), 0.0)
            flip = ((op & 1).astype(bool))[:, None] & anti
            cidx, sidx = np.where(flip)
            sig[cidx, bi[cidx], sidx] *= -1
            sig[cidx, bj[cidx], sidx] *= -1

        closed = np.all(sig == sig0[None, :, :], axis=1)
        good = valid & closed
        W = wt[:, None] * good
        Z += float(W.sum())
        Sn += float((W * n[:, None]).sum())
        Sn2 += float((W * (n * n)[:, None]).sum())
        inv = np.where(n > 0, 1.0 / np.maximum(n, 1), 1.0)
        sumsC *= inv[:, None, None]
        sumsS *= inv[:, None, None]
        # n == 0: estimator is the operator evaluated in the initial state
        z = (n == 0)
        if z.any():
            baseC = 0.25 * sig0[0][None, :, None] * sig0.transpose(1, 0)[None, :, :]
            sumsC[z] = baseC
            m0 = np.fft.fft(sig0, axis=0)                                  # (N,dim)
            sumsS[z] = 0.25 * np.abs(m0.T) ** 2
        accC += (W[:, :, None] * sumsC).sum(axis=(0, 1))
        accS += (W[:, :, None] * sumsS).sum(axis=(0, 1))

    Cc = accC / Z
    S = accS / (Z * N)
    return {"Z": Z, "n": Sn / Z, "n2": Sn2 / Z, "C": Cc, "S": S}
