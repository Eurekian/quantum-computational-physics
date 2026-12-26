# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""observables.py -- thermodynamic estimators from E, M time series.

Definitions frozen in model conventions:
  m   = M / N
  u   = <E> / N
  Cv  = beta^2 / N * (<E^2> - <E>^2)          (per site)
  chi = beta * N * (<m^2> - <|m|>^2)           (modified susceptibility, |m|)
  U   = 1 - <m^4> / (3 <m^2>^2)                (Binder cumulant)
"""
from __future__ import annotations
import numpy as np

_MUTANTS = {"none", "chi_raw_m", "cv_total_not_per_site"}


def _validate_mutant(mutant: str) -> None:
    if mutant not in _MUTANTS:
        raise ValueError(f"unknown mutant {mutant!r}; valid values are {sorted(_MUTANTS)}")


def accumulate(E, M, L: int, beta: float, mutant: str = "none") -> dict:
    _validate_mutant(mutant)
    E = np.asarray(E, dtype=np.float64).ravel()
    M = np.asarray(M, dtype=np.float64).ravel()
    N = L * L
    m = M / N
    return {
        "n": int(E.size),
        "L": L,
        "beta": beta,
        "mean_E": float(E.mean()),
        "mean_E2": float((E * E).mean()),
        "mean_m": float(m.mean()),
        "mean_m2": float((m * m).mean()),
        "mean_absm": float(np.abs(m).mean()),
        "mean_m4": float((m ** 4).mean()),
    }


def thermo_from_moments(mom: dict, L: int, beta: float, mutant: str = "none") -> dict:
    _validate_mutant(mutant)
    N = L * L
    u = mom["mean_E"] / N
    Cv = beta * beta / N * (mom["mean_E2"] - mom["mean_E"] ** 2)
    if mutant == "cv_total_not_per_site":
        Cv *= N
    absm = mom["mean_absm"]
    if mutant == "chi_raw_m":
        chi = beta * N * (mom["mean_m2"] - mom["mean_m"] ** 2)
    else:
        chi = beta * N * (mom["mean_m2"] - mom["mean_absm"] ** 2)
    U = 1.0 - mom["mean_m4"] / (3.0 * mom["mean_m2"] ** 2)
    return {"u": u, "Cv": Cv, "absm": absm, "chi": chi, "U": U}


def thermo_from_series(E, M, L: int, beta: float, mutant: str = "none") -> dict:
    mom = accumulate(E, M, L, beta, mutant)
    out = thermo_from_moments(mom, L, beta, mutant)
    out.update({"n": mom["n"], "L": L, "beta": beta})
    return out
