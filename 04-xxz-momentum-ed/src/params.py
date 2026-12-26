# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Parameter dataclass and parameter grids (single source of truth).

Design requirement: N, J1, J2, Delta must be *parameters*, never hard-coded
inside matrix elements.  Every routine below the pipeline takes a ``Params``
instance, so a single object carries the full physical configuration.

Global conventions (locked in conventions, standard conventions):
  * basis state  s = sum_j b_j 2^j , bit j <-> site j, b_j = 1 means up
    (Sz_j = +1/2);
  * translation  T|s> = |rot(s, +1)>  (cyclic bit shift, no fermion sign --
    spin model, notes page 11);
  * momentum label k = 0..N-1, physical momentum K = 2*pi*k/N, eigenvalue of
    T is exp(-iK);
  * projector    P_k = (1/N) sum_j exp(+2*pi*i*k*j/N) T^j.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np


@dataclass(frozen=True)
class Params:
    """Physical parameters of the J1-J2 XXZ ring.

    H = J1 * sum_j [Sx_j Sx_{j+1} + Sy_j Sy_{j+1} + Delta*Sz_j Sz_{j+1}]
      + J2 * sum_j [Sx_j Sx_{j+2} + Sy_j Sy_{j+2} + Delta*Sz_j Sz_{j+2}]

    ``h`` is a Zeeman field, H(h) = H - h * sum_j Sz_j.  Because sum_j Sz_j is
    diagonal in the Sz basis, E0(Sz; h) = E0(Sz) - h*Sz can be evaluated in
    post-processing; the Zeeman term never requires rebuilding a matrix.
    """

    N: int = 16
    J1: float = 1.0
    J2: float = 0.0
    delta: float = 1.0          # Delta (XXZ anisotropy)
    h: float = 0.0              # Zeeman field (post-processing only)

    def with_(self, **kw) -> "Params":
        """Return a copy with some fields replaced (convenience helper)."""
        d = dict(N=self.N, J1=self.J1, J2=self.J2, delta=self.delta, h=self.h)
        d.update(kw)
        return Params(**d)


# J2 scan points for optional task 3 (model definition): 0.0 .. 1.0 step 0.1.
J2_SCAN: Final = tuple(round(0.1 * i, 10) for i in range(11))

# Field grid for the m(h) magnetization curve, h in [0, 3].
H_GRID: Final = np.linspace(0.0, 3.0, 601)

# The two J2 values required by the mandatory tasks.
J2_MAIN: Final = (0.0, 0.5)

# Sizes used by the Majumdar-Ghosh analytic check (Benchmark check 3).
MG_SIZES: Final = (8, 10, 12)

# Sizes for the free-fermion cross-check (optional task 1).
FF_SIZES: Final = (8, 10, 12)
