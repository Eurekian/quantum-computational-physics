# Quantum Computational Physics

A personal collection of clean implementations, numerical benchmarks, and unit tests for quantum many-body computational physics, accompanying the web study notes series:
**[Computational Methods in Quantum Physics · Eurekian's Blog](https://eurekian.github.io/series/quantum-computational-physics/)**.

This repository hosts self-written source code, test suites, and reproducible scripts; derivations, physical discussions, and result figures are published in the companion web notes.

## Contents & Companion Notes

| # | Directory | Topic | Core Methods | Web Notes |
| :---: | --- | --- | --- | --- |
| 01 | [`01-spin-chain-ed/`](./01-spin-chain-ed/) | 3-Site Open-Chain Heisenberg Model | Kronecker-product construction & exact diagonalization (`np.kron`, `eigh`) | [Read Note](https://eurekian.github.io/physics/spin-chain-exact-diagonalization/) |
| 02 | [`02-hubbard-ladder-ed/`](./02-hubbard-ladder-ed/) | 2×3 Extended Hubbard Ladder (ED) | 12-bit encoding, Jordan–Wigner signs & $U(1) \times U(1)$ sector blocking | [Read Note](https://eurekian.github.io/physics/hubbard-ladder-exact-diagonalization/) |
| 03 | [`03-hubbard-ring-lanczos/`](./03-hubbard-ring-lanczos/) | Hubbard Ring: Lanczos & Spectral Functions | Full-reorthogonalization Lanczos, continued-fraction Green's function & Mott gap | [Read Note](https://eurekian.github.io/physics/hubbard-ring-lanczos-spectra/) |
| 04–13 | In progress | Momentum-blocked ED, DMRG, MPO/MPS, Variational MPS, iTEBD, PEPS, TRG, Metropolis MC, SSE, DQMC | See series overview | [Series Overview](https://eurekian.github.io/series/quantum-computational-physics/) |

## Quick Start

Python 3.11+ is recommended (`numpy` is required across all modules; Module 03 additionally uses `scipy` and `matplotlib`):

```bash
# 01: 3-Site Open-Chain Heisenberg Model
cd 01-spin-chain-ed
python3 tests/test_spin_chain.py
python3 run_analysis.py

# 02: 2×3 Extended Hubbard Ladder (Exact Diagonalization)
cd ../02-hubbard-ladder-ed
python3 tests/run_all.py
python3 src/run_physics.py

# 03: Hubbard Ring Lanczos & Single-Particle Spectra
cd ../03-hubbard-ring-lanczos
python3 tests/run_all_tests.py
python3 scripts/run_all.py
```

## License & Non-Commercial Notice

All code and documentation in this repository are personal study implementations based on standard textbooks and public literature, released under the **[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/)**:

- **Allowed**: Personal study, academic discussion, and non-commercial sharing or adaptation with proper attribution under the same license.
- **Prohibited**: Any form of commercial use (including selling, paid course/resource bundles, or commercial redistribution).

If you find this repository helpful for learning computational quantum many-body physics, feel free to leave a **Star ★**!
