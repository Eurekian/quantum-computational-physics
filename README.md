# Quantum Computational Physics

A personal collection of clean implementations, numerical benchmarks, and unit tests for quantum many-body computational physics, accompanying the web study notes series:
**[Computational Methods in Quantum Physics · Eurekian's Blog](https://eurekian.github.io/series/quantum-computational-physics/)**.

This repository hosts self-written source code, test suites, and reproducible scripts across all 13 modules; derivations, physical discussions, and result figures are published in the companion web notes.

## Contents & Companion Notes

| # | Directory | Topic | Core Methods | Web Notes |
| :---: | --- | --- | --- | --- |
| 01 | [`01-spin-chain-ed/`](./01-spin-chain-ed/) | 3-Site Open-Chain Heisenberg Model | Kronecker-product construction & exact diagonalization (`np.kron`, `eigh`) | [Read Note](https://eurekian.github.io/physics/spin-chain-exact-diagonalization/) |
| 02 | [`02-hubbard-ladder-ed/`](./02-hubbard-ladder-ed/) | 2×3 Extended Hubbard Ladder (ED) | 12-bit encoding, Jordan–Wigner signs & $U(1) \times U(1)$ sector blocking | [Read Note](https://eurekian.github.io/physics/hubbard-ladder-exact-diagonalization/) |
| 03 | [`03-hubbard-ring-lanczos/`](./03-hubbard-ring-lanczos/) | Hubbard Ring: Lanczos & Spectral Functions | Full-reorthogonalization Lanczos, continued-fraction Green's function & Mott gap | [Read Note](https://eurekian.github.io/physics/hubbard-ring-lanczos-spectra/) |
| 04 | [`04-xxz-momentum-ed/`](./04-xxz-momentum-ed/) | $J_1$–$J_2$ XXZ Ring: Translation & Momentum Blocking | Momentum-projected basis, dispersion $E(k)$, magnetization curve & structure factor | [Read Note](https://eurekian.github.io/physics/xxz-ring-momentum-exact-diagonalization/) |
| 05 | [`05-dmrg-xxz-chain/`](./05-dmrg-xxz-chain/) | Open-Chain $J_1$–$J_2$ XXZ Traditional DMRG | Superblock growth, reduced density matrix Schmidt truncation & finite sweeps | [Read Note](https://eurekian.github.io/physics/dmrg-xxz-open-chain/) |
| 06 | [`06-mpo-mps-xxz/`](./06-mpo-mps-xxz/) | MPO & MPS for the $J_1$–$J_2$ XXZ Chain | Finite-state-machine MPO, canonical MPS truncation, entanglement spectrum & AKLT | [Read Note](https://eurekian.github.io/physics/mpo-mps-xxz-chain/) |
| 07 | [`07-variational-mps/`](./07-variational-mps/) | Variational MPS for a Three-Body Spin Chain | Minimal-bond $D=6$ three-body MPO, mixed-canonical sweeps (1-site / 2-site) & PBC | [Read Note](https://eurekian.github.io/physics/variational-mps-three-body-chain/) |
| 08 | [`08-itebd-infinite-chain/`](./08-itebd-infinite-chain/) | Infinite Spin Chain via iTEBD | 3-site Vidal iMPS, Trotter annealing, $\mathbb{Z}_2$ symmetry & gauge-invariant $\xi(g)$ | [Read Note](https://eurekian.github.io/physics/itebd-infinite-spin-chain/) |
| 09 | [`09-peps-toric-code/`](./09-peps-toric-code/) | 2D Toric Code PEPS & Topological Entanglement Entropy | Exact $3\times 3$ PEPS contraction, topological degeneracy, anyons & $\gamma = \ln 2$ | [Read Note](https://eurekian.github.io/physics/peps-toric-code-topological-entropy/) |
| 10 | [`10-trg-ising-cft/`](./10-trg-ising-cft/) | Tensor Renormalization Group (TRG) for 2D Ising & CFT | Degeneracy-preserving SVD, Onsager free energy, central charge $c$ & scaling dimensions | [Read Note](https://eurekian.github.io/physics/trg-2d-ising-cft/) |
| 11 | [`11-ising-monte-carlo/`](./11-ising-monte-carlo/) | 2D Classical Ising Metropolis MC & Finite-Size Scaling | Checkerboard Metropolis, Sokal $\tau_{\mathrm{int}}$, data blocking, Binder crossing & collapse | [Read Note](https://eurekian.github.io/physics/2d-ising-metropolis-monte-carlo/) |
| 12 | [`12-sse-heisenberg/`](./12-sse-heisenberg/) | Stochastic Series Expansion (SSE) QMC for Heisenberg Models | C++17 operator-loop kernel, 1D chain & 2D square thermodynamics and $S(\pi,\pi)$ | [Read Note](https://eurekian.github.io/physics/sse-heisenberg-quantum-monte-carlo/) |
| 13 | [`13-dqmc-sign-problem/`](./13-dqmc-sign-problem/) | Determinant QMC (DQMC) & the Fermion Sign Problem | Discrete Hubbard–Stratonovich, stabilized fast updates, $\mu$-scan & attractive benchmark | [Read Note](https://eurekian.github.io/physics/dqmc-hubbard-sign-problem/) |

## Quick Start

Python 3.11+ is recommended with `numpy`, `scipy`, `matplotlib`, and `pytest` (Module 12 additionally compiles its C++17 kernel via `clang++` or `g++`):

```bash
# Run unit tests in any module directory, for example:
cd 04-xxz-momentum-ed && python3 -m pytest tests/
cd ../05-dmrg-xxz-chain && python3 -m pytest tests/
cd ../06-mpo-mps-xxz && python3 -m pytest tests/
cd ../07-variational-mps && python3 -m pytest tests/
cd ../08-itebd-infinite-chain && python3 -m pytest tests/
cd ../09-peps-toric-code && python3 tests/run_tests.py
cd ../10-trg-ising-cft && python3 -m pytest tests/
cd ../11-ising-monte-carlo && python3 -m pytest tests/
cd ../12-sse-heisenberg && python3 -m pytest tests/
cd ../13-dqmc-sign-problem && python3 -m pytest tests/
```

See each module's `README.md` for details on running the full numerical experiment pipelines.

## License & Non-Commercial Notice

All code and documentation in this repository are personal study implementations based on standard textbooks and public literature, released under the **[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/)**:

- **Allowed**: Personal study, academic discussion, and non-commercial sharing or adaptation with proper attribution under the same license.
- **Prohibited**: Any form of commercial use (including selling, paid course/resource bundles, or commercial redistribution).

If you find this repository helpful for learning computational quantum many-body physics, feel free to leave a **Star ★**!
