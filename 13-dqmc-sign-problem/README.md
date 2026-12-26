# 13 · Determinant QMC (DQMC) & the Fermion Sign Problem

Companion web note: [Determinant QMC (DQMC) & the Fermion Sign Problem](https://eurekian.github.io/physics/dqmc-hubbard-sign-problem/)

Determinant Quantum Monte Carlo (DQMC) for the 1D and 2D Hubbard models using discrete Hirsch Hubbard–Stratonovich auxiliary fields, rank-one fast Green's function updates with periodic QR/SVD stabilization, and sign-reweighted jackknife estimators. Benchmarks against exact Fock-space diagonalization, explores exponential sign decay as a function of chemical potential $\mu$, $\beta$, and dimensionality (1D vs. 2D), verifies Trotter $O(\Delta\tau^2)$ scaling, and contrasts with the sign-problem-free attractive ($U < 0$) Hubbard model.

## Usage

```bash
# Run exact-ED, ratio, stabilization, mutant, and sign-problem tests
python3 -m pytest tests/

# Run DQMC benchmark pipeline
python3 -m src.pipeline --help
```

## License

Copyright (c) 2026 Eurekian. Released under [CC BY-NC-SA 4.0](../LICENSE) — for personal study and academic exchange only; commercial use is prohibited (仅限个人学习与学术交流，严禁商用).
