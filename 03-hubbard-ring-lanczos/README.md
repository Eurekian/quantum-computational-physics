# 03 · Hubbard Ring: Lanczos Method & Single-Particle Spectral Functions

Companion web note: [Hubbard Ring Lanczos & Single-Particle Spectra](https://eurekian.github.io/physics/hubbard-ring-lanczos-spectra/)

Built with `numpy`, `scipy`, and `matplotlib`: combines $U(1) \times U(1)$ sector blocking and periodic-boundary Jordan–Wigner signs with two-pass full-reorthogonalization Lanczos tridiagonalization and reverse-recursive continued fractions to compute the single-particle density of states of the half-filled $N=8$ Hubbard ring, benchmark against the exact $U=0$ free-fermion limit, observe the Mott gap opening from $U=0$ to $U=8$, and analyze energy vs. spectral convergence. Includes an independent oracle and 8 adversarial tests.

## Usage

```bash
# Run independent unit and adversarial test suite
python3 tests/run_all_tests.py

# Run all numerical experiments and generate figures/results
python3 scripts/run_all.py
```

## License

Copyright (c) 2026 Eurekian. Released under [CC BY-NC-SA 4.0](../LICENSE) — for personal study and academic exchange only; commercial use is prohibited (仅限个人学习与学术交流，严禁商用).
