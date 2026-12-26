# 02 · 2×3 Extended Hubbard Ladder (Exact Diagonalization)

Companion web note: [2×3 Extended Hubbard Ladder ED](https://eurekian.github.io/physics/hubbard-ladder-exact-diagonalization/)

Pure `numpy` implementation featuring 12-bit split-spin encoding, $O(1)$ lookup tables, Jordan–Wigner fermion signs, and $U(1) \times U(1)$ particle-number blocking (49 sectors, max dimension 400 in the half-filled $(3,3)$ block). Computes low-lying spectra, local occupancies, double occupancy, bond spin and density correlations, total spin $\langle S_{\mathrm{tot}}^2 \rangle$, and spin/charge gaps, verified against an independent 4096-dimensional interleaved-order reference and 9 mutation tests.

## Usage

```bash
# Run full correctness, independent reference, and mutation test suite
python3 tests/run_all.py

# Compute all observables and run inline self-checks (writes to results/)
python3 src/run_physics.py
```

## License

Copyright (c) 2026 Eurekian. Released under [CC BY-NC-SA 4.0](../LICENSE) — for personal study and academic exchange only; commercial use is prohibited (仅限个人学习与学术交流，严禁商用).
