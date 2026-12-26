# 01 · 3-Site Open-Chain Heisenberg Model (Exact Diagonalization)

Companion web note: [3-Site Open-Chain Heisenberg Model](https://eurekian.github.io/physics/spin-chain-exact-diagonalization/)

Pure `numpy` + Python standard library implementation using single-site `np.kron` embedding, raising/lowering operator expansion, and `np.linalg.eigh` to compute the full spectrum, degeneracies, and subspace-averaged ground-state $\langle S_{\mathrm{tot}}^2 \rangle$ of the spin-$1/2$ open-chain Heisenberg model, accompanied by 11 zero-dependency unit tests.

## Usage

```bash
python3 tests/test_spin_chain.py
python3 run_analysis.py
```

## License

Copyright (c) 2026 Eurekian. Released under [CC BY-NC-SA 4.0](../LICENSE) — for personal study and academic exchange only; commercial use is prohibited (仅限个人学习与学术交流，严禁商用).
