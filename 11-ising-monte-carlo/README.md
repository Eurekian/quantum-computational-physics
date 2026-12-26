# 11 · 2D Classical Ising Metropolis MC & Finite-Size Scaling

Companion web note: [2D Classical Ising Metropolis MC & Finite-Size Scaling](https://eurekian.github.io/physics/2d-ising-metropolis-monte-carlo/)

Vectorized checkerboard Metropolis Monte Carlo engine for the 2D square-lattice Ising model with a five-level exact validation suite (1D analytical solution, $L=4$ exact enumeration, $L=8$ exact transfer matrix, $L=3$ exact Boltzmann distribution, and acceptance-rate regression), multi-chain SEM, Sokal automatic-window integrated autocorrelation time $\tau_{\mathrm{int}}$, logarithmic data blocking, Binder cumulant crossings, and scaling data collapse for $L = 8, 12, 16$.

## Usage

```bash
# Run core, error-analysis, exact-reference, mutant, and pipeline tests
python3 -m pytest tests/

# Run validation and finite-size scaling pipeline
python3 -m src.run_all --help
```

## License

Copyright (c) 2026 Eurekian. Released under [CC BY-NC-SA 4.0](../LICENSE) — for personal study and academic exchange only; commercial use is prohibited (仅限个人学习与学术交流，严禁商用).
