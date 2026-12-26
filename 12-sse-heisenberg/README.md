# 12 · Stochastic Series Expansion (SSE) QMC for Heisenberg Models

Companion web note: [Stochastic Series Expansion (SSE) QMC for Heisenberg Models](https://eurekian.github.io/physics/sse-heisenberg-quantum-monte-carlo/)

Stochastic Series Expansion (SSE) Quantum Monte Carlo with deterministic operator-loop updates for antiferromagnetic spin-$1/2$ Heisenberg chains and 2D square lattices. Combines a C++17 shared-library kernel (`src/sse_core.cpp`, auto-compiled via `ctypes`) with Python exact-diagonalization benchmarks, detailed-balance & loop-invariant tests, finite-temperature thermodynamics ($E/N$, $C_v$), staggered spin correlations, and static structure factor $S(\pi, \pi)$.

## Usage

Requires a C++17 compiler (`clang++` or `g++`) in `PATH`:

```bash
# Run SSE invariant, ED benchmark, and mutation tests
python3 -m pytest tests/

# Run production simulations
python3 -m src.run_production
```

## License

Copyright (c) 2026 Eurekian. Released under [CC BY-NC-SA 4.0](../LICENSE) — for personal study and academic exchange only; commercial use is prohibited (仅限个人学习与学术交流，严禁商用).
