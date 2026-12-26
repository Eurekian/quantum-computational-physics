# 08 · Infinite Spin Chain via iTEBD

Companion web note: [Infinite Spin Chain via iTEBD](https://eurekian.github.io/physics/itebd-infinite-spin-chain/)

Infinite Time-Evolving Block Decimation (iTEBD) for an infinite 1D spin-$1/2$ chain with transverse field, Ising coupling, and three-body cluster interactions. Uses a 3-site Vidal canonical iMPS unit cell, multi-stage $\tau$-annealing ($0.1 \to 0.01 \to 0.001$), $\mathbb{Z}_2$ charge-conserving initialization, transfer-matrix observables, gauge-invariant correlation length extraction $\xi(g)$, and 6-site unit-cell / second-order Trotter checks.

## Usage

```bash
# Run model, tensor, iTEBD, and mutation tests
python3 -m pytest tests/

# Run main benchmarks and phase-transition scans
python3 scripts/run_m3_m4.py
python3 scripts/run_m6_optional.py
```

## License

Copyright (c) 2026 Eurekian. Released under [CC BY-NC-SA 4.0](../LICENSE) — for personal study and academic exchange only; commercial use is prohibited (仅限个人学习与学术交流，严禁商用).
