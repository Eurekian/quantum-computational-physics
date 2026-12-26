# 07 · Variational MPS for a Three-Body Spin Chain

Companion web note: [Variational MPS for a Three-Body Spin Chain](https://eurekian.github.io/physics/variational-mps-three-body-chain/)

Implements a minimal bond-dimension $D = 6$ MPO finite-state machine for a spin-$1/2$ XXZ chain with three-body coupling $g S_j^z S_{j+1}^z S_{j+2}^z$, alongside a mixed-canonical variational MPS (modern DMRG) engine supporting both 1-site and 2-site sweeps, left/right environment recursion, periodic-boundary generalized eigenvalue optimization, variational compression, and first-excited-state deflation.

## Usage

```bash
# Run MPO, MPS, variational engine, and extension tests
python3 -m pytest tests/

# Run variational MPS benchmarks
python3 -m src.engine
```

## License

Copyright (c) 2026 Eurekian. Released under [CC BY-NC-SA 4.0](../LICENSE) — for personal study and academic exchange only; commercial use is prohibited (仅限个人学习与学术交流，严禁商用).
