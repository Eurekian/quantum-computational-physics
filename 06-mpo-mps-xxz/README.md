# 06 · MPO & MPS for the $J_1$–$J_2$ XXZ Chain

Companion web note: [MPO & MPS for the $J_1$–$J_2$ XXZ Chain](https://eurekian.github.io/physics/mpo-mps-xxz-chain/)

Constructs minimal-bond-dimension Matrix Product Operators (MPOs) via finite-state automata for both nearest-neighbor ($D = 5$), next-nearest-neighbor $J_1$–$J_2$ ($D = 8$), and periodic-boundary chains, together with left-canonical Matrix Product States (MPS), Schmidt spectrum / entanglement truncation comparisons (area law vs. volume law), and exact spin-$1$ AKLT parent-Hamiltonian checks.

## Usage

```bash
# Run MPO, MPS, AKLT, and mutation tests
python3 -m pytest tests/

# Run full numerical benchmark suite
python3 scripts/run_all.py
```

## License

Copyright (c) 2026 Eurekian. Released under [CC BY-NC-SA 4.0](../LICENSE) — for personal study and academic exchange only; commercial use is prohibited (仅限个人学习与学术交流，严禁商用).
