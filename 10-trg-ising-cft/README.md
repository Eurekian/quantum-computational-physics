# 10 · Tensor Renormalization Group (TRG) for 2D Ising & CFT Data

Companion web note: [Tensor Renormalization Group (TRG) for 2D Ising & CFT Data](https://eurekian.github.io/physics/trg-2d-ising-cft/)

Implements the Levin–Nave Tensor Renormalization Group (TRG) with $\mathbb{Z}_2$-graded degeneracy-preserving SVD truncation for the 2D classical square-lattice Ising model. Benchmarks the free energy per site against the exact Onsager solution, demonstrates the importance of degeneracy-preserving truncation vs. naive SVD, and extracts the Ising CFT central charge $c \approx 1/2$ and scaling dimensions $\Delta_\sigma = 1/8$, $\Delta_\varepsilon = 1$ from the renormalized transfer matrix.

## Usage

```bash
# Run verification and mutation tests
python3 -m pytest tests/

# Run TRG free-energy and CFT spectrum pipeline
python3 src/run_all.py
```

## License

Copyright (c) 2026 Eurekian. Released under [CC BY-NC-SA 4.0](../LICENSE) — for personal study and academic exchange only; commercial use is prohibited (仅限个人学习与学术交流，严禁商用).
