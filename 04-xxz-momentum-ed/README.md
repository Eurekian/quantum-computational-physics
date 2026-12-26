# 04 · $J_1$–$J_2$ XXZ Ring: Translation Symmetry & Momentum Blocking

Companion web note: [$J_1$–$J_2$ XXZ Ring: Translation Symmetry & Momentum Blocking](https://eurekian.github.io/physics/xxz-ring-momentum-exact-diagonalization/)

Exact diagonalization of the periodic spin-$1/2$ $J_1$–$J_2$ XXZ ring combining $U(1)$ $S^z_{\mathrm{tot}}$ conservation with translation-symmetry momentum sectors $k = 2\pi m / N$. Computes the dispersion relation $E(k)$ up to $N = 16$, magnetization curve $m(h)$, spin-spin correlators and static structure factor $S(q)$, and $J_2$ frustration scans across the Majumdar–Ghosh point.

## Usage

```bash
# Run unit, reference-ED, and mutation tests
python3 -m pytest tests/

# Run full numerical pipeline
python3 -m src.pipeline
```

## License

Copyright (c) 2026 Eurekian. Released under [CC BY-NC-SA 4.0](../LICENSE) — for personal study and academic exchange only; commercial use is prohibited (仅限个人学习与学术交流，严禁商用).
