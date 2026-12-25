# 05 · Open-Chain $J_1$–$J_2$ XXZ Traditional DMRG

Companion web note: [Open-Chain $J_1$–$J_2$ XXZ Traditional DMRG](https://eurekian.github.io/physics/dmrg-xxz-open-chain/)

From-scratch Density Matrix Renormalization Group (DMRG) implementation for open-boundary spin-$1/2$ $J_1$–$J_2$ XXZ chains using dual edge-operator blocks, infinite-system warmup, and finite-system sweeps. Includes the White–Noack particle-in-a-box NRG failure demonstration, Schmidt truncation vs. energy truncation comparisons, entanglement entropy profiles, large-$N$ convergence up to $N=40$, and dimerization scans.

## Usage

```bash
# Run unit, cross-ED, and mutation tests
python3 -m pytest tests/

# Run numerical benchmark pipeline
python3 scripts/run_all.py
```
