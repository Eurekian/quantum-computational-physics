# 01 · 三格点开链 Heisenberg 模型（严格对角化）

配套网页笔记：[三格点开链 Heisenberg 模型](https://eurekian.github.io/physics/spin-chain-exact-diagonalization/)

仅依赖 `numpy` 与 Python 标准库，通过 `np.kron` 单点嵌入、升降算符展开与 `np.linalg.eigh` 求解自旋-$1/2$ 开链最近邻海森堡模型的全谱、简并度与基态总自旋平方期望 $\langle S_{\mathrm{tot}}^2 \rangle$，附 11 项零第三方依赖单元测试。

## 运行方式

```bash
python3 tests/test_spin_chain.py
python3 run_analysis.py
```
