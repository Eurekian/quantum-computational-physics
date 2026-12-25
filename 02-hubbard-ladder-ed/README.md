# 02 · 2×3 梯子扩展 Hubbard 模型精确对角化

配套网页笔记：[2×3 梯子扩展 Hubbard 模型精确对角化](https://eurekian.github.io/physics/hubbard-ladder-exact-diagonalization/)

纯 `numpy` 实现：12 位整数半区编码、$O(1)$ 查找表、Jordan–Wigner 费米子符号与 $U(1) \times U(1)$ 粒子数分块（49 个子块，最大 $(3,3)$ 块 400 维），求解低能谱、局域占据与双占据、键上自旋与密度关联、总自旋及自旋/电荷能隙，附 4096 维独立交错位序参照与 9 类变异测试。

## 运行方式

```bash
# 运行全部正确性、独立参照与变异测试
python3 tests/run_all.py

# 运行全套物理量计算与自检（输出至 results/）
python3 src/run_physics.py
```
