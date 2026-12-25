# 03 · Hubbard 环上的 Lanczos 方法与单粒子谱函数

配套网页笔记：[Hubbard 环上的 Lanczos 方法与单粒子谱函数](https://eurekian.github.io/physics/hubbard-ring-lanczos-spectra/)

依赖 `numpy`、`scipy`、`matplotlib`：在 $U(1)\times U(1)$ 守恒分块与周期边界 Jordan–Wigner 相位基础上，实现两遍全重正交 Lanczos 三对角化与连分数格林函数，计算 $N=8$ 半满 Hubbard 环单粒子总态密度、$U=0$ 解析基准对照、$U=0\to 8$ 的 Mott 能隙打开与收敛性分析，附独立参考实现与 8 类对抗测试。

## 运行方式

```bash
# 运行独立测试与对抗测试套件
python3 tests/run_all_tests.py

# 一键运行全部数值实验并生成结果与图件（输出至 results/ 与 figures/）
python3 scripts/run_all.py
```
