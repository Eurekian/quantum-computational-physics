# Quantum Computational Physics

量子多体数值计算方法的个人学习实现与单元测试合集，配套网页笔记发布于博客专题：
**[量子物理计算方法 · Eurekian 的博客](https://eurekian.github.io/series/quantum-computational-physics/)**。

本仓库仅托管完全自写的干净源码、单元测试与可复现脚本；公式推导、物理讨论与可视化结果图请参阅对应网页笔记。

## 目录与配套笔记

| 讲次 | 目录 | 主题 | 核心方法 | 网页笔记 |
| :---: | --- | --- | --- | --- |
| 01 | [`01-spin-chain-ed/`](./01-spin-chain-ed/) | 三格点开链 Heisenberg 模型 | `np.kron` 直积构建与严格对角化 | [阅读笔记](https://eurekian.github.io/physics/spin-chain-exact-diagonalization/) |
| 02 | [`02-hubbard-ladder-ed/`](./02-hubbard-ladder-ed/) | 2×3 梯子扩展 Hubbard 模型 ED | 12 位比特编码、JW 符号与 $U(1)\times U(1)$ 分块 | [阅读笔记](https://eurekian.github.io/physics/hubbard-ladder-exact-diagonalization/) |
| 03 | [`03-hubbard-ring-lanczos/`](./03-hubbard-ring-lanczos/) | Hubbard 环 Lanczos 与单粒子谱函数 | 全重正交 Lanczos、连分数格林函数与 Mott 能隙 | [阅读笔记](https://eurekian.github.io/physics/hubbard-ring-lanczos-spectra/) |
| 04–13 | 陆续整理中 | 动量分块 ED、DMRG、MPO/MPS、变分 MPS、iTEBD、PEPS、TRG、Metropolis MC、SSE、DQMC | 见博客专题总览 | [专题总览](https://eurekian.github.io/series/quantum-computational-physics/) |

## 快速运行与测试

推荐使用 Python 3.11+（依赖 `numpy`，第 03 讲额外依赖 `scipy` 与 `matplotlib`）：

```bash
# 第 01 讲：三格点开链 Heisenberg 模型
cd 01-spin-chain-ed
python3 tests/test_spin_chain.py
python3 run_analysis.py

# 第 02 讲：2×3 梯子扩展 Hubbard 模型精确对角化
cd ../02-hubbard-ladder-ed
python3 tests/run_all.py
python3 src/run_physics.py

# 第 03 讲：Hubbard 环 Lanczos 与单粒子谱函数
cd ../03-hubbard-ring-lanczos
python3 tests/run_all_tests.py
python3 scripts/run_all.py
```

## 版权与非商用声明

本仓库全部代码与说明文档均为作者个人结合公开教材、文献与资料的学习实现与整理，采用 **[CC BY-NC-SA 4.0（知识共享 署名-非商业性使用-相同方式共享 4.0 国际许可协议）](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)** 发布：

- **允许**：个人学习、学术与读书会交流、在注明出处且采用相同协议的前提下进行非商业分享与改编；
- **禁止**：任何形式的商业使用（包括售卖、付费资料包/课程打包分发、商业平台搬运引流等）。

如果本仓库对你的学习有所帮助，欢迎点亮一颗 **Star ★**！
