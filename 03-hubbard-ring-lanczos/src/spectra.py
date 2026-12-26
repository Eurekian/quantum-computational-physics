# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""谱函数计算：加/减法谱、alpha^2 权重、矩校检、总态密度 rho(omega - mu)。

计算流程：
  1) |Psi0> = A|Phi0>，A = c†_{j,sigma}（加法）或 c_{j,sigma}（减法），
     在正确的目标块内表示 —— 加 ↓ 是 (N_up, N_down+1) 不是 (N_up+1, N_down)；
  2) alpha^2 = ||Psi0||^2，|phi0> = Psi0 / alpha（归一化只为启动 Lanczos）；
  3) 对目标块做第二次 Lanczos（系数与第一次基态的完全不同）；
  4) 加法 z = omega + i*eta + E0，减法 z = -omega + i*eta + E0（omega 为绝对频率）；
     rho_branch = -(1/pi) * Im[ alpha^2 * g00(z) ] —— alpha^2 必须乘回。
谱图横轴为 omega - mu，mu = [E0(N+1) - E0(N-1)] / 2（不把 mu 项放进 H）。
"""

import numpy as np

try:  # 兼容包导入与直接导入
    from .basis import FermionBasis, popcount_table
    from .hamiltonian import HubbardModel
    from .lanczos import LanczosEngine
    from .green_function import continued_fraction_g00
    from .config import HubbardParameters
    from .checks import CheckRegistry
except ImportError:  # pragma: no cover
    from basis import FermionBasis, popcount_table
    from hamiltonian import HubbardModel
    from lanczos import LanczosEngine
    from green_function import continued_fraction_g00
    from config import HubbardParameters
    from checks import CheckRegistry

# ------------------------- 模块级缓存（效率要求） ------------------------- #
# 基态按 (N, t, U, n_up, n_down) 缓存：Mott 系列与收敛实验不重复算基态
_GROUND_CACHE: dict = {}
# 谱用 Lanczos 按 (块, 起点) 缓存：同一支谱的 2N 个起点、条目 4/7/8 复用
_SPECTRAL_CACHE: dict = {}


def get_model(num_sites: int, hopping_t: float, interaction_u: float,
              n_up: int, n_down: int) -> HubbardModel:
    """（轻量）构造/复用块模型。块本身很便宜，这里不做缓存也可。"""
    return HubbardModel(FermionBasis(num_sites, n_up, n_down), hopping_t, interaction_u)


def get_ground_state(params: HubbardParameters, n_up: int = None, n_down: int = None):
    """指定块的基态能量与波函数（缓存）。各块一律用 Lanczos，不用稠密对角化。"""
    n_up = params.n_up if n_up is None else n_up
    n_down = params.n_down if n_down is None else n_down
    key = (params.N, params.t, params.U, n_up, n_down)
    if key not in _GROUND_CACHE:
        basis = FermionBasis(params.N, n_up, n_down)
        model = HubbardModel(basis, params.t, params.U)
        seed = params.block_seed(extra=n_up * 31 + n_down)
        rng = np.random.default_rng(seed)
        start = rng.standard_normal(basis.dim)
        engine = LanczosEngine(model.apply, basis.dim, max_steps=100,
                               reorthogonalize=True, tol=1e-12, store_basis=True)
        result = engine.run(start)
        e0 = result.lowest_ritz_value()
        vec = result.ground_ritz_vector()
        _GROUND_CACHE[key] = (e0, vec, basis)
    return _GROUND_CACHE[key]


def chemical_potential(params: HubbardParameters) -> float:
    """mu = [E0(N+1) - E0(N-1)] / 2（各块用各自 Lanczos 基态）。"""
    e_plus, _, _ = get_ground_state(params, n_up=params.n_up + 1, n_down=params.n_down)
    e_minus, _, _ = get_ground_state(params, n_up=params.n_up - 1, n_down=params.n_down)
    return 0.5 * (e_plus - e_minus)


def _apply_species_shift(masks: np.ndarray, num_sites: int, site: int, add: bool):
    """对一个自旋种类的全部 mask 向量化作用 c†_site / c_site。

    返回 (valid, new_masks, signs)。signs = (-1)^{popcount(mask & (2^site - 1))}，
    与加/减无关（JW 弦只数 site 之前的电子）。
    """
    bit = np.int64(1 << site)
    occupied = (masks & bit).astype(bool)
    valid = ~occupied if add else occupied
    low_mask = np.int64((1 << site) - 1)
    pc = popcount_table(num_sites)
    signs = np.where((pc[masks & low_mask] & 1).astype(bool), -1.0, 1.0)
    new_masks = (masks | bit) if add else (masks & ~bit)
    return valid, new_masks, signs


def build_target_state(basis_src: FermionBasis, psi: np.ndarray, site: int,
                       spin: str, branch: str):
    """|Psi0> = A|Phi0> 在正确目标块中的表示（显式推导目标守恒块）。

    branch='add'  : A = c†_{site,spin}，加 ↑ -> (n_up+1, n_down)，加 ↓ -> (n_up, n_down+1)
    branch='rem'  : A = c_{site,spin}，减 ↑ -> (n_up-1, n_down)，减 ↓ -> (n_up, n_down-1)
    返回 (basis_tgt, psi_tgt, alpha2)；alpha2 = ||Psi0||^2。
    """
    if spin not in ("up", "down") or branch not in ("add", "rem"):
        raise ValueError("spin 必须是 'up'/'down'，branch 必须是 'add'/'rem'")
    d_up, d_down = basis_src.dim_up, basis_src.dim_down
    psi2d = np.asarray(psi).reshape(d_up, d_down)
    delta = 1 if branch == "add" else -1

    if spin == "up":
        tgt = FermionBasis(basis_src.num_sites, basis_src.n_up + delta, basis_src.n_down)
        valid, new_masks, signs = _apply_species_shift(
            basis_src.states_up, basis_src.num_sites, site, add=(branch == "add"))
        new_pos = tgt.up_index[new_masks]
        if np.any(new_pos[valid] < 0):
            raise RuntimeError("目标块查找失败（目标守恒块不匹配）")
        out = np.zeros((tgt.dim_up, d_down))
        out[new_pos[valid], :] += signs[valid, None] * psi2d[valid, :]
    else:
        tgt = FermionBasis(basis_src.num_sites, basis_src.n_up, basis_src.n_down + delta)
        valid, new_masks, signs = _apply_species_shift(
            basis_src.states_down, basis_src.num_sites, site, add=(branch == "add"))
        new_pos = tgt.down_index[new_masks]
        if np.any(new_pos[valid] < 0):
            raise RuntimeError("目标块查找失败（目标守恒块不匹配）")
        out = np.zeros((d_up, tgt.dim_down))
        out[:, new_pos[valid]] += signs[None, valid] * psi2d[:, valid]

    psi_tgt = out.ravel()
    alpha2 = float(psi_tgt @ psi_tgt)
    return tgt, psi_tgt, alpha2


class SpectralFunctionCalculator:
    """对给定基态计算加/减法局域谱与总态密度（Lanczos + 连分数，绝不用稠密对角化）。"""

    def __init__(self, model_params: HubbardParameters, ground_state: np.ndarray,
                 ground_energy: float, n_lanczos_steps: int = 300):
        self.params = model_params
        self.n_lanczos_steps = int(n_lanczos_steps)
        self.basis = FermionBasis(model_params.N, model_params.n_up, model_params.n_down)
        if len(ground_state) != self.basis.dim:
            raise ValueError("ground_state 维度与 (n_up, n_down) 块不符")
        self.ground_state = np.asarray(ground_state, dtype=np.float64)
        self.ground_energy = float(ground_energy)

    # ------------------------------------------------------------------ #
    def _lanczos_for(self, site: int, spin: str, branch: str, n_steps: int = None):
        """缓存获取 (target_basis, alpha2, alphas, betas, target_model)。

        Lanczos 系数是嵌套的：前 L 步与更长运行完全一致（全重正交化下亦然），
        因此缓存长运行后可直接切片给收敛性实验（条目 8）复用。
        """
        n_steps = n_steps or self.n_lanczos_steps
        key = (self.params.N, self.params.t, self.params.U,
               self.params.n_up, self.params.n_down, site, spin, branch)
        if key in _SPECTRAL_CACHE:
            cached = _SPECTRAL_CACHE[key]
            # 缓存命中：系数足够长，或运行已因不变子空间提前终止（再跑也一样）
            if (cached["n_steps"] >= n_steps or cached["breakdown"]
                    or cached["n_steps"] >= cached["max_possible"]):
                return (cached["basis"], cached["alpha2"],
                        cached["alphas"][:n_steps], cached["betas"][:max(n_steps - 1, 0)],
                        cached["model"])

        tgt_basis, psi_tgt, alpha2 = build_target_state(
            self.basis, self.ground_state, site, spin, branch)
        model = HubbardModel(tgt_basis, self.params.t, self.params.U)
        n_run = max(n_steps, self.n_lanczos_steps)
        engine = LanczosEngine(model.apply, tgt_basis.dim, max_steps=n_run,
                               reorthogonalize=True, tol=1e-12, store_basis=True)
        if alpha2 < 1e-30:  # 起点为零矢量（如全占据格点上的加法）
            alphas, betas = np.array([0.0]), np.array([])
            breakdown = True
        else:
            result = engine.run(psi_tgt / np.sqrt(alpha2))
            alphas, betas = result.alphas, result.betas
            breakdown = result.converged_by_breakdown
        _SPECTRAL_CACHE[key] = {"basis": tgt_basis, "alpha2": alpha2,
                                "alphas": alphas, "betas": betas,
                                "model": model, "n_steps": len(alphas),
                                "breakdown": breakdown, "max_possible": n_run,
                                "psi_tgt": psi_tgt}
        return tgt_basis, alpha2, alphas[:n_steps], betas[:max(n_steps - 1, 0)], model

    # ------------------------------------------------------------------ #
    def local_spectrum(self, site: int, spin: str, branch: str,
                       omega_grid: np.ndarray, n_steps: int = None) -> np.ndarray:
        """rho_{site,spin}^{branch}(omega)，omega 为绝对频率轴（非 omega - mu）。

        加法 z = omega + i*eta + E0；减法 z = -omega + i*eta + E0（注意：
        减法的符号错会让谱镜像反转，求和规则抓不到，只能靠 U=0 基准）。
        """
        omega = np.asarray(omega_grid, dtype=np.float64)
        tgt_basis, alpha2, alphas, betas, _model = self._lanczos_for(site, spin, branch, n_steps)
        if alpha2 < 1e-30:
            return np.zeros_like(omega)
        if branch == "add":
            z = omega + 1j * self.params.eta + self.ground_energy
        else:
            z = -omega + 1j * self.params.eta + self.ground_energy
        g00 = continued_fraction_g00(z, alphas, betas)
        return -(1.0 / np.pi) * np.imag(alpha2 * g00)

    # ------------------------------------------------------------------ #
    def total_dos(self, omega_grid: np.ndarray, n_steps: int = None,
                  mu: float = None) -> dict:
        """总态密度 rho(omega - mu) = sum_{j,sigma} [rho_add + rho_rem]。

        omega_grid 是 omega - mu 轴。返回 dict：rho / rho_add / rho_rem /
        w_add / w_rem / mu（w 为解析求和规则权重 = sum alpha^2，机器精度）。
        """
        grid = np.asarray(omega_grid, dtype=np.float64)
        if mu is None:
            mu = chemical_potential(self.params)
        omega_abs = grid + mu
        rho_add = np.zeros_like(grid)
        rho_rem = np.zeros_like(grid)
        w_add = w_rem = 0.0
        for spin in ("up", "down"):
            for site in range(self.params.N):
                rho_add += self.local_spectrum(site, spin, "add", omega_abs, n_steps)
                rho_rem += self.local_spectrum(site, spin, "rem", omega_abs, n_steps)
                _, a2a, _, _, _ = self._lanczos_for(site, spin, "add", n_steps)
                _, a2r, _, _, _ = self._lanczos_for(site, spin, "rem", n_steps)
                w_add += a2a
                w_rem += a2r
        return {"omega": grid, "rho": rho_add + rho_rem, "rho_add": rho_add,
                "rho_rem": rho_rem, "w_add": w_add, "w_rem": w_rem, "mu": mu}

    # ------------------------------------------------------------------ #
    def moment_checks(self, registry: CheckRegistry = None) -> CheckRegistry:
        """逐支矩校检（机器精度，不依赖网格）：

        第 0 阶矩 sum_k w_k      == alpha^2 == ||Psi0||^2
        第 1 阶矩 sum_k w_k E_k  == <Psi0|H|Psi0>   （E_k 为绝对能量）
        Lehmann 权重来自 T 的本征分解（小矩阵，仅校检路径；谱本身仍用连分数）。
        """
        reg = registry if registry is not None else CheckRegistry()
        for spin in ("up", "down"):
            for site in range(self.params.N):
                for branch in ("add", "rem"):
                    tgt_basis, alpha2, alphas, betas, model = self._lanczos_for(site, spin, branch)
                    if alpha2 < 1e-30:
                        continue
                    _, psi_tgt, _ = build_target_state(self.basis, self.ground_state,
                                                       site, spin, branch)
                    h_expect = float(psi_tgt @ model.apply(psi_tgt))  # <Psi|H|Psi>
                    # T 的 Lehmann 分解（仅用于矩校检）
                    t_mat = (np.diag(alphas) if len(betas) == 0 else
                             np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1))
                    _, y = np.linalg.eigh(t_mat)
                    w_k = alpha2 * y[0, :] ** 2
                    m0 = float(w_k.sum())
                    m1 = float(w_k @ np.linalg.eigvalsh(t_mat))
                    reg.check(
                        f"D3/4 矩校检 0th ({spin},{site},{branch}): sum w_k == alpha^2",
                        "漏乘 alpha^2（B3）", alpha2, m0, tol=max(1e-12, 1e-12 * alpha2))
                    reg.check(
                        f"D3/4 矩校检 1st ({spin},{site},{branch}): sum w_k E_k == <Psi|H|Psi>",
                        "z 平移/绝对能量错（B5 类）", h_expect, m1,
                        tol=max(1e-10, 1e-10 * abs(h_expect)))
        return reg


def sum_rule_weights(ground_state: np.ndarray, basis: FermionBasis) -> tuple:
    """解析求和规则权重（与数值 alpha^2 求和互为独立校检）：

    w_add = sum_{j,sigma} (1 - <n_{j,sigma}>) = 2N - <N>  (= N，半满)
    w_rem = sum_{j,sigma} <n_{j,sigma}>        = <N>      (= N，半满)
    """
    psi2d = np.asarray(ground_state, dtype=np.float64).reshape(basis.dim_up, basis.dim_down)
    prob_up = np.sum(psi2d ** 2, axis=1)   # P(up_mask)
    prob_dn = np.sum(psi2d ** 2, axis=0)   # P(down_mask)
    pc = popcount_table(basis.num_sites)
    n_total = float(prob_up @ pc[basis.states_up] + prob_dn @ pc[basis.states_down])
    w_add = 2.0 * basis.num_sites - n_total
    return w_add, n_total
