# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""src itebd.tensors 对拍（C9）+ 校检3（单位门保真度）+ 3.2(d) 规范三写法重建。

随机 Θ 构造要点：Θ 由随机 Vidal 组分（T (6,2,6) + 正随机 G）拼成——canonical 结构
保证 (a,s1)|(s2,s3,b) 的秩 ≤6，因此 Ds=6 下两次 SVD **不发生截断**，重建可到 1e-13。
（若用无结构随机张量，第一次 SVD 秩 12 > Ds 必截断，重建测试无从谈起。）
"""

import numpy as np
import pytest

itebd = pytest.importorskip("itebd")

import ref_impl
import srchook


def _rel_err(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _canonical_case(seed=2024):
    """随机 canonical 态 -> (T 列表, G 列表, Θ_r0)，Dl=Dr=6。

    注意：canonical Θ 的 (a,s1)|(s2,s3,b) 秩 ≤6，但**一般门作用会混合 s1 与 s2s3**，
    把该秩提升到满 12（实测：单位门 σ₆≈1e-14，随机正交门 σ₆≈12）。因此规格
    "Ds=6 不截断"的重建构造物理上不成立——重建精确性测试（raw/renorm_restore/
    renorm 补回）必须用 Ds=12（第一次 SVD 秩 ≤12、第二次 ≤12，均不截断）。
    Ds=6 的截断行为（discarded>0）本身由 src 诊断 dict 佐证。
    """
    rng = np.random.default_rng(seed)
    T = [rng.normal(size=(6, 2, 6)) for _ in range(3)]
    G = [np.abs(rng.normal(size=6)) + 0.3 for _ in range(3)]
    theta = ref_impl.ref_make_theta(T, G, r=0)
    return T, G, theta


def _random_orthogonal_8(seed=99):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    return Q


# ---------------------------------------------------------------------------
# make_theta / apply_gate 对拍 ref_impl（C9）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("r", [0, 1, 2])
def test_make_theta_matches_ref(r):
    make_theta = srchook.get_fn("make_theta")
    T, G, _ = _canonical_case(seed=17 + r)
    theta_ref = ref_impl.ref_make_theta(T, G, r)   # 参考值必须在同一个 r 上算
    theta_src = make_theta(T, G, r)
    assert theta_src.shape == theta_ref.shape == (6, 2, 2, 2, 6)
    assert np.max(np.abs(theta_src - theta_ref)) < 1e-13


def test_apply_gate_matches_ref_real_gate():
    """用真实虚时门（exp(−τĥ)）对拍：src einsum 路线 vs ref 矩阵路线。"""
    make_theta, apply_gate, local_h, gate = map(
        srchook.get_fn, ("make_theta", "apply_gate", "local_h", "gate"))
    U8 = gate(local_h(0.428), 0.05)
    T, G, theta = _canonical_case(seed=31)
    out_src = apply_gate(theta, U8)                      # 默认 index_order="rowmajor"
    out_ref = ref_impl.ref_apply_gate(theta, U8)
    assert _rel_err(out_src, out_ref) < 1e-13


def test_apply_gate_matches_ref_random_matrix():
    apply_gate = srchook.get_fn("apply_gate")
    rng = np.random.default_rng(5)
    theta = rng.normal(size=(4, 2, 2, 2, 5))
    U8 = rng.normal(size=(8, 8))                         # 非正交、非对称的一般矩阵
    out_src = apply_gate(theta, U8)
    out_ref = ref_impl.ref_apply_gate(theta, U8)
    assert _rel_err(out_src, out_ref) < 1e-13


def test_apply_gate_mut_swapped_legal_but_different():
    """index_order='mut_swapped' 是合法枚举（不 raise），但对非对称门给出不同结果
    （补充说明）。"""
    apply_gate = srchook.get_fn("apply_gate")
    rng = np.random.default_rng(6)
    theta = rng.normal(size=(4, 2, 2, 2, 5))
    U8 = rng.normal(size=(8, 8))
    out_ok = apply_gate(theta, U8, index_order="rowmajor")
    out_mut = apply_gate(theta, U8, index_order="mut_swapped")  # 不应 raise
    assert _rel_err(out_mut, out_ok) > 1e-6


def test_apply_gate_bad_order_raises():
    apply_gate = srchook.get_fn("apply_gate")
    theta = np.zeros((2, 2, 2, 2, 2))
    with pytest.raises(ValueError):
        apply_gate(theta, np.eye(8), index_order="columnmajor")


# ---------------------------------------------------------------------------
# split_two_svd 三 scheme 重建（校检3 / 3.2(d)）
# ---------------------------------------------------------------------------

def _split_and_rebuild(scheme, seed=2024, Ds=12):
    """返回 (rebuilt, target, diag)。target = U8@theta_p（门后 Θ'）。

    Ds=12：门作用把秩提升到 12（见 _canonical_case 注），Ds=12 才不截断、
    重建才有精确性可言；Ds=6 时诊断应报 discarded>0（截断发生，另测）。
    """
    split_two_svd = srchook.get_fn("split_two_svd")
    T, G, theta_p = _canonical_case(seed)
    U8 = _random_orthogonal_8(seed=99)
    target = ref_impl.ref_apply_gate(theta_p, U8)        # == U8 @ theta_p
    res = split_two_svd(target, G[2], G[2], Ds=Ds, scheme=scheme)
    T_r, G_r, T_r1, G_r1, T_r2, diag = srchook.unpack_split(res)
    rebuilt = ref_impl.ref_rebuild(T_r, G_r, T_r1, G_r1, T_r2, G[2], G[2])
    return rebuilt, target, diag


@pytest.mark.parametrize("scheme", ["raw", "renorm_restore"])
def test_split_rebuild_exact(scheme):
    """写法(i) raw 与写法(ii) renorm_restore：乘回 G_left/G_right 后重建 == U8@theta_p。"""
    rebuilt, target, _ = _split_and_rebuild(scheme)
    assert _rel_err(rebuilt, target) < 1e-13


def test_split_renorm_recoverable_by_global_scalar():
    """主线 renorm：丢掉的只是整体标量 n1·n2，乘回后重建 <1e-13（锁定#13）。

    c 取 ‖target‖/‖rebuilt‖（数学上恰为 n1·n2）；若诊断 dict 提供 ‖S1‖,‖S2‖ 则交叉验证。
    """
    rebuilt, target, diag = _split_and_rebuild("renorm")
    err_raw = _rel_err(rebuilt, target)
    c = float(np.linalg.norm(target) / np.linalg.norm(rebuilt))
    assert _rel_err(c * rebuilt, target) < 1e-13
    n1, n2 = srchook.diag_norms(diag)
    if n1 is not None and n2 is not None:
        assert abs(c - n1 * n2) / abs(c) < 1e-10
    # 演示：不补回时单步重建确有缩放差（这就是 3.2(e) 讨论的"范数≠1 不是 bug"）
    assert err_raw > 1e-6


def test_split_renorm_no_restore_is_wrong():
    """3.2(d) 错误混用演示：renorm_no_restore 单步重建误差 O(1)（断言 >1e-3）。

    注：src 的 renorm_no_restore 与主线 renorm 的单步数值输出相同（都丢全局标量
    n1·n2 不补回）——这本身就是"丢掉的只是射线标量"的证据（3.2(e) 的答案）。
    二者的区别在语义承诺：主线靠能量商/整体重归一化自洽，而 3.2(d) 若**声称**此写法
    精确重建则是错的——本断言固化为"单步重建确有 O(1) 误差"的演示。
    """
    rebuilt, target, diag = _split_and_rebuild("renorm_no_restore")
    assert _rel_err(rebuilt, target) > 1e-3


def test_split_truncates_at_Ds6_with_discard_diagnostics():
    """Ds=6 时门后 Θ 秩 12 > Ds 必截断：诊断 dict 应报 discarded>0 且 Dc1=Ds。

    （同时锁定"规格 Ds=6 不截断"不成立的实验证据，见 _canonical_case 注。）
    """
    rebuilt, target, diag = _split_and_rebuild("renorm", Ds=6)
    d = srchook.diag_norms(diag)
    assert d[0] is not None or diag, f"诊断 dict 缺失: {diag}"
    disc = {k: v for k, v in diag.items() if str(k).startswith("discard")}
    assert disc, f"诊断 dict 应含丢弃权重: {diag}"
    assert any(float(v) > 1e-4 for v in disc.values()), f"Ds=6 截断应丢权重: {disc}"


def test_split_bad_scheme_raises():
    split_two_svd = srchook.get_fn("split_two_svd")
    _, G, theta = _canonical_case()
    with pytest.raises(ValueError):
        split_two_svd(theta, G[2], G[2], Ds=6, scheme="renorm_sometimes")


def test_split_shapes():
    """拆分结果形状接口约定 (Dl,2,Dc1), G_r (Dc1,), T_r1 (Dc1,2,Dc2), ... 键维收缩到 Dc。"""
    split_two_svd = srchook.get_fn("split_two_svd")
    T, G, theta = _canonical_case()
    U8 = _random_orthogonal_8(seed=99)
    res = split_two_svd(ref_impl.ref_apply_gate(theta, U8), G[2], G[2], Ds=6)
    T_r, G_r, T_r1, G_r1, T_r2, _ = srchook.unpack_split(res)
    Dc1, Dc2 = len(G_r), len(G_r1)
    assert T_r.shape == (6, 2, Dc1)
    assert T_r1.shape == (Dc1, 2, Dc2)
    assert T_r2.shape == (Dc2, 2, 6)
    assert np.all(np.asarray(G_r) >= 0) and np.all(np.asarray(G_r1) >= 0)  # Schmidt 值非负


# ---------------------------------------------------------------------------
# 校检3：单位门保真度（随机 State + update_window 整链）
# ---------------------------------------------------------------------------

def _fidelity_case(scheme):
    """随机 State 上作用单位门：返回 (theta_before, theta_after, state)。"""
    init_state, update_window = srchook.get_fn("init_state"), srchook.get_fn("update_window")
    st = init_state(Ds=6, seed=3)
    T, G = srchook.state_TG(st)
    theta_before = ref_impl.ref_make_theta(T, G, r=0)
    update_window(st, 0, np.eye(8), Ds=6, scheme=scheme)
    T2, G2 = srchook.state_TG(st)
    theta_after = ref_impl.ref_make_theta(T2, G2, r=0)
    return theta_before, theta_after, st


def test_identity_gate_fidelity_renorm_restore():
    """单位门 + renorm_restore：前后 Θ 逐元素差 <1e-13（校检3）。"""
    before, after, _ = _fidelity_case("renorm_restore")
    assert np.max(np.abs(after - before)) < 1e-13


def test_identity_gate_fidelity_renorm_with_rescale():
    """单位门 + renorm(主线)：补回整体标量 n1n2 后前后 Θ 差 <1e-13（校检3，
    锁定#13：改变整体归一化须补回因子后比较）。"""
    before, after, _ = _fidelity_case("renorm")
    c = float(np.linalg.norm(before) / np.linalg.norm(after))
    assert np.max(np.abs(c * after - before)) < 1e-13


def test_identity_gate_fidelity_raw():
    """单位门 + raw（精确写法(i)）：前后 Θ 差 <1e-13。"""
    before, after, _ = _fidelity_case("raw")
    assert np.max(np.abs(after - before)) < 1e-13
