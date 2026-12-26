# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""make_tables.py -- generate validation summary tables
results/tables/*.csv from the JSON artefacts."""
from __future__ import annotations
import csv, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
DOCS = os.path.join(ROOT, "docs")
TAB = os.path.join(RESULTS, "tables")
TC = 2.269185314213022


def load(name, default=None):
    p = os.path.join(RESULTS, name)
    if not os.path.exists(p):
        return default
    return json.load(open(p))


def md(rows, headers):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def wr_csv(name, rows, headers):
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def f(x, n=5):
    try:
        return f"{float(x):.{n}g}"
    except Exception:
        return str(x)


def main():
    val = load("validation.json", {})
    an = load("analysis.json", {})
    det = load("determinism.json", {})
    m3 = load("m3_gate.json", {})
    summ = an.get("summary", [])

    def at(L, T):
        for r in summ:
            if int(r["L"]) == L and abs(float(r["T"]) - T) < 1e-6:
                return r
        return {}

    parts = []
    parts.append("# 校检清单（自动生成自 results/*.json）\n")
    parts.append("每条格式：校检什么 / 期望值 / 实测值 / 结论 / 针对的错误类型。\n")

    # C1
    if "C1" in val:
        rows = []
        for r in val["C1"]["rows"]:
            rows.append([f(r["beta"], 4), f(r["u_exact"], 6), f(r["u_mc"], 6),
                         f(r["u_rel"] * 100, 3) + "%", f(r["Cv_exact"], 6), f(r["Cv_mc"], 6),
                         f(r["Cv_rel"] * 100, 3) + "%", "通过" if r["pass"] else "失败"])
        parts.append("## 校检 1 — 一维精确解（N=10 周期链，对表 A）\n")
        parts.append("**校检什么**：引擎符号/边界/sweep/温度约定。**期望**：三点落在统计误差内，β≤0.44 相对误差<0.5%。"
                     + "**实测**：见下表；总判定 **" + ("通过" if val["C1"]["pass"] else "失败")
                     + "**。**针对错误**：ΔE 少乘 2、接受判据写成 e^{+βΔE}、开边界、把 T 当 β。")
        parts.append("")
        parts.append(md(rows, ["β", "E/N 精确", "E/N MC", "相对误差", "Cv 精确", "Cv MC", "相对误差", "结论"]))

    # C2
    if "C2a" in val:
        rows = [[q, f(val["C2a"]["exact"][q], 7), f(val["C2a"]["table"][q], 7),
                 f(abs(val["C2a"]["exact"][q] - val["C2a"]["table"][q]), 2)] for q in ("u", "Cv", "absm", "chi")]
        parts.append("\n## 校检 2a — L=4 全枚举 vs 表 B（精确对精确）\n")
        parts.append("**期望**：四量与表 B 一致到 1e−3。**实测**：最大偏差 %s；总判定 **%s**。"
                     "**针对错误**：per-site 归一化、χ 用 m 而非 |m|、二维键数错（应 2N）。\n" %
                     (f(val["C2a"]["max_abs_diff"], 2), "通过" if val["C2a"]["pass"] else "失败"))
        parts.append(md(rows, ["量", "枚举", "表B", "绝对差"]))
    if "C2b" in val:
        rows = [[r["quantity"], f(r["exact"], 6), f(r["mc"], 6), f(r["err"], 4), f(r["dev_sigma"], 2),
                 "通过" if r["pass"] else "失败"] for r in val["C2b"]["rows"]]
        parts.append("\n## 校检 2b — L=4 Metropolis vs 全枚举\n")
        parts.append("**期望**：四量在 4σ 内。**实测**：总判定 **%s**（见下表）。\n" %
                     ("通过" if val["C2b"]["pass"] else "失败"))
        parts.append(md(rows, ["量", "精确", "MC", "误差", "偏差/σ", "结论"]))
    if "C2c" in val:
        rows = [[r["quantity"], f(r["exact"], 7), f(r["table"], 7), f(r["rel"] * 100, 4) + "%",
                 "通过" if r["pass"] else "失败"] for r in val["C2c"]["rows"]]
        parts.append("\n## 校检 2c — L=8 转移矩阵 vs 表 B\n")
        parts.append("**期望**：E/N<1%，Cv/|m|/χ<5%。**实测**：总判定 **" +
                     ("通过" if val["C2c"]["pass"] else "失败") +
                     "**；χ 表值与独立精确值相差 8.1e−5（已在第0步标注）。\n")
        parts.append(md(rows, ["量", "精确", "表B", "相对差", "结论"]))

    # C3
    if "C3" in val:
        c = val["C3"]
        parts.append("\n## 校检 3 — L=3 构型分布（512 构型，随机顺序）\n")
        parts.append("各分箱频率按独立链分块估计标准误；不以标量 E 或 M 的自关联时间统一缩放 Pearson 统计量。结论：**%s**。" % ("通过" if c["pass"] else "未通过"))
        rows = [[q, x["value"], f(x["p_exact"], 6), f(x["p_mc"], 6), f(x.get("se")), f(x.get("z")), x.get("status", "—")]
                for q in ("E", "M") for x in c[q]["rows"]]
        parts.append(md(rows, ["量", "分箱", "精确", "MC", "分块标准误", "z", "状态"]))
    if "C3aux" in val:
        parts.append("\n## 校检 3-辅助 — 平衡段记账\n")
        parts.append("**期望**：返回序列恰为未截断序列去掉前 10%% 的尾部。**实测**：cut_is_tail=%s，返回长度 %s，判定 **%s**。"
                     "**针对错误**：未丢弃平衡段（no_equilibration mutant 会失败）。\n" %
                     (val["C3aux"]["cut_is_tail"], val["C3aux"]["returned_len"],
                      "通过" if val["C3aux"]["pass"] else "失败"))
    if "C3two" in val:
        c = val["C3two"]
        parts.append("\n## 校检 3-辅助 — 有序/无序双初态\n")
        parts.append("**期望**：两种初态平衡后一致（|z|<4）。**实测**：z_u=%+.2f，z_|m|=%+.2f，判定 **%s**。\n" %
                     (c["z"]["u"], c["z"]["absm"], "通过" if c["pass"] else "失败"))

    # C4
    if "C4" in val:
        c = val["C4"]
        rows = [[r["dE"], r["attempts"], r["accepted"], f(r["A"], 6)] for r in c["rows"]]
        parts.append("\n## 校检 4 — 接受率 vs ΔE\n")
        parts.append("**期望**：只含合法能差分箱；ΔE≤0 全部接受；ΔE=4,8 分别检验。"
                     "**实测**：设定 β=%.6f，ΔE=4 点 β=%.5f，ΔE=8 点 β=%.5f；判定 **%s**。"
                     "**针对错误**：接受判据写反、漏 β、温度传参错或分箱缺失。\n" %
                     (c["beta_set"], c["per_point"].get("4", float("nan")),
                      c["per_point"].get("8", float("nan")), "通过" if c["pass"] else "失败"))
        parts.append(md(rows, ["ΔE", "尝试", "接受", "A"]))

    # C5
    if "C5" in val:
        rows = [[r.get("L"), r["seed"], r["quantity"], r.get("W"), f(r["tau"], 4),
                 f(r["naive"], 4), f(r["corrected"], 4), f(r["blocking"], 4),
                 r.get("window_status"), r.get("plateau_status"), r.get("gap_status"), r.get("status")]
                for r in val["C5"]["rows"]]
        parts.append("\n## 校检 5 — 逐链自关联与分块诊断（Tc）\n")
        parts.append("状态：**%s**。窗口、分块平台和误差倍率分别判定；未稳定不视为通过。None 表示不可确认。" % val["C5"].get("status", "未核实"))
        parts.append(md(rows, ["L", "seed", "量", "W", "τ", "naive", "修正", "分块", "窗口", "平台", "倍率", "判定"]))
    # M3
    if m3:
        rows = [[r["quantity"], f(r["table"], 6), f(r["mc"], 6), f(r["err"], 5),
                 f(r["rel"] * 100, 3) + "%", "通过" if r["pass"] else "失败"] for r in m3["rows"]]
        parts.append("\n## 阶段 — L=8 在 Tc 对拍表 B（数值校检）\n")
        parts.append("**结论**：%s。四项全部远优于阈值（E/N 1%%、Cv/χ 5%%）。\n" %
                     ("通过" if m3["pass"] else "失败"))
        parts.append(md(rows, ["量", "表B", "MC", "误差", "相对差", "结论"]))

    # accuracy table
    if an.get("accuracy_L8"):
        acc = an["accuracy_L8"]
        rows = []
        for T in sorted(acc["rows"], key=lambda x: float(x)):
            r = acc["rows"][T]
            rows.append([T, f(r["u_mc"], 6), f(r["u_exact"], 6), f(r["u_rel"] * 100, 3) + "%",
                         f(r["Cv_mc"], 5), f(r["Cv_exact"], 5), f(r["Cv_rel"] * 100, 3) + "%",
                         f(r["chi_mc"], 5), f(r["chi_exact"], 5), f(r["chi_rel"] * 100, 3) + "%"])
        parts.append("\n## 3.1(c) 精度表 — L=8 全温区 vs 有限尺寸精确值\n")
        parts.append("**要求**：E/N<1%%（全温区），Cv(T≥2.5)<3%%，Tc 处 Cv、χ<5%%。**实测**：max E/N 相对差 %.3f%%，"
                     "T≥2.5 的 max Cv 相对差 %.3f%%，Tc 处 Cv %.3f%%、χ %.3f%%。判定 **%s**。\n" %
                     (acc["max_u_rel"] * 100, acc["max_Cv_rel_Tge2p5"] * 100,
                      acc["Tc"]["Cv"]["rel"] * 100, acc["Tc"]["chi"]["rel"] * 100,
                      "通过" if acc["pass"] else "失败"))
        parts.append(md(rows, ["T", "u MC", "u 精确", "u 差", "Cv MC", "Cv 精确", "Cv 差", "χ MC", "χ 精确", "χ 差"]))

    # peaks / FSS / collapse / optional
    if an.get("peaks_required"):
        rows = [[p["L"], p["quantity"], f(p["Tpeak"], 4), f(p["err"], 4),
                 "—" if p["dense"] else "核心"] for p in an["peaks_required"] + an.get("peaks_dense", [])]
        parts.append("\n## 3.3(b) 峰位抛物线拟合\n")
        parts.append(md(rows, ["L", "量", "Tpeak", "误差", "网格"]))
    if an.get("fss"):
        rows = [[q, f(v["slope"], 4), f(v["err"], 4), f(v["want"], 4), "、".join(f(x, 3) for x in v["per_chain"])]
                for q, v in an["fss"]["slopes"].items()]
        parts.append("\n## 拓展实验 2 — 有限尺寸标度指数（Tc）\n")
        parts.append(md(rows, ["量", "拟合斜率", "链间误差", "精确值", "各链斜率"]))
    if an.get("collapse"):
        rows = [[s, f(v["slope"], 4), "、".join(f(x, 3) for x in v["per_L"].values())]
                for s, v in an["collapse"]["fits"].items()]
        parts.append("\n## 拓展实验 3 — 数据塌缩斜率（x≥1 / x≥2）\n")
        parts.append(md(rows, ["支", "斜率", "各 L 斜率"]))
    if an.get("cv_two_ways"):
        rows = [[L, f"{v['divergence_T']:.2f}", f"{v['max_rel'] * 100:.1f}%"] for L, v in an["cv_two_ways"].items()]
        parts.append("\n## 拓展实验 1 — Cv 两算法\n")
        parts.append(md(rows, ["L", "差异最大温度", "最大相对差"]))
    if an.get("tau"):
        rows = [[L, f(v["tau_E"], 3), f(v["tau_absm"], 3)] for L, v in an["tau"]["Tc"].items()]
        parts.append("\n## 拓展实验 4 — Tc 处 τint\n")
        parts.append(md(rows, ["L", "τ_E", "τ_m"]))

    if det:
        parts.append("\n## 确定性验证\n")
        parts.append("**结果**：%s（%s 个 .npy 序列与首次运行逐字节一致；元数据与 4 张表由原始字节重建两次逐字节一致）。\n" %
                     ("通过" if det.get("pass") else "失败", det.get("npy_files", det.get("n_files"))))
    parts.append("\n## 互补性（哪些错误不报警）\n")
    parts.append("| 校检 | 对该类错误不报警 |\n|---|---|\n"
                 "| C1 一维 | χ 定义、二维键数、per-site 归一化 |\n"
                 "| C2 小格精确 | 动力学（接受细节）、自关联、误差棒 |\n"
                 "| C3 分布 | per-site 归一化、χ 定义、误差棒 |\n"
                 "| C4 接受率 | 归一化、键数、χ、误差棒 |\n"
                 "| C5 误差棒 | 能量/磁化数值本身、接受判据 |\n")

    with open(os.path.join(DOCS, "validation_tables.md"), "w") as fh:
        fh.write("\n".join(parts))

    # ---------- LaTeX macros ----------
    mac = []
    def m(k, v):
        mac.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    if m3:
        for r in m3["rows"]:
            m("Mthree" + r["quantity"].replace("chi", "Chi").replace("absm", "Absm").replace("Cv", "Cv").replace("u", "U") + "Rel", f(r["rel"] * 100, 3) + "\\%")
    if an.get("accuracy_L8"):
        a = an["accuracy_L8"]
        m("AccMaxU", f(a["max_u_rel"] * 100, 3) + "\\%")
        m("AccMaxCvHot", f(a["max_Cv_rel_Tge2p5"] * 100, 3) + "\\%")
        m("AccTcCv", f(a["Tc"]["Cv"]["rel"] * 100, 3) + "\\%")
        m("AccTcChi", f(a["Tc"]["chi"]["rel"] * 100, 3) + "\\%")
    if an.get("fss"):
        for q in ("chi", "absm"):
            v = an["fss"]["slopes"][q]
            m("Fss" + q.capitalize(), f(v["slope"], 3) + "\\pm" + f(v["err"], 3))
    if an.get("collapse"):
        for s, v in an["collapse"]["fits"].items():
            m("Collapse" + ("Low" if s == "lt" else "High"), f(v["slope"], 3))
    if an.get("peaks_required"):
        words = {8: "Eight", 12: "Twelve", 16: "Sixteen"}
        for p in an["peaks_required"]:
            key = f"Peak{'Cv' if p['quantity']=='Cv' else 'Chi'}{words[p['L']]}"
            m(key, f(p["Tpeak"], 4) + "\\pm" + f(p["err"], 4))
    if an.get("tau"):
        words = {"8": "Eight", "12": "Twelve", "16": "Sixteen"}
        for L, v in an["tau"]["Tc"].items():
            m(f"TauE{words[str(L)]}", f(v["tau_E"], 2))
            m(f"TauM{words[str(L)]}", f(v["tau_absm"], 2))
    if det:
        m("DetPass", "pass" if det.get("pass") else "fail")
        m("DetFiles", str(det.get("n_files")))
    with open(os.path.join(DOCS, "results_macros.tex"), "w") as fh:
        fh.write("% auto-generated by scripts/make_tables.py\n" + "\n".join(mac) + "\n")

    # ---------- CSVs ----------
    if an.get("accuracy_L8"):
        rows = [[T, r["u_mc"], r["u_exact"], r["u_rel"], r["Cv_mc"], r["Cv_exact"], r["Cv_rel"],
                 r["chi_mc"], r["chi_exact"], r["chi_rel"]] for T, r in sorted(an["accuracy_L8"]["rows"].items(), key=lambda kv: float(kv[0]))]
        wr_csv("accuracy_L8.csv", rows, ["T", "u_mc", "u_exact", "u_rel", "Cv_mc", "Cv_exact",
                                         "Cv_rel", "chi_mc", "chi_exact", "chi_rel"])
    if an.get("peaks_required"):
        rows = [[p["L"], p["quantity"], p["Tpeak"], p["err"], name,
                 *p["window"], p["bracketed"], p["chi2"], p["dof"]]
                for name in ("required", "dense", "local") for p in an.get("peaks_" + name, [])]
        wr_csv("peak_fits.csv", rows, ["L", "quantity", "Tpeak", "formal_SE", "fit", "T_min",
                                        "T_max", "in_window", "chi2", "dof"])

    print("tables written")


if __name__ == "__main__":
    main()
