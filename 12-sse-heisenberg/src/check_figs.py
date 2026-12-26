# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Objective figure audit: (1) text bounding-box overlap/clipping,
(2) plotted arrays re-derived independently from the result tables.
"""
from __future__ import annotations

import csv
import glob
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import matplotlib.axis as maxis  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.container import ErrorbarContainer  # noqa: E402
import figs  # noqa: E402

TAB = os.path.join(ROOT, "results", "tables")
DAT = os.path.join(ROOT, "figs", "data")
OUT = []


def _stale_tick_texts(fig):
    """Tick labels whose tick location is outside the current view limits."""
    bad = set()
    for tick in fig.findobj(maxis.Tick):
        ax = tick.axes
        if ax is None:
            continue
        loc = tick.get_loc()
        is_x = isinstance(tick, maxis.XTick)
        lim = ax.get_xlim() if is_x else ax.get_ylim()
        try:
            inside = (min(lim) - 1e-12) <= loc <= (max(lim) + 1e-12)
        except TypeError:
            inside = True
        if not inside:
            for t in tick.findobj(match=lambda a: hasattr(a, "get_text")):
                bad.add(id(t))
    return bad


def texts_of(fig):
    out = []
    seen = set()
    stale = _stale_tick_texts(fig)
    for t in fig.findobj(match=lambda a: hasattr(a, "get_text")):
        if id(t) in seen or id(t) in stale:
            continue
        seen.add(id(t))
        try:
            s = t.get_text()
        except Exception:
            continue
        if not s or not s.strip():
            continue
        if not t.get_visible():
            continue
        try:
            bb = t.get_window_extent(fig.canvas.get_renderer())
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        dup = any(s == s2 and abs(bb.x0 - b2.x0) <= 1 and abs(bb.y0 - b2.y0) <= 1
                  and abs(bb.x1 - b2.x1) <= 1 and abs(bb.y1 - b2.y1) <= 1 for s2, b2 in out)
        if dup:
            continue
        out.append((s, bb))
    return out


def audit(fig, name):
    fig.canvas.draw()
    texts = texts_of(fig)
    figbb = fig.bbox
    problems = []
    # savefig(bbox_inches='tight') expands the canvas, so only flag text that
    # lies far outside the drawn area.
    m = 0.08 * figbb.width
    for s, bb in texts:
        if bb.x1 < -m or bb.y1 < -m or bb.x0 > figbb.x1 + m or bb.y0 > figbb.y1 + m:
            problems.append(f"far-outside text {s!r} bbox=({bb.x0:.0f},{bb.y0:.0f},{bb.x1:.0f},{bb.y1:.0f})")
    for (s1, b1), (s2, b2) in itertools.combinations(texts, 2):
        inter = b1.intersection(b1, b2)
        if inter is None:
            continue
        area = inter.width * inter.height
        if area <= 0:
            continue
        small = min(b1.width * b1.height, b2.width * b2.height)
        if small <= 0:
            continue
        frac = area / small
        # legend labels live next to handles; ignore tiny grazes (<20% of the
        # smaller box).  Anything above is a real overlap.
        if frac > 0.20:
            problems.append(f"overlap {frac:.2f} between {s1!r} and {s2!r}")
    OUT.append((name, len(texts), problems))
    return problems


def reference_ed(N):
    """Independent spin-matrix tensor-product Hamiltonian, periodic ring."""
    from functools import reduce
    z = np.diag([0.5, -0.5])
    x = np.array([[0, 0.5], [0.5, 0]])
    y = np.array([[0, -0.5j], [0.5j, 0]])
    H = np.zeros((2**N, 2**N))
    for i in range(N):
        j = (i + 1) % N
        for op in (x, y, z):
            H += reduce(np.kron, [op if k in (i, j) else np.eye(2)
                                  for k in range(N)]).real
    return np.linalg.eigh(H)


def equal(actual, expected, name):
    assert np.shape(actual) == np.shape(expected), f"{name}: shape mismatch"
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12,
                               equal_nan=True, err_msg=name)


def verify_errorbar(ax, container, x, y, err, name):
    line, caps, (stems,) = container.lines
    assert container.has_yerr and not container.has_xerr, name
    equal(line.get_xdata(), x, name + " x")
    equal(line.get_ydata(), y, name + " y")
    _, plotted_err = container.qmc_uncertainty
    np.testing.assert_allclose(plotted_err, err, rtol=1e-9, atol=0, equal_nan=True,
                               err_msg=name + " unscaled SE")
    assert len(caps) == 2 and line.get_markersize() <= 3, name
    assert to_rgba(line.get_markerfacecolor())[3] == 0, name
    all_caps = {cap for c in ax.containers if isinstance(c, ErrorbarContainer)
                for cap in c.lines[1]}
    ref_z = max((l.get_zorder() for l in ax.lines if l not in all_caps), default=0)
    for cap, sign in zip(caps, (-1, 1)):
        equal(cap.get_xdata(), x, name + " cap x")
        np.testing.assert_array_equal(cap.get_ydata(), line.get_ydata() + sign*plotted_err,
                                      err_msg=name + " exact cap y")
        assert cap.get_visible() and cap.get_marker() == "_", name
        assert cap.get_zorder() > max(ref_z, stems.get_zorder()), name
        *rgb, alpha = to_rgba(cap.get_markeredgecolor())
        assert max(rgb) < 0.25 and alpha == 1, name
    segments = stems.get_segments()
    assert len(segments) == len(x), name
    for j, seg in enumerate(segments):
        if np.isnan(y[j]):
            assert len(seg) == 0, name
        else:
            xc, yc, se = line.get_xdata()[j], line.get_ydata()[j], plotted_err[j]
            np.testing.assert_array_equal(seg, [[xc, yc-se], [xc, yc+se]],
                                          err_msg=name + " exact stem endpoints")


def write_uncertainty_csv(rendered):
    """The companion must round-trip all and only the plotted uncertainty points."""
    expected = []
    for i, fig in enumerate(rendered, 1):
        for j, ax in enumerate(fig.axes, 1):
            for container in ax.containers:
                if not isinstance(container, ErrorbarContainer):
                    continue
                name, err = container.qmc_uncertainty
                for (x, y), se in zip(container.lines[0].get_xydata(), err):
                    if np.isfinite(y):
                        expected.append((i, j, name, x, y, se))
    path = os.path.join(TAB, "figure_uncertainties.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["figure", "panel", "series", "x", "estimate", "se"])
        writer.writerows((i, j, name, float(x), float(y), float(se))
                         for i, j, name, x, y, se in expected)
    with open(path, newline="") as f:
        actual = [(int(r["figure"]), int(r["panel"]), r["series"],
                   float(r["x"]), float(r["estimate"]), float(r["se"]))
                  for r in csv.DictReader(f)]
    assert actual == expected, "CSV must exactly match the plotted estimates and SEs"
    print(f"Uncertainty companion: {len(expected)} points verified")


def verify_data(rendered=None):
    with open(os.path.join(TAB, "summary.json")) as f:
        S = json.load(f)

    def rows(prefix, field=None):
        return sorted((p for k, p in S.items() if k.startswith(prefix)
                       and (field is None or field in p)), key=lambda p: p["beta"])

    def arr(ps, key):
        return np.array([p[key] for p in ps])

    def check(i, **expected):
        with np.load(os.path.join(DAT, f"fig{i}.npz")) as d:
            for key, value in expected.items():
                equal(d[key], value, f"fig{i}: {key}")

    def line(i, panel, index, x, y, horizontal=False):
        if rendered is None:
            return
        l = rendered[i-1].axes[panel].lines[index]
        if not horizontal:
            equal(l.get_xdata(), x, f"fig{i} line x")
        equal(l.get_ydata(), y, f"fig{i} line y")

    def errorbar(i, panel, index, x, y, err):
        if rendered is None:
            return
        ax = rendered[i-1].axes[panel]
        c = [c for c in ax.containers if isinstance(c, ErrorbarContainer)][index]
        verify_errorbar(ax, c, x, y, err, f"fig{i} panel {panel+1} series {index+1}")

    ps = rows("chain32_")
    beta, N = arr(ps, "beta"), arr(ps, "N")
    T = 1 / beta
    E = (arr(ps, "nb")/4 - arr(ps, "n")/beta)/N
    Ee = arr(ps, "n_err")/(beta*N)
    # Independently pool moments and delete one equal-size block at a time.
    cv, cve = [], []
    for p in ps:
        paths = sorted(glob.glob(os.path.join(ROOT, "results", "raw", p["label"]+"_r*.json")))
        assert len(paths) == p["replicas"]
        blocks = []
        for path in paths:
            with open(path) as f:
                blocks.extend(json.load(f)["bins"])
        b = np.asarray(blocks)
        b = b[b[:,4] > 0]
        a, a2 = b[:,0]/b[:,4], b[:,1]/b[:,4]
        k = len(a)
        assert np.all(b[:,4] == b[0,4])
        def heat(x, y):
            return (y-x*x-x)/p["N"]
        cv.append(heat(a.mean(), a2.mean()))
        loo = heat((a.sum()-a)/(k-1), (a2.sum()-a2)/(k-1))
        cve.append(np.sqrt((k-1)/k*np.sum((loo-loo.mean())**2)))
    cv, cve = np.asarray(cv), np.asarray(cve)
    equal(E, arr(ps, "E")/N, "chain energy estimator")
    equal(cv, arr(ps, "cv"), "chain pooled heat estimator")
    check(1, T=T, E=E, Ee=Ee, Bethe=0.25-np.log(2))
    check(2, T=T, cv=cv, cve=cve)
    errorbar(1, 0, 0, T, E, Ee)
    errorbar(2, 0, 0, T, cv, cve)
    Ts = np.linspace(0.05, 4, 120)
    for k, size in enumerate((8, 10)):
        ev, V = reference_ed(size)
        w = np.exp(-(ev[None, :] - ev.min()) / Ts[:, None])
        w /= w.sum(axis=1, keepdims=True)
        mean = w @ ev
        heat = np.sum(w * (ev - mean[:, None])**2, axis=1) / (size*Ts**2)
        check(1, **{f"T{size}": Ts, f"E{size}": mean/size})
        check(2, **{f"T{size}": Ts, f"cv{size}": heat})
        line(1, 0, 3+k, Ts, mean/size)
        line(2, 0, 3+k, Ts, heat)
        if size == 8:
            # Thermal trace of |sum_j exp(i q j) S_j^z|^2 / N.
            # Explicit basis spin products; no call to production ED helpers.
            spin = np.array([[0.5 if bit == "0" else -0.5
                              for bit in format(j, "08b")] for j in range(256)])
            weights = np.exp(-2*(ev-ev.min()))
            rho = abs(V)**2 @ (weights/weights.sum())
            q8 = np.arange(5)*np.pi/4
            ref8 = np.array([rho @ abs(spin @ np.exp(1j*q*np.arange(8)))**2 / 8
                             for q in q8])
    line(1, 0, 5, None, [0.25-np.log(2)]*2, horizontal=True)
    n, ne, M = arr(ps, "n"), arr(ps, "n_err"), arr(ps, "M_final")
    h = S["chain32_b16"]
    sweeps = np.arange(len(h["hist_n"]))*h["hist_step"]+1
    check(3, beta=beta, n=n, ne=ne, M=M, four_thirds=4*n/3,
          density=n/(beta*N), density_err=ne/(beta*N), limit=np.log(2),
          sweeps=sweeps, hist_n=h["hist_n"], hist_M=h["hist_M"])
    errorbar(3, 0, 0, beta, n/(beta*N), ne/(beta*N))
    line(3, 0, 3, None, [np.log(2)]*2, horizontal=True)
    line(3, 1, 0, beta, M)
    errorbar(3, 1, 0, beta, 4*n/3, 4*ne/3)
    errorbar(3, 1, 1, beta, n, ne)
    if rendered is not None:
        assert [len(ax.containers) for ax in rendered[2].axes] == [1, 2, 0]
        assert rendered[2].axes[1].get_yscale() == "log"
    line(3, 2, 0, sweeps, h["hist_M"])
    line(3, 2, 1, sweeps, h["hist_n"])
    ps = rows("chain32_", "S_phys")
    q = np.arange(17)*2*np.pi/32
    sf, se = arr(ps, "S_phys")[:, :17], arr(ps, "S_phys_err")[:, :17]
    check(4, q=np.tile(q, (len(ps), 1)), S=sf, Se=se, T=1/arr(ps,"beta"),
          q8=q8, S8=ref8, beta8=2)
    for j in range(len(ps)):
        errorbar(4, 0, j, q, sf[j], se[j])
    line(4, 0, 3*len(ps), q8, ref8)
    if rendered is not None:
        lo, hi = rendered[3].axes[0].get_xlim()
        assert lo < 0 and hi > np.pi
    ps = rows("chain32_", "C")
    r = np.arange(17)
    # Fourier transform of the physical structure factor, independently via cosine sum.
    corr = arr(ps, "S_phys") @ np.cos(2*np.pi*np.arange(32)[:,None]*r/32)/32
    equal(corr, arr(ps, "C")[:, :17], "correlation Fourier relation")
    signed = corr * (-1)**r
    ce = arr(ps, "C_err")[:, :17]
    keep = abs(signed) > 3*ce
    y, err = np.where(keep, signed, np.nan), np.where(keep, ce, np.nan)
    check(5, r=r, T=1/arr(ps,"beta"), C=signed, Cerr=ce, keep=keep,
          plotted=y, plotted_err=err)
    for j in range(len(ps)):
        errorbar(5, 0, j, r, y[j], err[j])
    for j, (pre, ref) in enumerate((("sq4_", -0.701780), ("sq8_", -0.673))):
        ps = rows(pre)
        t = 1/arr(ps,"beta")
        e = (arr(ps,"nb")/4 - arr(ps,"n")*t)/arr(ps,"N")
        ee = arr(ps,"n_err")*t/arr(ps,"N")
        equal(e, arr(ps,"E")/arr(ps,"N"), f"{pre} energy estimator")
        check(6, **{pre+"T":t, pre+"E":e, pre+"Ee":ee, pre+"ref":ref})
        errorbar(6, j, 0, t, e, ee)
        line(6, j, 3, None, [ref]*2, horizontal=True)
    d = np.genfromtxt(os.path.join(TAB,"acceptance.csv"), delimiter=",", names=True)
    rate = np.where(d["branch"] == 0, d["ins_rate"], d["rem_rate"])
    att = np.where(d["branch"] == 0, d["ins_att"], d["rem_att"])
    check(7, n=d["n"], branch=d["branch"], rate=rate, att=att)
    for j, domain in enumerate((np.arange(16), np.arange(1,7))):
        formula = np.array([min(1, 2/(16-k)) if j == 0 else min(1, (7-k)/8)
                            for k in domain])
        sel = (d["branch"] == j) & (att >= 200) & np.isin(d["n"], domain)
        x, y = d["n"][sel], rate[sel]
        err = np.sqrt(y*(1-y)/att[sel])
        check(7, **{f"n{j}":domain, f"formula{j}":formula, f"measured_n{j}":x,
                    f"measured_rate{j}":y, f"measured_err{j}":err})
        line(7, j, 0, domain, formula)
        errorbar(7, j, 0, x, y, err)
    return True


def verify_xi(f):
    from pathlib import Path
    a = np.load(Path(DAT) / "fig8.npz")
    rows = []
    for N in (32, 64):
        for T in (.0625, .125, .25, .5):
            label = f"chain{N}_b{1/T:g}"
            raw = [json.loads(p.read_text()) for p in sorted((Path(ROOT)/"results/raw").glob(label+"_r*.json"))]
            assert len(raw) == {32: 4, 64: 2}[N]
            b = np.concatenate([np.array(d["bins"]) for d in raw])
            assert np.all(b[:, 3] == b[0, 3]) and b[0, 3] > 0
            sp = b[:, 5:] / (N*b[:, 3,None])
            def length(v):
                k = N//2
                return np.sqrt(2*v[k]/(v[k-1]+v[k+1])-1)/(2*np.sin(np.pi/N))
            loo = np.array([length(np.delete(sp, j, axis=0).mean(0)) for j in range(len(sp))])
            se = loo.std(ddof=0)*np.sqrt(len(sp)-1)
            xi = length(sp.mean(0))
            rows.append([N, T, xi, se, len(sp)])
            equal(a[label+"_block_S"], sp, label+" blocks")
            equal(a[label+"_jackknife_xi"], loo, label+" jackknife")
    rows = np.array(rows)
    equal(a["rows"], rows, "xi data")
    table = np.loadtxt(Path(TAB) / "xi.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(table, rows, rtol=5e-10)
    Ts = np.geomspace(.0625, .5, 100)
    x, y, w = np.log(rows[4:,1]), np.log(rows[4:,2]), rows[4:,2]/rows[4:,3]
    X = np.column_stack([x, np.ones(len(x))]) * w[:,None]
    fit = np.linalg.lstsq(X, w*y, rcond=None)[0]
    equal(a["fit"], fit, "xi fit")
    equal(a["fit_cov"], np.linalg.inv(X.T @ X), "xi fit covariance")
    equal(a["curve_T"], Ts, "xi grid")
    equal(a["curve_reference"], .25/Ts, "xi theory reference")
    equal(a["curve_fit"], np.exp(fit[1])*Ts**fit[0], "xi fit curve")
    left, right = f.axes
    for axis in ("x", "y"):
        assert getattr(left, f"get_shared_{axis}_axes")().joined(left, right)
        for panel in (left, right):
            assert getattr(panel, f"get_{axis}scale")() == "log"
            equal(getattr(panel, f"get_{axis}lim")(), getattr(left, f"get_{axis}lim")(),
                  f"xi shared {axis} limits")
            equal(getattr(panel, f"get_{axis}ticks")(), a[f"{axis}ticks"], f"xi {axis} ticks")
    for N, panel in zip((32, 64), (left, right)):
        q = rows[rows[:, 0] == N]
        c, = (c for c in panel.containers if isinstance(c, ErrorbarContainer))
        verify_errorbar(panel, c, *q[:, 1:4].T, f"xi N={N}")
        ref, = (line for line in panel.lines if line.get_label().startswith("Reference "))
        equal(ref.get_xydata(), np.column_stack((Ts, .25/Ts)), f"xi N={N} plotted reference")
        fits = [line for line in panel.lines if line.get_label().startswith("$N=64$ fit ")]
        if N == 64:
            trend, = fits
            equal(trend.get_xydata(), np.column_stack((Ts, np.exp(fit[1])*Ts**fit[0])),
                  "xi plotted fit")
        else:
            assert not fits
    return True


def verify_sq_peak_zoom(fig, dat):
    """Re-derive all four peak means/SEs from production bins, not Fig. 4."""
    from pathlib import Path
    T = np.array([0.5, 0.25, 0.125, 0.0625])
    q = np.pi
    peaks, errors = [], []
    for t in T:
        paths = sorted((Path(ROOT)/"results"/"raw").glob(f"chain32_b{1/t:g}_r*.json"))
        assert len(paths) == 4
        blocks = np.concatenate([json.loads(p.read_text())["bins"] for p in paths])
        assert len(blocks) == 80 and np.all(blocks[:, 3] > 0)
        values = blocks[:, 5+16] / (32*blocks[:, 3])
        peaks.append(values.mean())
        errors.append(values.std(ddof=1)/np.sqrt(len(values)))
    xlim = (q-np.pi/64, q+np.pi/64)
    ylim = (-0.003, 0.003)
    with np.load(Path(dat)/"fig4_peak_zoom.npz") as data:
        expected = dict(q=q, T=T, peak_mean=peaks, deviation=np.zeros(4),
                        se=errors, xlim=xlim, ylim=ylim)
        assert set(data.files) == set(expected)
        for key, value in expected.items():
            equal(data[key], value, "peak zoom " + key)
    assert len(fig.axes) == len(T)
    for ax, temp, mean, se in zip(fig.axes, T, peaks, errors):
        assert len(ax.containers) == 1
        assert f"$T={temp:g}$" in ax.get_title() and f"{mean:.6f}" in ax.get_title()
        equal(ax.get_xlim(), xlim, "peak zoom x window")
        equal(ax.get_ylim(), ylim, "peak zoom y window")
        assert ax.get_yscale() == "linear" and 0 < se < ylim[1]
        verify_errorbar(ax, ax.containers[0], [q], [0.0], [se], f"peak zoom T={temp:g}")
    return True


def main():
    import tempfile
    from pathlib import Path
    import analysis_xi
    saved = Path(ROOT) / "figs"
    with tempfile.TemporaryDirectory(prefix="qmc-fig-audit-") as scratch:
        figs.FIG = str(scratch)
        figs.DAT = str(Path(scratch)/"data")
        analysis_xi.FIG = Path(scratch)
        analysis_xi.TAB = Path(TAB)
        Path(figs.DAT).mkdir()
        result = verify_fresh(analysis_xi)
        staged = {p.relative_to(scratch) for p in Path(scratch).rglob('*') if p.is_file()}
        assert len(staged) == 27, f"expected nine PNG/PDF/NPZ triplets, got {len(staged)}"
        for name in sorted(staged):
            assert (saved/name).read_bytes() == (Path(scratch)/name).read_bytes(), f"saved figure mismatch: {name}"
        print(f"Saved figure bytes verified: {len(staged)} files (including xi)")
    return result


def verify_fresh(analysis_xi):
    figs_list = [figs.fig_energy, figs.fig_cv, figs.fig_nM, figs.fig_Sq,
                 figs.fig_Cr, figs.fig_square, figs.fig_accept]
    bad = 0
    rendered = []
    for i, fn in enumerate(figs_list, 1):
        f = fn()
        assert f is not None, f"fig{i} missing"
        rendered.append(f)
        p = audit(f, f"fig{i}")
        bad += bool(p)
        print(f"[fig{i}] text audit: {len(p)} flagged")
        for x in p:
            print("   ", x)
    print("fig1-7 data/coordinate verification:", verify_data(rendered))
    f8 = analysis_xi.main(keep_figure=True, write_tables=False)
    print("fig8 data/coordinate verification:", verify_xi(f8))
    p = audit(f8, "fig8")
    bad += bool(p)
    print(f"[fig8] text audit: {len(p)} flagged", p)
    rendered.append(f8)
    zoom = figs.fig_Sq_peak_zoom()
    print("fig4_peak_zoom data/coordinate verification:", verify_sq_peak_zoom(zoom, figs.DAT))
    p = audit(zoom, "fig4_peak_zoom")
    bad += bool(p)
    print(f"[fig4_peak_zoom] text audit: {len(p)} flagged", p)
    rendered.append(zoom)
    write_uncertainty_csv(rendered)
    with open(os.path.join(TAB, "fig_overlap_report.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "text_count", "flag_count", "details"])
        for name, count, flags in OUT:
            w.writerow([name, count, len(flags), "; ".join(flags)])
    for f in rendered:
        figs.plt.close(f)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
