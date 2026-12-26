# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Check C10: a full rerun must reproduce the data files byte for byte."""
import numpy as np

import bonds
import runner


def _bins_bytes(seed):
    r = runner.run_point(8, bonds.chain(8), 2.0, nmeas=20000, nbin=20,
                         nequi=500, seed=seed, check_every=0,
                         want_corr=True, corr_stride=3)
    return r["bins"].tobytes(), r["series"].tobytes(), r["hist_M"].tobytes()


def test_byte_identical_rerun():
    a = _bins_bytes(1234)
    b = _bins_bytes(1234)
    assert a[0] == b[0], "bins differ between identical runs"
    assert a[1] == b[1], "n series differs between identical runs"
    assert a[2] == b[2], "M history differs between identical runs"


def test_different_seed_differs():
    a = _bins_bytes(1)[0]
    b = _bins_bytes(2)[0]
    assert a != b, "different seeds produced identical data (RNG not seeded?)"


def test_point_seed_is_process_independent():
    import subprocess
    import sys
    import os
    code = ("import sys; sys.path.insert(0,'src'); import run_production as rp;"
            "print(rp.point_seed(dict(label='chain32_b16'), 2))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           check=True, env={**os.environ, "PYTHONHASHSEED": str(i)}).stdout.strip()
            for i in (0, 1, 2)}
    assert len(outs) == 1 and next(iter(outs)).isdigit(), outs


def test_parameter_keys_and_force(tmp_path, monkeypatch):
    import run_production as p
    monkeypatch.setattr(p, "RAW", tmp_path)
    task = dict(p.tasks("fast")[0], nmeas=2000)
    rev = p.revision()
    assert p.point_key(task, 0, rev) != p.point_key(dict(task, nmeas=4000), 0, rev)
    assert p.point_key(task, 0, rev) != p.point_key(dict(task, corr_stride=9), 0, rev)
    assert p.point_seed(task, 0) == p.point_seed(dict(task, nmeas=4000), 0)
    paths = p.point_paths(task, 0)
    _, timing = p.run_one((task, 0, rev, False))
    assert timing and all(f.exists() for f in paths)
    first = [f.read_bytes() for f in paths]
    assert p.run_one((task, 0, rev, False))[1] is None
    assert p.run_one((task, 0, rev, True))[1]
    assert [f.read_bytes() for f in paths] == first
    paths[1].write_bytes(b"corrupt")
    assert p.run_one((task, 0, rev, False))[1]
    assert [f.read_bytes() for f in paths] == first


def test_failed_recompute_cannot_publish(tmp_path, monkeypatch):
    import pytest
    import run_production as p
    monkeypatch.setattr(p, "RAW", tmp_path)
    task = dict(p.tasks("fast")[0], nmeas=2000)
    job = task, 0, p.revision(), True
    p.run_one(job)
    def fail(*args, **kwargs):
        raise RuntimeError("invalid attempt")
    monkeypatch.setattr(p.runner, "run_point", fail)
    with pytest.raises(RuntimeError, match="invalid attempt"):
        p.run_one(job)
    assert not list(tmp_path.iterdir())


def test_headroom_violation_discards_attempt(monkeypatch):
    import runner
    core = runner.SSEEngine
    fixed_count = 0
    class Engine:
        def __init__(self, *a, **kw):
            self.eng = core(*a, **kw)
            self.fail = False
        def set_adjust(self, value):
            nonlocal fixed_count
            self.eng.set_adjust(value)
            fixed_count += 1
            self.fail = fixed_count == 1
        def reset_meas(self, *a, **kw):
            self.measuring = True
            return self.eng.reset_meas(*a, **kw)
        @property
        def sweep_peak(self):
            return self.eng.M if self.fail and getattr(self, "measuring", False) else self.eng.sweep_peak
        def __getattr__(self, name):
            return getattr(self.eng, name)
    monkeypatch.setattr(runner, "SSEEngine", Engine)
    r = runner.run_point(8, bonds.chain(8), .5, 100, nbin=2, nequi=50, equil_stable=10)
    assert fixed_count == 2 and len(r["cutoff_restarts"]) == 1
    assert r["cutoff_restarts"][0]["M"] < r["M_final"]
    assert r["peak_n"] <= r["headroom_limit"] and list(r["bins"][:, 4]) == [50, 50]
