# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Tests for src/checks.py: REFERENCE constants, the C01-C17 registry and
CHECKS.md generation (conventions, stage A)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("src.checks", reason="src/checks.py not delivered yet")
from src.checks import ALL_CHECK_IDS, REFERENCE, CheckResult, run_checks, write_checks_md

# PLAN 0.1 / lecture-notes appendix D, transcribed INDEPENDENTLY of src/checks
EXPECTED_REFERENCE = {
    "N16_full_dim": 65536.0,
    "N16_sz0_dim": 12870,
    "N16_orbits": 810,
    "N16_dims_per_k": [810, 800, 808, 800, 809, 800, 808, 800, 810, 800, 808,
                       800, 809, 800, 808, 800],
    "E0_J20": -7.142296360617,
    "E0_per_N_J20": -0.446393522539,
    "E0_thermo_limit": 0.25 - np.log(2.0),
    "E0_J205": -6.0,
    "N4_heisenberg_E0": -2.0,
    "N2_spectrum": [-0.75, 0.25, 0.25, 0.25],
    "dimer_overlap_N16": 7.8125e-3,
    "dimer_T_N16": 0.0078125,
    "h_sat_J20": 2.0,
    "h_sat_J205": 2.236236822958,
    "spin_gap_J20": 0.270189682250,
    "spin_gap_J205": 0.285717141070,
    "E1_minus_E0_J20": 0.270189682250,
    "E1_minus_E0_J205": 0.0,
    "J2scan_pi_energy_at_0p6": -6.097524026962,   # erratum: label is k=0
}


def test_reference_constants_match_plan():
    for key, val in EXPECTED_REFERENCE.items():
        assert key in REFERENCE, f"missing REFERENCE entry {key!r}"
        got = REFERENCE[key]
        if isinstance(val, list):
            np.testing.assert_allclose(got, val, atol=1e-15)
        else:
            assert got == pytest.approx(val, abs=1e-15), key


def test_reference_E0k_tables():
    t0 = np.asarray(REFERENCE["E0k_J20"])
    t5 = np.asarray(REFERENCE["E0k_J205"])
    assert len(t0) == 16 and len(t5) == 16
    assert t0[0] == pytest.approx(-7.142296360617, abs=1e-12)   # k = 0
    assert t0[8] == pytest.approx(-6.872106678366, abs=1e-12)   # k = pi
    assert t0[1] == pytest.approx(-6.523407057381, abs=1e-12) and t0[15] == t0[1]
    assert t5[0] == pytest.approx(-6.0, abs=1e-12) and t5[8] == pytest.approx(-6.0, abs=1e-12)
    assert t5[4] == pytest.approx(-5.0, abs=1e-12) and t5[12] == pytest.approx(-5.0, abs=1e-12)


def test_check_ids_complete():
    assert ALL_CHECK_IDS == [f"C{i:02d}" for i in range(1, 18)]


def test_run_checks_subset_and_unknown_id():
    res = run_checks(["C03", "C04"])
    assert len(res) == 2 and all(isinstance(r, CheckResult) for r in res)
    assert res[0].name.startswith("C03")
    with pytest.raises(ValueError):
        run_checks(["C99"])


def test_write_checks_md(tmp_path):
    res = run_checks(["C04"])
    path = tmp_path / "CHECKS.md"
    write_checks_md(res, str(path))
    text = path.read_text(encoding="utf-8")
    assert "C04" in text and "PASS" in text and "校检什么" in text
    assert "1/1 checks passed" in text


@pytest.mark.slow
def test_all_checks_pass_on_default_config():
    """C01-C17 on the production (N=16) configuration - the whole registry
    must be green on the healthy baseline."""
    results = run_checks()
    failed = [r.name for r in results if not r.passed]
    assert not failed, f"checks failed: {failed}"
    assert len(results) == 17
    # every result must carry the five required reporting fields non-trivially
    for r in results:
        assert r.what and r.error_class and r.expected and r.measured
