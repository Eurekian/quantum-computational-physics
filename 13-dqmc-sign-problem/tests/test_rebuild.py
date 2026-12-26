# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Fast regressions for the rebuild guardrails, with no production sampling."""
import json

import numpy as np
import pytest

from src import determinism, optional, pipeline
from src.dqmc import analyze_reweighted


@pytest.mark.parametrize("signs, central_defined", [
    ([1, -1, 1, -1], False),  # all deleted-bin denominators vanish
    ([1, 1, -1, -1], False),  # full denominator vanishes, replicates defined
    ([1, -1, 1, 1], True),    # one deleted-bin denominator vanishes
])
@pytest.mark.filterwarnings("ignore:Degrees of freedom <= 0 for slice:RuntimeWarning")
def test_undefined_reweighted_jackknife(signs, central_defined):
    obs = {"E": np.arange(4.)}
    # The bin estimator can also lack enough valid ratios; test JK separately.
    result = analyze_reweighted(obs, signs, 2)
    assert np.isfinite(result["observables"]["E"]["mean"]) == central_defined
    assert np.isnan(result["observables"]["E"]["err_jackknife"])
    assert np.isfinite(analyze_reweighted(obs, signs, 2, "no_reweight")["observables"]["E"]["err_jackknife"])


def test_defined_reweighted_jackknife():
    obs = {"E": np.arange(4.)}
    assert analyze_reweighted(obs, np.ones(4), 2)["observables"]["E"]["err_jackknife"] == 1.0


@pytest.mark.parametrize("mode, main_passed, optional_passed, code, calls", [
    ([], False, True, 1, ["main"]),
    ([], True, False, 1, ["main", "optional"]),
    (["--main-only"], True, False, 0, ["main"]),
    (["--skip-optional"], False, True, 1, ["main"]),
    (["--optional-only"], False, True, 1, []),
    (["--optional-only"], True, False, 1, ["optional"]),
])
def test_pipeline_check_exit_status(tmp_path, monkeypatch, mode, main_passed, optional_passed, code, calls):
    seen = []

    def run_main(*args, **kwargs):
        seen.append("main")
        return {"checks": {"summary": {"all_passed": main_passed}}, "rows": []}

    def run_optional(*args):
        seen.append("optional")
        return {"summary": {"all_passed": optional_passed}}

    monkeypatch.setattr(pipeline, "run_main", run_main)
    monkeypatch.setattr(optional, "run_optional_all", run_optional)
    monkeypatch.setattr(pipeline, "RESULTS_DIR", tmp_path)
    if main_passed:
        (tmp_path / "main_results.json").write_text("{}")
        (tmp_path / "checks.json").write_text('{"summary":{"all_passed":true}}')
    assert pipeline.main(mode) == code
    assert seen == calls


def test_snapshot_rejects_incomplete_extra_and_symlink(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    out = tmp_path / "hashes.json"
    for name in determinism.MAIN_FILES:
        (results / name).write_text(name)
    assert determinism.snapshot(results, out, mode="main")["n_files"] == 6
    assert determinism.compare(out, out, mode="main")
    with pytest.raises(ValueError, match="missing=.*optional_summary"):
        determinism.snapshot(results, out, mode="full")
    extra = results / "stale.json"
    extra.write_text("stale")
    with pytest.raises(ValueError, match="unexpected=.*stale.json"):
        determinism.snapshot(results, out, mode="main")
    extra.unlink()
    checks = results / "checks.json"
    checks.unlink()
    checks.symlink_to(results / "mutants.json")
    with pytest.raises(ValueError, match="invalid=.*checks.json"):
        determinism.snapshot(results, out, mode="main")


def test_compare_rejects_two_identically_incomplete_hashes(tmp_path):
    out = tmp_path / "identical.json"
    out.write_text('{"n_files":0,"hashes":{}}')
    assert determinism.main(["compare", str(out), str(out)]) == 1
