# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Pipeline tests; simulations and generated artifacts use temporary directories."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from scripts import run_determinism, run_validation
from src import production as P, run_all


TASKS = [(4, 2.5, seed, 256) for seed in (1, 2)]


def no_simulation(task):
    pytest.fail(f"Unexpected simulation of {task}")


@pytest.fixture
def small_grid(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "build_tasks", lambda **kw: TASKS)
    destination = tmp_path / "results"
    P.run_grid(workers=1, results_dir=destination)
    return destination


def file_bytes(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def test_valid_resume_and_read_only_audits(small_grid, monkeypatch):
    before = file_bytes(small_grid)
    assert run_determinism.audit(small_grid, workers=1)["pass"]
    monkeypatch.setattr(P, "simulate_chain", no_simulation)
    assert len(P.run_grid(workers=1, results_dir=small_grid)) == len(TASKS)
    assert file_bytes(small_grid) == before


def test_completed_chains_survive_interrupted_run(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "build_tasks", lambda **kw: TASKS)
    simulate = P.simulate_chain

    def interrupted(task):
        if task == TASKS[-1]:
            raise RuntimeError("injected failure")
        return simulate(task)

    monkeypatch.setattr(P, "simulate_chain", interrupted)
    with pytest.raises(RuntimeError, match="injected failure"):
        P.run_grid(workers=1, results_dir=tmp_path)
    chains, records = P.checked_archive(results_dir=tmp_path)
    assert list(chains) == TASKS[:1]
    assert len(records) == 3

    def resume(task):
        assert task == TASKS[-1]
        return simulate(task)

    monkeypatch.setattr(P, "simulate_chain", resume)
    assert len(P.run_grid(workers=1, results_dir=tmp_path)) == len(TASKS)


@pytest.mark.parametrize("damage,match", [
    ("truncated", "integrity mismatch"), ("no manifest", "without a manifest"),
    ("wrong dtype", "NPY shape, dtype or byte length"), ("wrong length", "NPY shape, dtype or byte length"),
    ("wrong identity", "identity disagrees"), ("conflicting run plan", "conflicts"),
])
def test_unsafe_archive_is_not_repaired_in_place(small_grid, monkeypatch, damage, match):
    e, _, j = P._paths(*TASKS[0][:3], raw_dir=small_grid / "raw")
    if damage == "truncated":
        e.write_bytes(e.read_bytes()[:-1])
    elif damage == "no manifest":
        (small_grid / "manifest.json").unlink()
    elif damage == "conflicting run plan":
        l, t, s, n = TASKS[0]
        monkeypatch.setattr(P, "build_tasks", lambda **kw: [(l, t, s, n + 1)])
    else:
        _, records = P.checked_archive(results_dir=small_grid)
        if damage == "wrong dtype":
            np.save(e, np.load(e).astype(np.float64))
            path = e
        elif damage == "wrong length":
            np.save(e, np.load(e)[:-1])
            path = e
        else:
            meta = json.loads(j.read_text())
            meta["T"] = 3.0
            P.write_json(j, meta)
            path = j
        records[path.name] = P.file_record(path)
        P._stored_manifest(small_grid, records)
    before = file_bytes(small_grid)
    monkeypatch.setattr(P, "simulate_chain", no_simulation)
    with pytest.raises(P.ArchiveError, match=match):
        P.run_grid(workers=1, results_dir=small_grid)
    assert file_bytes(small_grid) == before


def test_m3_recreated_from_archived_chains_without_rerun(tmp_path, monkeypatch):
    source = Path(P.RESULTS)
    if not (source / "manifest.json").is_file():
        pytest.skip("historical production archive not present")
    destination = tmp_path / "results"
    raw = destination / "raw"
    raw.mkdir(parents=True)
    manifest = json.loads((source / "manifest.json").read_text())
    records = {r["file"]: r for r in manifest["raw_files"]}
    copied = {}
    for seed in (P.derive_seed(8, P.TC, i) for i in range(4)):
        for path in P._paths(8, P.TC, seed, raw_dir=raw):
            shutil.copyfile(source / "raw" / path.name, path)
            copied[path.name] = records[path.name]
    P._stored_manifest(destination, copied)
    before = file_bytes(raw)
    monkeypatch.setattr(P, "RESULTS", str(destination))
    monkeypatch.setattr(P, "RAW", str(raw))
    monkeypatch.setattr(P, "simulate_chain", no_simulation)
    assert not (destination / "m3_gate.json").exists()
    actual = run_validation.write_m3()
    assert actual["pass"] is True
    assert json.loads((destination / "m3_gate.json").read_text()) == actual
    assert [r["mc"] for r in actual["rows"]] == pytest.approx(
        [-1.4920088541666667, 1.1439223774891416, 0.7776499131944443, 1.2003877965059135])
    assert file_bytes(raw) == before


@pytest.mark.parametrize("c1,c5,status", [(True, "unresolved", 0), (True, "fail", 1), (False, "pass", 1)])
def test_validation_hard_gates_and_diagnostic(tmp_path, monkeypatch, c1, c5, status):
    results = tmp_path / "missing-results"
    monkeypatch.setattr(P, "RESULTS", str(results))
    monkeypatch.setattr(P, "RAW", str(results / "raw"))
    for name in ("check_1d", "check_L4_enumeration", "check_L4_mc", "check_L8_exact_vs_table",
                 "check_L3_distribution", "check_equilibration", "check_two_initial_states", "check_acceptance"):
        flag = c1 if name == "check_1d" else True
        monkeypatch.setattr(run_validation.V, name, lambda flag=flag, **kw: {"pass": flag})
    monkeypatch.setattr(run_validation.V, "check_blocking", lambda **kw: {"pass": c5 == "pass", "status": c5})
    monkeypatch.setattr(run_validation, "write_m3", lambda: {"pass": True})
    assert run_validation.main() == status
    assert json.loads((results / "validation.json").read_text())["C5"]["status"] == c5


def test_full_pipeline_stops_at_failed_validation(monkeypatch):
    monkeypatch.setattr(run_validation, "main", lambda **kw: 1)
    monkeypatch.setattr(P, "run_grid", lambda **kw: pytest.fail("production ran after failed validation"))
    assert run_all.main(["--full"]) == 1


def test_figures_only_cannot_bypass_recorded_validation_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "RESULTS", str(tmp_path))
    P.write_json(tmp_path / "validation.json", {"C1": {"pass": False}})
    monkeypatch.setattr(run_validation, "write_c5", lambda _: pytest.fail("C5 ran despite hard failure"))
    assert run_all.main(["--figures"]) == 1
