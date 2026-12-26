# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""production.py -- parameter grid, independent chains, resumable storage.

Determinism: each chain is a pure function of (L, T, seed).  Raw series are
stored as .npy (no zip timestamps) and metadata as sorted JSON, so reruns are
byte-identical.  No wall-clock timestamp is written into any physics file.
"""
from __future__ import annotations
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import ising_core as core
from . import errors

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
RESULTS = os.path.join(ROOT, "results")

TEMPS = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.7, 3.0, 3.3, 3.5]
LS = [8, 12, 16]
N_FAR = 20000
N_NEAR = 100000
EQ_FRAC = 0.1
BASE_SEED = 20261130


def n_sweeps_for(T: float) -> int:
    return N_NEAR if (2.1 <= T <= 2.45) else N_FAR


def derive_seed(L: int, T: float, chain: int) -> int:
    return BASE_SEED + 100003 * L + int(round(T * 1000)) * 17 + chain


def _tag(L: int, T: float, seed: int) -> str:
    return f"L{L}_T{T:.6f}_s{seed}"


TC = 1.0 / 0.44068679350977147
_METRICS = tuple(f"{q}{suffix}" for q in ("u", "Cv", "absm", "chi")
                 for suffix in ("", "_naive", "_corrected", "_blocking")) + (
                     "U", "tau_E", "tau_absm", "W_E", "W_absm")
_FLAGS = ("tau_ok_E", "tau_ok_absm", "tau_capped_E", "tau_capped_absm")
_CHAIN_FILE = re.compile(r"(L\d+_T\d+\.\d{6}_s\d+)(\.json|_E\.npy|_M\.npy)")


class ArchiveError(RuntimeError):
    """An unsafe archive must be reconciled or restored, never overwritten."""


def _paths(L, T, seed, raw_dir=None):
    base = Path(RAW if raw_dir is None else raw_dir) / _tag(L, T, seed)
    return tuple(Path(f"{base}{suffix}") for suffix in ("_E.npy", "_M.npy", ".json"))


def _atomic_write(path, write, *, binary=False):
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb" if binary else "w", newline=None if binary else "") as f:
            write(f)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def write_json(path, data):
    _atomic_write(path, lambda f: json.dump(data, f, sort_keys=True, indent=1))


def file_record(path):
    path = Path(path)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"file": path.name, "sha256": digest, "bytes": path.stat().st_size}


def _stored_manifest(results_dir, records):
    entries = [records[name] for name in sorted(records)]
    man = {"raw_files": entries, "n_files": len(entries)}
    write_json(Path(results_dir) / "manifest.json", man)
    return man


def _read_npy(path, length, dtype):
    # mmap checks the actual NPY header and rejects short data without allocating
    # from a potentially corrupt header. The exact byte count rejects trailers.
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if (not isinstance(data, np.memmap) or data.shape != (length,)
            or data.dtype != np.dtype(dtype) or data.offset + data.nbytes != path.stat().st_size):
        raise ValueError(f"unexpected NPY shape, dtype or byte length in {path.name}")
    return data


def _read_chain(meta_path, raw_dir, *, check_metrics=True):
    with meta_path.open() as f:
        meta = json.load(f)
    for key in ("L", "seed", "n_sweeps", "n_eq", "n_meas", "accept", "attempts"):
        if type(meta[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    L, T, seed, n = (meta[k] for k in ("L", "T", "seed", "n_sweeps"))
    if type(T) not in (int, float) or not math.isfinite(T) or T <= 0 or L <= 0 or n <= 0:
        raise ValueError("invalid chain identity")
    e_path, m_path, j_path = _paths(L, T, seed, raw_dir)
    if j_path != meta_path:
        raise ValueError("metadata identity disagrees with filename")
    n_eq = int(n * EQ_FRAC)
    if (meta["n_eq"] != n_eq or meta["n_meas"] != n - n_eq
            or meta["mode"] != ("checkerboard" if L % 2 == 0 else "random")
            or meta["attempts"] != n * L * L or not 0 <= meta["accept"] <= meta["attempts"]
            or meta["accept_rate"] != meta["accept"] / meta["attempts"]):
        raise ValueError("inconsistent chain bookkeeping")
    if check_metrics:
        for key in _METRICS:
            if type(meta[key]) not in (float, int) or not math.isfinite(meta[key]):
                raise ValueError(f"invalid metric {key}")
        if any(type(meta[k]) is not bool for k in _FLAGS):
            raise ValueError("invalid autocorrelation flags")
    _read_npy(e_path, n - n_eq, "int32")
    _read_npy(m_path, n - n_eq, "int16")
    return meta


def checked_archive(*, results_dir=None, raw_dir=None, check_metrics=True):
    """Return ({task: metadata}, {filename: manifest entry}) after validating raw."""
    results_dir = Path(RESULTS if results_dir is None else results_dir)
    raw_dir = Path((RAW if results_dir == Path(RESULTS) else results_dir / "raw")
                   if raw_dir is None else raw_dir)
    manifest_path = results_dir / "manifest.json"
    try:
        if raw_dir.is_symlink() or manifest_path.is_symlink():
            raise ValueError("raw directory and manifest must not be symlinks")
        raw = {p.name: p for p in raw_dir.iterdir()} if raw_dir.exists() else {}
        if not manifest_path.exists():
            if raw:
                raise ValueError("raw files exist without a manifest")
            return {}, {}
        with manifest_path.open() as f:
            man = json.load(f)
        entries = man["raw_files"]
        if (not isinstance(entries, list) or type(man["n_files"]) is not int
                or man["n_files"] != len(entries)):
            raise ValueError("invalid manifest count")
        records = {}
        groups = {}
        for entry in entries:
            name = entry["file"]
            match = _CHAIN_FILE.fullmatch(name)
            if (not match or name in records or type(entry["bytes"]) is not int or entry["bytes"] <= 0
                    or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])):
                raise ValueError(f"invalid manifest entry {name!r}")
            records[name] = entry
            groups.setdefault(match[1], set()).add(match[2])
        if raw.keys() != records.keys():
            raise ValueError(f"manifest/file set mismatch (missing={sorted(records.keys() - raw.keys())}, "
                             f"untracked={sorted(raw.keys() - records.keys())})")
        for name, path in raw.items():
            if path.is_symlink() or not path.is_file() or file_record(path) != records[name]:
                raise ValueError(f"manifest integrity mismatch for {name}")
        metas = {}
        for stem, suffixes in groups.items():
            if suffixes != {".json", "_E.npy", "_M.npy"}:
                raise ValueError(f"incomplete triplet {stem}")
            meta = _read_chain(raw[stem + ".json"], raw_dir, check_metrics=check_metrics)
            metas[tuple(meta[k] for k in ("L", "T", "seed", "n_sweeps"))] = meta
        return metas, records
    except (OSError, ValueError, TypeError, KeyError, OverflowError, EOFError) as exc:
        raise ArchiveError(f"Unsafe production archive at {raw_dir}: {exc}. "
                           "Restore a trusted manifest and files, or use a fresh output directory.") from exc


def _chain_metadata(L, T, seed, r, d):
    return {
        "L": L, "T": T, "seed": seed, "mode": r.mode,
        "n_sweeps": r.n_sweeps, "n_eq": r.n_eq, "n_meas": int(r.E.size),
        "accept": int(r.accept), "attempts": int(r.attempts),
        "accept_rate": float(r.acceptance_rate),
        "u": d["u"], "u_naive": d["u_naive"], "u_corrected": d["u_corrected"], "u_blocking": d["u_blocking"],
        "Cv": d["Cv"], "Cv_naive": d["Cv_naive"], "Cv_corrected": d["Cv_corrected"], "Cv_blocking": d["Cv_blocking"],
        "absm": d["absm"], "absm_naive": d["absm_naive"], "absm_corrected": d["absm_corrected"], "absm_blocking": d["absm_blocking"],
        "chi": d["chi"], "chi_naive": d["chi_naive"], "chi_corrected": d["chi_corrected"], "chi_blocking": d["chi_blocking"],
        "U": d["U"],
        "tau_E": d["tau_E"], "W_E": d["W_E"], "tau_ok_E": bool(d["tau_ok_E"]), "tau_capped_E": bool(d["tau_capped_E"]),
        "tau_absm": d["tau_absm"], "W_absm": d["W_absm"], "tau_ok_absm": bool(d["tau_ok_absm"]),
        "tau_capped_absm": bool(d["tau_capped_absm"]),
    }


def simulate_chain(args):
    L, T, seed, n_sweeps = args
    r = core.run_chain(L, T, n_sweeps, seed, eq_frac=EQ_FRAC)
    d = errors.chain_error(r.E, r.M, L, r.beta)
    return _chain_metadata(L, T, seed, r, d), r.E, r.M


def _commit_chain(task, result, results_dir, raw_dir, records):
    meta, energy, magnetization = result
    paths = _paths(*task[:3], raw_dir=raw_dir)
    if any(os.path.lexists(path) for path in paths):
        raise ArchiveError(f"Refusing to replace an existing chain: {paths[-1]}")
    created = []
    try:
        for path, data in zip(paths, (energy, magnetization)):
            _atomic_write(path, lambda f: np.save(f, data, allow_pickle=False), binary=True)
            created.append(path)
        write_json(paths[-1], meta)
        created.append(paths[-1])
        _read_chain(paths[-1], raw_dir)
        entries = {path.name: file_record(path) for path in paths}
        _stored_manifest(results_dir, records | entries)
    except Exception:
        for path in created:
            path.unlink()
        raise
    records.update(entries)
    return meta



def _fmt(x):
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.10g}"
    return str(x)


def build_tasks(extra_tc=True, densify=False):
    temps = list(TEMPS)
    if extra_tc:
        temps.append(TC)
    if densify:
        temps += [2.15, 2.25, 2.35, 2.45]
    tasks = []
    for L in LS:
        for T in temps:
            n = n_sweeps_for(T)
            for chain in range(4):
                tasks.append((L, float(T), derive_seed(L, T, chain), n))
    return tasks


def run_grid(workers: int = 8, extra_tc: bool = True, densify: bool = False, *,
             results_dir=None) -> list[dict]:
    raw_dir = Path(RAW if results_dir is None else Path(results_dir) / "raw")
    results_dir = Path(RESULTS if results_dir is None else results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(results_dir, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ArchiveError(f"Production is already writing to {results_dir}") from exc
        return _run_grid(workers, extra_tc, densify, results_dir, raw_dir)
    finally:
        os.close(fd)


def _run_grid(workers, extra_tc, densify, results_dir, raw_dir):
    archived, records = checked_archive(results_dir=results_dir, raw_dir=raw_dir)
    tasks = build_tasks(extra_tc=extra_tc, densify=densify)
    pending = [task for task in tasks if task not in archived]
    # Reject a changed run plan before any mutations (tags omit n_sweeps).
    for task in pending:
        if any(path.name in records for path in _paths(*task[:3], raw_dir=raw_dir)):
            raise ArchiveError(f"Run plan conflicts with the archived chain {task}; use a fresh output directory")
    raw_dir.mkdir(parents=True, exist_ok=True)
    if workers <= 1:
        for task in pending:
            archived[task] = _commit_chain(task, simulate_chain(task), results_dir, raw_dir, records)
    elif pending:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(simulate_chain, task): task for task in pending}
            for fut in as_completed(futs):
                task = futs.pop(fut)
                archived[task] = _commit_chain(task, fut.result(), results_dir, raw_dir, records)
    metas = sorted((archived[task] for task in tasks), key=lambda m: (m["L"], m["T"], m["seed"]))
    _write_csv(metas, results_dir=results_dir)
    return metas


def _write_csv(metas, *, results_dir=None):
    results_dir = Path(RESULTS if results_dir is None else results_dir)
    chain_keys = ["L", "T", "seed", "mode", "n_meas", "accept_rate",
                  "u", "u_naive", "u_corrected", "u_blocking", "tau_E", "W_E", "tau_ok_E",
                  "Cv", "Cv_naive", "Cv_corrected", "Cv_blocking",
                  "absm", "absm_naive", "absm_corrected", "absm_blocking", "tau_absm", "W_absm", "tau_ok_absm",
                  "chi", "chi_naive", "chi_corrected", "chi_blocking", "U"]
    def emit_csv(f):
        w = csv.writer(f)
        w.writerow(chain_keys)
        for m in metas:
            w.writerow([_fmt(m.get(k)) for k in chain_keys])
    _atomic_write(results_dir / "chains.csv", emit_csv)

    groups = {}
    for m in metas:
        groups.setdefault((m["L"], m["T"]), []).append(m)
    keys = ["L", "T", "n_meas", "accept_rate",
            "u", "u_err", "Cv", "Cv_err", "absm", "absm_err", "chi", "chi_err", "U", "U_err",
            "tau_E", "tau_absm", "naive_over_corrected_u", "blocking_over_naive_u"]
    rows = []
    for (L, T), ms in sorted(groups.items()):
        row = {"L": L, "T": T, "n_meas": sum(m["n_meas"] for m in ms),
               "accept_rate": float(np.mean([m["accept_rate"] for m in ms]))}
        for q in ("u", "Cv", "absm", "chi", "U"):
            xs = np.array([m[q] for m in ms], float)
            row[q] = float(xs.mean())
            row[q + "_err"] = float(xs.std(ddof=1) / np.sqrt(len(xs)))
        row["tau_E"] = float(np.mean([m["tau_E"] for m in ms]))
        row["tau_absm"] = float(np.mean([m["tau_absm"] for m in ms]))
        row["naive_over_corrected_u"] = float(np.mean([m["u_naive"] / m["u_corrected"] for m in ms]))
        row["blocking_over_naive_u"] = float(np.mean([m["u_blocking"] / m["u_naive"] for m in ms]))
        rows.append(row)
    def emit_summary_csv(f):
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([_fmt(r[k]) for k in keys])
    _atomic_write(results_dir / "summary.csv", emit_summary_csv)
    write_json(results_dir / "summary.json", rows)


def _write_manifest():
    # Historical repair_meta entry point. Normal production always verifies the
    # previous manifest first and adds only newly committed records.
    records = {p.name: file_record(p) for p in Path(RAW).iterdir() if p.is_file()}
    return _stored_manifest(RESULTS, records)


def load_summary():
    with open(os.path.join(RESULTS, "summary.json")) as f:
        return json.load(f)


def load_chains():
    rows = []
    with open(os.path.join(RESULTS, "chains.csv")) as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if k in ("mode",):
                    continue
                try:
                    r[k] = float(v)
                except (ValueError, TypeError):
                    pass
            rows.append(r)
    return rows
