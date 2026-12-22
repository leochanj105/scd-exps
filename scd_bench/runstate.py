"""Run-directory bookkeeping: identity, resume checks, results file, summaries.

Standard library only, so it can be tested without torch.

A run directory holds:
    config.json     written once when the run is created and never rewritten
    sessions.jsonl  one line per start or resume of the run
    results.jsonl   one line per finished (id, mode) generation, appended
    summary.csv     per-mode summary, rebuilt from results.jsonl

The run *identity* is stored in config.json and compared on every resume:
    settings      dataset, versions, model and revision, device type, dtype, decoding
    code          SHA-256 of the source files
    dependencies  Python and package versions
    performance   settings that change speed: hardware model, thread counts,
                  numeric-precision switches, attention and mask backends
Resuming is refused if any part differs. The full session environment (the
performance profile plus host details such as the selected GPU index and free
memory) is recorded for the original run in config.json and for every session
in sessions.jsonl; host details are not compared.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

CONFIG = "config.json"
SESSIONS = "sessions.jsonl"
RESULTS = "results.jsonl"
SUMMARY = "summary.csv"
MODES = ("none", "base", "scd")


class RunStateError(RuntimeError):
    """The run directory cannot be used safely; nothing was modified."""


class ResumeMismatch(RunStateError):
    def __init__(self, differences: list[str]):
        self.differences = differences
        super().__init__("cannot resume: run identity differs from config.json at "
                         + ", ".join(differences) + ". Use a new --run-dir (or --overwrite).")


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def code_fingerprint(paths: Iterable[Path], root: Path) -> dict:
    """SHA-256 of each source file (by path relative to root) and of the whole set."""
    files = {str(p.resolve().relative_to(root.resolve())): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(paths)}
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"sha256": combined, "files": files}


def diff_paths(old, new, prefix: str = "") -> list[str]:
    """Dotted paths at which two JSON-like values differ."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(set(old) | set(new), key=str):
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in old or k not in new:
                out.append(p)
            else:
                out.extend(diff_paths(old[k], new[k], p))
        return out
    return [] if old == new else [prefix or "<root>"]


def _write_json_atomic(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_results(path: Path, *, repair: bool) -> tuple[list[dict], dict | None]:
    """Read results.jsonl.

    A final line without a trailing newline is an incomplete record from an
    interrupted write; it is never used. With repair=True its raw bytes are
    saved to a sidecar file and results.jsonl is truncated to the last complete
    line, so later appends start on a fresh line. With repair=False the file is
    not modified. Any complete line that is not valid JSON, or a repeated
    (id, mode) pair, raises RunStateError without modifying anything.
    """
    if not path.exists():
        return [], None
    data = path.read_bytes()
    cut = data.rfind(b"\n") + 1          # bytes [0, cut) are complete lines
    complete, fragment = data[:cut], data[cut:]
    rows, seen = [], set()
    for n, line in enumerate(complete.split(b"\n")[:-1], start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise RunStateError(f"{path}: line {n} is not valid JSON ({e}); not resuming") from e
        key = (row.get("id"), row.get("mode"))
        if key in seen:
            raise RunStateError(f"{path}: duplicate record for {key} at line {n}; not resuming")
        seen.add(key)
        rows.append(row)
    recovery = None
    if fragment:
        recovery = {"incomplete_bytes": len(fragment), "kept_records": len(rows), "saved_to": None}
        if repair:
            sidecar = path.with_name(f"{path.name}.incomplete-{datetime.datetime.now():%Y%m%dT%H%M%S%f}")
            sidecar.write_bytes(fragment)
            with path.open("r+b") as fp:
                fp.truncate(cut)
            recovery["saved_to"] = sidecar.name
    return rows, recovery


REQUIRED_IDENTITY = ("settings", "code", "dependencies", "performance")


def open_run(run_dir: Path, identity: dict, environment: dict, argv: list[str]) -> tuple[list[dict], dict]:
    """Create or resume a run directory.

    identity: compared on resume; must contain REQUIRED_IDENTITY sections.
    environment: this session's environment, recorded but not compared. The
    first session's environment is also stored in config.json.
    Returns the existing result rows and the session record appended.
    """
    missing = [k for k in REQUIRED_IDENTITY if k not in identity]
    if missing:
        raise ValueError(f"run identity lacks {missing}")
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path, results_path = run_dir / CONFIG, run_dir / RESULTS
    if config_path.exists():
        stored = json.loads(config_path.read_text(encoding="utf-8"))
        differences = diff_paths(stored.get("identity"), identity)
        if differences:
            raise ResumeMismatch(differences)
        resumed = True
    else:
        if results_path.exists() or (run_dir / SESSIONS).exists():
            raise RunStateError(f"{run_dir} has results but no {CONFIG}; not resuming")
        _write_json_atomic(config_path, {"identity": identity, "environment": environment,
                                         "created": now_iso(), "argv": argv})
        resumed = False
    # Validate before touching anything; repair only after the identity matched.
    rows, recovery = load_results(results_path, repair=True)
    session = {"started": now_iso(), "resumed": resumed, "records_before": len(rows),
               "recovered_incomplete_record": recovery, "argv": argv, "environment": environment}
    with (run_dir / SESSIONS).open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(session) + "\n")
    return rows, session


def append_result(fp, record: dict) -> None:
    fp.write(json.dumps(record, ensure_ascii=False) + "\n")
    fp.flush()
    os.fsync(fp.fileno())


# ---------- Summaries ----------

def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return (s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2) if s else 0.0


def summarize(results: list[dict]) -> list[dict]:
    """One row per mode. G, CF and truncation use n; C|G and F|G use G_count."""
    rows = []
    for mode in MODES:
        rs = [r for r in results if r["mode"] == mode]
        if not rs:
            continue
        n = len(rs)
        g = [r for r in rs if r["score"]["G"]]
        n_c = sum(1 for r in g if r["score"]["C"])
        n_f = sum(1 for r in g if r["score"]["F"])
        n_cf = sum(1 for r in rs if r["score"]["CF"])
        n_trunc = sum(1 for r in rs if r.get("stop_reason") == "max_new_tokens")
        comp = [r["compile_seconds"] for r in rs if r.get("compile_seconds") is not None]
        secs = [r.get("generation_seconds", 0.0) for r in rs]
        toks = sum(r.get("generated_tokens", 0) for r in rs)
        rows.append({
            "mode": mode, "n": n, "errors": sum(1 for r in rs if r.get("error")),
            "G_count": len(g), "G": round(len(g) / n, 4),
            "C_given_G_count": n_c, "C_given_G": round(n_c / len(g), 4) if g else "",
            "F_given_G_count": n_f, "F_given_G": round(n_f / len(g), 4) if g else "",
            "CF_count": n_cf, "CF": round(n_cf / n, 4),
            "stop_eos": sum(1 for r in rs if r.get("stop_reason") == "eos"),
            "truncated_count": n_trunc, "truncation_rate": round(n_trunc / n, 4),
            "prompt_tokens_mean": round(sum(r.get("prompt_tokens", 0) for r in rs) / n, 1),
            "generated_tokens_mean": round(toks / n, 1),
            "generated_tokens_total": toks,
            "compile_seconds_mean": round(sum(comp) / len(comp), 6) if comp else "",
            "generation_seconds_mean": round(sum(secs) / n, 3),
            "generation_seconds_median": round(_median(secs), 3),
            "generation_seconds_total": round(sum(secs), 2),
            "tokens_per_second": round(toks / sum(secs), 2) if sum(secs) else "",
        })
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
