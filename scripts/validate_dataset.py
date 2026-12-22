#!/usr/bin/env python3
"""Validate a generated dataset directory.

Usage: python scripts/validate_dataset.py data/generated/smoke [--expect N]

Checks: current grammar version; every record loads; qa.jsonl mirrors instances.jsonl; each reference
answer scores G=C=F=CF=True with the recorded type; exported grammar files (if
any) are byte-identical to the embedded grammars; config instance count matches.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scd_bench.cfg import GRAMMAR_VERSION  # noqa: E402
from scd_bench.checking import check_completion  # noqa: E402
from scd_bench.dataset import load_instance  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_dir", type=Path)
    ap.add_argument("--expect", type=int, help="expected number of records")
    args = ap.parse_args()
    d: Path = args.dataset_dir
    failures: list[str] = []
    rows = [json.loads(line) for line in (d / "instances.jsonl").open(encoding="utf-8")]
    qa = [json.loads(line) for line in (d / "qa.jsonl").open(encoding="utf-8")]
    config = json.loads((d / "config.json").read_text(encoding="utf-8"))

    versions = sorted({r.get("grammar_version", 1) for r in rows})
    if versions != [GRAMMAR_VERSION] or config.get("grammar_version") != GRAMMAR_VERSION:
        failures.append(f"grammar version {versions} (config {config.get('grammar_version')}), "
                        f"expected {GRAMMAR_VERSION}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        failures.append("duplicate record ids")
    if args.expect is not None and len(rows) != args.expect:
        failures.append(f"expected {args.expect} records, found {len(rows)}")
    if len(rows) != config["instances"]:
        failures.append(f"config.instances={config['instances']} but {len(rows)} records")
    if [{k: r[k] for k in ("id", "task_id", "question", "answer")} for r in rows] != qa:
        failures.append("qa.jsonl does not mirror instances.jsonl")

    gdir = d / "grammars"
    expected_files: set[str] = set()
    loaded = passed = grammar_ok = 0
    for r in rows:
        try:
            task, catalog, typing = load_instance(r)
        except Exception as e:  # noqa: BLE001
            failures.append(f"{r['id']}: load failed: {e}")
            continue
        loaded += 1
        s = check_completion(r["answer"], task, catalog, typing)
        if (s["G"], s["C"], s["F"], s["CF"]) == (True, True, True, True) \
                and s["inferred_type"] == r["reference_type"]:
            passed += 1
        else:
            failures.append(f"{r['id']}: reference answer scored {s}")
        if gdir.exists():
            ok = True
            for name, text in r["grammars"].items():
                fname = f"{r['id']}.{name}.ebnf"
                expected_files.add(fname)
                p = gdir / fname
                if not p.exists() or p.read_text(encoding="utf-8") != text:
                    ok = False
                    failures.append(f"{fname}: missing or differs from embedded grammar")
            grammar_ok += ok
    if gdir.exists():
        extra = {p.name for p in gdir.iterdir()} - expected_files
        if extra:
            failures.append(f"unexpected grammar files: {sorted(extra)}")

    print(f"records: {len(rows)} (loaded {loaded}); grammar version {versions}")
    print(f"reference answers G=C=F=CF=True: {passed}/{len(rows)}")
    if gdir.exists():
        print(f"records whose {len(expected_files) // max(len(rows), 1)} exported grammars match: "
              f"{grammar_ok}/{len(rows)}")
    else:
        print("grammars/: not exported (skipped)")
    for f in failures:
        print("FAIL:", f)
    print("PASS" if not failures else f"{len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
