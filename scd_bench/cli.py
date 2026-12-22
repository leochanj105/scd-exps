"""SCD E0 benchmark generator (Python 3.10+, standard library only).

Generate paired functional tasks and nominal type environments:
    python scd_benchgen.py generate --out-dir e0 --types 2 --cases 20 --worlds 5
Inspect templates:
    python scd_benchgen.py templates
Evaluate one completion (independent grammar, type and functionality checks):
    python scd_benchgen.py check --dataset e0/instances.jsonl --id task_0000_world_000 --answer '...'
Validate the implementation:
    python scd_benchgen.py self-test

The generated EBNF uses the XGrammar/GBNF dialect.  Installing XGrammar is
optional; add --validate-xgrammar to generate for real grammar parsing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .checking import check_completion
from .dataset import load_instance
from .export import generate_dataset
from .lang import OPERATIONS, call_count, expr_depth, used_ops
from .selftest import self_test
from .tasks import TEMPLATES


def list_templates(_args) -> None:
    print(f"{'Template':29} {'Family':13} Calls Depth Vars Operations")
    for t in TEMPLATES:
        print(f"{t.name:29} {t.family:13} {call_count(t.reference):5} "
              f"{expr_depth(t.reference):5} {len(t.roles):4} {','.join(sorted(used_ops(t.reference)))}")


def check_record(args) -> None:
    matches = []
    with Path(args.dataset).open(encoding="utf-8") as fp:
        for line in fp:
            row = json.loads(line)
            if row["id"] == args.id:
                matches.append(row)
    if len(matches) != 1:
        raise ValueError(f"Expected one record for {args.id}, found {len(matches)}")
    row = matches[0]
    task, catalog, typing = load_instance(row)
    print(json.dumps(check_completion(args.answer, task, catalog, typing), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="generate benchmark and paired worlds")
    gen.add_argument("--out-dir", default="e0_bench")
    gen.add_argument("--types", type=int, default=2, help="number of nominal types")
    gen.add_argument("--cases", type=int, default=20, help="functional cases (before multiplying by worlds)")
    gen.add_argument("--worlds", type=int, default=5, help="semantic worlds per functional case")
    gen.add_argument("--ops", nargs="+", choices=list(OPERATIONS), default=list(OPERATIONS))
    gen.add_argument("--min-calls", type=int, default=2)
    gen.add_argument("--max-calls", type=int, default=4)
    gen.add_argument("--min-depth", type=int, default=1)
    gen.add_argument("--max-depth", type=int, default=4)
    gen.add_argument("--min-vars", type=int, default=2)
    gen.add_argument("--max-vars", type=int, default=4)
    gen.add_argument("--distractor-vars", type=int, default=0)
    gen.add_argument("--templates", nargs="+", help="restrict to named templates")
    gen.add_argument("--template-sampling", choices=["stratified", "uniform"], default="stratified",
                     help="stratify by (reference call count, AST depth), or shuffle eligible templates")
    gen.add_argument("--variable-style", choices=["named", "opaque"], default="named")
    gen.add_argument("--symbol-style", choices=["named", "opaque"], default="named")
    gen.add_argument("--return-style", choices=["balanced", "random"], default="balanced")
    gen.add_argument("--functional-seed", type=int, default=42)
    gen.add_argument("--semantic-seed", type=int, default=1337)
    gen.add_argument("--domain-min", type=int, default=0)
    gen.add_argument("--domain-max", type=int, default=5)
    gen.add_argument("--functional-tests", type=int, default=0,
                     help="0: exhaustive finite domain; N>0: deterministic sampled assignments")
    gen.add_argument("--max-exhaustive-points", type=int, default=100_000)
    gen.add_argument("--emit-cfg-files", action="store_true")
    gen.add_argument("--validate-xgrammar", action="store_true")
    gen.add_argument("--overwrite", action="store_true")
    gen.set_defaults(handler=generate_dataset)
    sub.add_parser("templates", help="list all task templates").set_defaults(handler=list_templates)
    check = sub.add_parser("check", help="independently evaluate a generated expression")
    check.add_argument("--dataset", required=True)
    check.add_argument("--id", required=True)
    check.add_argument("--answer", required=True)
    check.set_defaults(handler=check_record)
    sub.add_parser("self-test", help="run model-free validation").set_defaults(handler=self_test)
    args = parser.parse_args()
    try:
        args.handler(args)
    except (ValueError, FileExistsError) as e:
        parser.error(str(e))
