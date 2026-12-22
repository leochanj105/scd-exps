"""The `generate` pipeline: validate settings, sample tasks, write dataset files."""
from __future__ import annotations

import collections
import json
from pathlib import Path

from .cfg import GRAMMAR_VERSION
from .dataset import PROMPT_VERSION, SCHEMA_VERSION, make_instance, validate_instance
from .seeding import seed_for
from .tasks import eligible_templates, make_functional_task, sample_templates


def generate_dataset(args) -> None:
    if not 1 <= args.types <= 26:
        raise ValueError("--types must be 1..26")
    if args.cases < 1 or args.worlds < 1 or args.distractor_vars < 0:
        raise ValueError("cases and worlds must be positive; distractors nonnegative")
    if args.domain_min > args.domain_max or args.functional_tests < 0:
        raise ValueError("invalid functional evaluation settings")
    if (args.min_calls < 2 or args.min_calls > args.max_calls
            or args.min_depth < 1 or args.min_depth > args.max_depth
            or args.min_vars < 2 or args.min_vars > args.max_vars):
        raise ValueError("invalid complexity bounds (minimum 2 calls/variables)")
    if len(set(args.ops)) != len(args.ops):
        raise ValueError("operation list contains duplicates")
    choices = eligible_templates(templates=args.templates,
                                 min_calls=args.min_calls, max_calls=args.max_calls,
                                 min_depth=args.min_depth, max_depth=args.max_depth,
                                 min_vars=args.min_vars, max_vars=args.max_vars, ops=args.ops)
    if not choices:
        raise ValueError("No templates meet the functional filters. Adjust calls/depth/vars/ops.")
    if not args.functional_tests:
        npoints = (args.domain_max - args.domain_min + 1) ** max(
            len(t.roles) + args.distractor_vars for t in choices)
        if npoints > args.max_exhaustive_points:
            raise ValueError(f"Full domain has up to {npoints:,} assignments. Reduce domain/variables, "
                             "raise --max-exhaustive-points, or explicitly use --functional-tests N.")
    if args.validate_xgrammar:
        try:
            import xgrammar  # noqa: F401
        except ImportError as e:
            raise ValueError("Install xgrammar before using --validate-xgrammar") from e

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    outputs = [out / "instances.jsonl", out / "qa.jsonl", out / "config.json"]
    if not args.overwrite and (any(p.exists() for p in outputs) or (out / "grammars").exists()):
        raise FileExistsError("Output files already exist; choose a new --out-dir or pass --overwrite")
    chosen = sample_templates(choices, args.cases, args.functional_seed, args.template_sampling)
    smallest = min(len(t.roles) + args.distractor_vars for t in chosen)
    if smallest < args.types:
        raise ValueError(
            f"Selected tasks have as few as {smallest} variables, but --types={args.types}. "
            "To retain the same functional tasks across type-count sweeps, use the same "
            "--distractor-vars or --min-vars across all compared runs. "
            "No templates were silently filtered by type count."
        )
    if args.emit_cfg_files:
        (out / "grammars").mkdir(exist_ok=True)

    counts = collections.Counter()
    with (out / "instances.jsonl").open("w", encoding="utf-8") as all_file, \
         (out / "qa.jsonl").open("w", encoding="utf-8") as qa_file:
        for task_idx, t in enumerate(chosen):
            fseed = seed_for(args.functional_seed, "task", task_idx, t.name)
            task = make_functional_task(t, fseed, variable_style=args.variable_style,
                                       distractor_vars=args.distractor_vars,
                                       domain_min=args.domain_min, domain_max=args.domain_max,
                                       test_samples=args.functional_tests)
            for world_idx in range(args.worlds):
                row = make_instance(task, task_idx=task_idx, world_idx=world_idx,
                                    functional_seed=fseed, semantic_seed=args.semantic_seed,
                                    ntypes=args.types, ops=args.ops, symbol_style=args.symbol_style,
                                    return_style=args.return_style)
                validate_instance(row, args.validate_xgrammar)
                all_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                qa_file.write(json.dumps({k: row[k] for k in ("id", "task_id", "question", "answer")},
                                         ensure_ascii=False) + "\n")
                if args.emit_cfg_files:
                    for name, grammar in row["grammars"].items():
                        (out / "grammars" / f'{row["id"]}.{name}.ebnf').write_text(grammar, encoding="utf-8")
                counts[t.name] += 1
    config = {k: v for k, v in vars(args).items() if k not in {"command", "handler"}}
    config.update(schema_version=SCHEMA_VERSION, grammar_version=GRAMMAR_VERSION, prompt_version=PROMPT_VERSION, instances=args.cases * args.worlds,
                  eligible_templates=[t.name for t in choices],
                  instances_per_template=dict(sorted(counts.items())),
                  distinct_templates=len(counts))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {args.cases * args.worlds} instances: {args.cases} functional cases × {args.worlds} worlds")
    print(f"{len(counts)} distinct templates; {len(choices)} eligible")
    print(f"Dataset: {out / 'instances.jsonl'}")
    print(f"QA only: {out / 'qa.jsonl'}")
