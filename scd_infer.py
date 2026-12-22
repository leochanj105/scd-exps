#!/usr/bin/env python3
"""Run SCD E0 inference with Transformers + XGrammar.

Verify grammars against reference answers with real XGrammar (no generation):
    python3 scd_infer.py verify --dataset data/generated/smoke/instances.jsonl
Run all records x modes (none, base, scd); verification runs first:
    python3 scd_infer.py run --dataset data/generated/smoke/instances.jsonl --run-dir runs/smoke_cpu
Rebuild summary.csv from results.jsonl:
    python3 scd_infer.py summarize --run-dir runs/smoke_cpu

Requires the packages in requirements-infer.txt.
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path


def add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--revision", default=None, help="model commit/branch/tag (default: main)")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def print_verify(report: dict) -> None:
    print(f"verify: {report['records']} records, probes {report['probes']}, "
          f"compile {report['compile_seconds_total']:.3f}s total")
    for f in report["failures"]:
        print("  FAIL:", f)
    print("verify: PASS" if report["passed"] else f"verify: {len(report['failures'])} failure(s)")


def print_summary(rows: list[dict]) -> None:
    cols = ["mode", "n", "errors", "G", "C_given_G", "F_given_G", "CF", "stop_eos",
            "stop_max_new_tokens", "generated_tokens_mean", "compile_seconds_mean",
            "generation_seconds_mean"]
    print(" ".join(f"{c:>12}" for c in cols))
    for r in rows:
        print(" ".join(f"{str(r[c]):>12}" for c in cols))


def cmd_verify(args) -> int:
    from scd_bench import inference as inf
    engine = inf.load_engine(args.model, args.revision, args.device, args.dtype)
    report = inf.verify_dataset(engine, load_rows(args.dataset))
    print_verify(report)
    return 0 if report["passed"] else 1


def cmd_run(args) -> int:
    from scd_bench import inference as inf
    from scd_bench.checking import check_completion
    from scd_bench.dataset import load_instance

    rows = load_rows(args.dataset)
    if args.limit:
        rows = rows[:args.limit]
    run_dir: Path = args.run_dir
    if args.overwrite and run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    engine = inf.load_engine(args.model, args.revision, args.device, args.dtype)
    gen_cfg = inf.generation_config(engine, args.max_new_tokens)
    settings = {
        "dataset": str(args.dataset), "dataset_sha256": inf.file_sha256(args.dataset),
        "records": len(rows), "modes": list(args.modes),
        "model": engine.model_id, "model_revision": engine.revision,
        "device": engine.device, "dtype": engine.dtype,
        "batch_size": 1, "decoding": "greedy", "max_new_tokens": args.max_new_tokens,
        "prompt": "record question as the only user message, model chat template, add_generation_prompt",
        "eos_token_ids": engine.eos_ids, "logits_vocab_size": engine.vocab_size,
        "tokenizer_len": len(engine.tokenizer),
        "generation_config": gen_cfg.to_diff_dict(),
    }
    config_path = run_dir / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))["settings"]
        if previous != settings:
            print("error: run dir holds results with different settings; use --overwrite or a new "
                  "--run-dir", file=sys.stderr)
            return 2
    config = {"settings": settings, "environment": inf.environment_info(engine),
              "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
              "argv": sys.argv}
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    report = inf.verify_dataset(engine, rows)
    (run_dir / "verify.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print_verify(report)
    if not report["passed"]:
        return 1

    results_path = run_dir / "results.jsonl"
    done = {(r["id"], r["mode"]) for r in inf.read_jsonl(results_path)}
    timed_compiler = engine.compiler()             # cache disabled: real compile times
    diag_compiler = inf.xgr.GrammarCompiler(engine.tokenizer_info)
    with results_path.open("a", encoding="utf-8") as out:
        for row in rows:
            task, catalog, typing = load_instance(row)
            prompt_ids = inf.render_prompt(engine, row["question"])
            diag = {name: diag_compiler.compile_grammar(row["grammars"][name]) for name in ("base", "scd")}
            for mode in args.modes:
                if (row["id"], mode) in done:
                    continue
                rec = {"id": row["id"], "task_id": row["task_id"], "mode": mode,
                       "prompt_tokens": len(prompt_ids), "compile_seconds": None, "error": None}
                try:
                    compiled = None
                    grammar = inf.GRAMMAR_FOR_MODE[mode]
                    if grammar is not None:
                        t0 = inf.time.perf_counter()
                        compiled = timed_compiler.compile_grammar(row["grammars"][grammar])
                        rec["compile_seconds"] = inf.time.perf_counter() - t0
                    rec.update(inf.generate_one(engine, prompt_ids, gen_cfg, compiled))
                    rec["score"] = check_completion(rec["completion"], task, catalog, typing)
                    rec["completion_in_base"] = inf.full_accept(diag["base"], rec["completion"], engine.eos_ids[0])
                    rec["completion_in_scd"] = inf.full_accept(diag["scd"], rec["completion"], engine.eos_ids[0])
                except Exception as e:  # recorded, counted as a failure
                    rec["error"] = f"{type(e).__name__}: {e}"
                    rec["score"] = {"G": False, "C": None, "F": None, "CF": False}
                rec["reference_answer"] = row["answer"]
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                s = rec["score"]
                print(f"{row['id']} {mode:4} stop={rec.get('stop_reason')} tokens={rec.get('generated_tokens')} "
                      f"G={s['G']} C={s['C']} F={s['F']} CF={s['CF']} "
                      f"{rec.get('generation_seconds', 0):.1f}s {rec['error'] or ''}", flush=True)
    summary = inf.write_summary(inf.read_jsonl(results_path), run_dir / "summary.csv")
    print_summary(summary)
    return 0


def cmd_summarize(args) -> int:
    from scd_bench import inference as inf
    summary = inf.write_summary(inf.read_jsonl(args.run_dir / "results.jsonl"),
                                args.run_dir / "summary.csv")
    print_summary(summary)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("verify", help="check reference answers and probes with real XGrammar")
    add_model_args(v)
    v.set_defaults(handler=cmd_verify)
    r = sub.add_parser("run", help="verify, then generate and score every record in every mode")
    add_model_args(r)
    r.add_argument("--run-dir", required=True, type=Path)
    r.add_argument("--modes", nargs="+", choices=["none", "base", "scd"], default=["none", "base", "scd"])
    r.add_argument("--max-new-tokens", type=int, default=256)
    r.add_argument("--limit", type=int, default=0, help="only the first N records (0: all)")
    r.add_argument("--overwrite", action="store_true", help="delete the run dir first")
    r.set_defaults(handler=cmd_run)
    s = sub.add_parser("summarize", help="rebuild summary.csv from results.jsonl")
    s.add_argument("--run-dir", required=True, type=Path)
    s.set_defaults(handler=cmd_summarize)
    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
