#!/usr/bin/env python3
"""Run SCD E0 inference with Transformers + XGrammar.

List registered models (aliases with pinned revisions):
    python3 scd_infer.py models
Download pinned checkpoints into the Hugging Face cache (no model loading):
    python3 scd_infer.py download --model all
Check a device and dtype without loading a model (no downloads):
    python3 scd_infer.py check-device --device cuda --gpu 0 --dtype bfloat16
Verify grammars against reference answers with real XGrammar (no generation):
    python3 scd_infer.py verify --dataset data/generated/smoke/instances.jsonl --model smollm2-135m
Run all records x modes (none, base, scd); verification runs first:
    python3 scd_infer.py run --dataset data/generated/smoke/instances.jsonl --model smollm2-135m
Rebuild one run's summary.csv, or compare several runs:
    python3 scd_infer.py summarize --run-dir runs/smoke-g2-p2/smollm2-135m-cpu-float32
    python3 scd_infer.py compare runs/smoke-g2-p1/*/ runs/smoke-g2-p2/*/

Requires the packages in requirements-infer.txt (summarize/compare/models do not).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from scd_bench import runstate
from scd_bench.cfg import GRAMMAR_VERSION
from scd_bench.models import DEFAULT_MODEL, MODELS, resolve_model


def add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"registry alias ({', '.join(MODELS)}) or a Hugging Face model id")
    p.add_argument("--revision", default=None, help="commit to pin a model id not in the registry")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                   help="cuda never falls back to cpu: it fails before loading weights if unusable")
    p.add_argument("--gpu", type=int, default=0,
                   help="CUDA device index, relative to CUDA_VISIBLE_DEVICES (default 0)")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    versions = {r.get("grammar_version", 1) for r in rows}
    if versions != {GRAMMAR_VERSION}:
        raise SystemExit(f"error: {path} has grammar version(s) {sorted(versions)}, this code emits and "
                         f"verifies version {GRAMMAR_VERSION}; regenerate the dataset")
    return rows


def print_verify(report: dict) -> None:
    print(f"verify: {report['records']} records, probes {report['probes']}, "
          f"compile {report['compile_seconds_total']:.3f}s total")
    for f in report["failures"]:
        print("  FAIL:", f)
    print("verify: PASS" if report["passed"] else f"verify: {len(report['failures'])} failure(s)")


SUMMARY_COLUMNS = ["mode", "n", "errors", "G", "C_given_G", "F_given_G", "CF", "truncation_rate",
                   "generated_tokens_mean", "compile_seconds_mean", "generation_seconds_mean"]


def print_table(rows: list[dict], cols: list[str]) -> None:
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    print("  ".join(c.rjust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r.get(c, "")).rjust(widths[c]) for c in cols))


def cmd_models(_args) -> int:
    for spec in MODELS.values():
        print(f"{spec.alias:14} {spec.params:>5}  {spec.repo_id}  @ {spec.revision}")
    return 0


def cmd_download(args) -> int:
    """Fetch pinned checkpoints into the Hugging Face cache (needs only huggingface_hub)."""
    from scd_bench.models import download
    names = list(MODELS) if args.model == ["all"] else args.model
    for name in names:
        spec = resolve_model(name)
        print(f"{spec.alias}: downloading {spec.repo_id} @ {spec.revision} ...", flush=True)
        print(f"{spec.alias}: cached at {download(spec)}", flush=True)
    return 0


def cmd_check_device(args) -> int:
    """Model-free preflight: validate device and dtype; downloads nothing."""
    from scd_bench import inference as inf
    try:
        info = inf.check_device(inf.device_string(args.device, args.gpu), args.dtype)
    except inf.DeviceError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    print("device check passed:", json.dumps(info))
    return 0


def cmd_verify(args) -> int:
    from scd_bench import inference as inf
    try:
        engine = inf.load_engine(resolve_model(args.model, args.revision),
                                 inf.device_string(args.device, args.gpu), args.dtype)
    except inf.DeviceError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    report = inf.verify_dataset(engine, load_rows(args.dataset))
    print_verify(report)
    return 0 if report["passed"] else 1


def prompt_version(rows: list[dict]) -> int:
    versions = {r.get("prompt_version", 1) for r in rows}
    if len(versions) != 1:
        raise SystemExit(f"error: mixed prompt versions {sorted(versions)} in one dataset")
    return versions.pop()


def default_run_dir(dataset: Path, rows: list[dict], alias: str, device: str, dtype: str) -> Path:
    group = f"{dataset.parent.name}-g{GRAMMAR_VERSION}-p{prompt_version(rows)}"
    return Path("runs") / group / f"{alias}-{device}-{dtype}"


def cmd_run(args) -> int:
    from scd_bench import inference as inf
    from scd_bench.checking import check_completion
    from scd_bench.dataset import load_instance

    rows = load_rows(args.dataset)
    if args.limit:
        rows = rows[:args.limit]
    spec = resolve_model(args.model, args.revision)
    run_dir: Path = args.run_dir or default_run_dir(args.dataset, rows, spec.alias, args.device, args.dtype)
    if args.overwrite and run_dir.exists():
        shutil.rmtree(run_dir)

    try:
        engine = inf.load_engine(spec, inf.device_string(args.device, args.gpu), args.dtype)
    except inf.DeviceError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    gen_cfg = inf.generation_config(engine, args.max_new_tokens)
    identity = {
        "settings": {
            "dataset": str(args.dataset), "dataset_sha256": inf.file_sha256(args.dataset),
            "grammar_version": GRAMMAR_VERSION, "prompt_version": prompt_version(rows), "records": len(rows), "modes": list(args.modes),
            "model_alias": engine.alias, "model": engine.model_id, "model_revision": engine.revision,
            "device": engine.device_type, "dtype": engine.dtype,
            "batch_size": 1, "decoding": "greedy", "max_new_tokens": args.max_new_tokens,
            "prompt": "record question as the only user message, model chat template, add_generation_prompt",
            "eos_token_ids": engine.eos_ids, "logits_vocab_size": engine.vocab_size,
            "tokenizer_len": len(engine.tokenizer), "generation_config": gen_cfg.to_diff_dict(),
        },
        "code": runstate.code_fingerprint(inf.code_files(), inf.ROOT),
        "dependencies": inf.dependency_versions(),
        "performance": inf.performance_profile(engine),
    }
    try:
        previous, session = runstate.open_run(run_dir, identity, inf.session_environment(engine), sys.argv)
    except runstate.RunStateError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"run dir: {run_dir} ({'resumed, ' + str(len(previous)) + ' done' if session['resumed'] else 'new'})")
    if session["recovered_incomplete_record"]:
        print(f"recovered incomplete trailing record: {session['recovered_incomplete_record']}")

    report = inf.verify_dataset(engine, rows)
    # One verification report per session (session 1 = the original start).
    n_session = len((run_dir / runstate.SESSIONS).read_text(encoding="utf-8").splitlines())
    (run_dir / f"verify-session{n_session}.json").write_text(json.dumps(report, indent=2) + "\n",
                                                             encoding="utf-8")
    print_verify(report)
    if not report["passed"]:
        return 1

    done = {(r["id"], r["mode"]) for r in previous}
    timed_compiler = engine.compiler()             # cache disabled: real compile times
    diag_compiler = inf.xgr.GrammarCompiler(engine.tokenizer_info)
    with (run_dir / runstate.RESULTS).open("a", encoding="utf-8") as out:
        for row in rows:
            task, catalog, typing = load_instance(row)
            prompt_ids = inf.render_prompt(engine, row["question"])
            diag = {name: diag_compiler.compile_grammar(row["grammars"][name]) for name in ("base", "scd")}
            for mode in args.modes:
                if (row["id"], mode) in done:
                    continue
                rec = {"id": row["id"], "task_id": row["task_id"], "mode": mode, "model": engine.alias,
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
                runstate.append_result(out, rec)
                s = rec["score"]
                print(f"{row['id']} {mode:4} stop={rec.get('stop_reason')} tokens={rec.get('generated_tokens')} "
                      f"G={s['G']} C={s['C']} F={s['F']} CF={s['CF']} "
                      f"{rec.get('generation_seconds', 0):.1f}s {rec['error'] or ''}", flush=True)
    return cmd_summarize(argparse.Namespace(run_dir=run_dir))


def cmd_summarize(args) -> int:
    results, info = runstate.load_results(args.run_dir / runstate.RESULTS, repair=False)
    if info:
        print(f"note: ignoring incomplete trailing record ({info['incomplete_bytes']} bytes)")
    summary = runstate.summarize(results)
    runstate.write_csv(summary, args.run_dir / runstate.SUMMARY)
    print_table(summary, SUMMARY_COLUMNS)
    return 0


def cmd_compare(args) -> int:
    rows = []
    for run_dir in args.run_dirs:
        config = json.loads((run_dir / runstate.CONFIG).read_text(encoding="utf-8"))
        settings = config["identity"]["settings"]
        results, _ = runstate.load_results(run_dir / runstate.RESULTS, repair=False)
        for r in runstate.summarize(results):
            rows.append({"model": settings["model_alias"], "prompt": settings.get("prompt_version", 1),
                         "revision": settings["model_revision"][:8],
                         "dataset_sha256": settings["dataset_sha256"][:8], **r})
    if not rows:
        print("no results")
        return 1
    cols = ["model", "prompt", "mode", "n", "G", "C_given_G", "F_given_G", "CF", "truncation_rate",
            "generated_tokens_mean", "generation_seconds_mean", "tokens_per_second"]
    print_table(rows, cols)
    if len({r["dataset_sha256"] for r in rows}) > 1:
        print("warning: runs used different datasets")
    if args.out:
        runstate.write_csv(rows, args.out)
        print(f"wrote {args.out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="list registered models").set_defaults(handler=cmd_models)
    dl = sub.add_parser("download", help="fetch pinned checkpoints into the Hugging Face cache")
    dl.add_argument("--model", nargs="+", default=["all"],
                    help=f"aliases or ids (default: all registered: {', '.join(MODELS)})")
    dl.set_defaults(handler=cmd_download)
    d = sub.add_parser("check-device", help="validate device and dtype without loading a model")
    d.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    d.add_argument("--gpu", type=int, default=0)
    d.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    d.set_defaults(handler=cmd_check_device)
    v = sub.add_parser("verify", help="check reference answers and probes with real XGrammar")
    add_model_args(v)
    v.set_defaults(handler=cmd_verify)
    r = sub.add_parser("run", help="verify, then generate and score every record in every mode")
    add_model_args(r)
    r.add_argument("--run-dir", type=Path, default=None,
                   help="default: runs/<dataset dir>-g<grammar version>-p<prompt version>/<model>-<device>-<dtype>")
    r.add_argument("--modes", nargs="+", choices=["none", "base", "scd"], default=["none", "base", "scd"])
    r.add_argument("--max-new-tokens", type=int, default=256)
    r.add_argument("--limit", type=int, default=0, help="only the first N records (0: all)")
    r.add_argument("--overwrite", action="store_true", help="delete the run dir first")
    r.set_defaults(handler=cmd_run)
    s = sub.add_parser("summarize", help="rebuild summary.csv from results.jsonl")
    s.add_argument("--run-dir", required=True, type=Path)
    s.set_defaults(handler=cmd_summarize)
    c = sub.add_parser("compare", help="one table across run directories")
    c.add_argument("run_dirs", nargs="+", type=Path)
    c.add_argument("--out", type=Path, help="also write the table as CSV")
    c.set_defaults(handler=cmd_compare)
    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
