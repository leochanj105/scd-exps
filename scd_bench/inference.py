"""Minimal Transformers + XGrammar inference runner.

Modes: none (unconstrained), base (grammars.base), scd (grammars.scd).
All modes use the same prompt (the record's question in the model's chat
template), batch size 1, greedy decoding, and the same max_new_tokens.

Requires torch, transformers, xgrammar (see requirements-infer.txt); those are
imported only by this module, so the generator stays standard-library only.
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers
import xgrammar as xgr
from huggingface_hub import snapshot_download
from xgrammar.contrib.hf import LogitsProcessor

from .checking import check_completion
from .dataset import load_instance
from .probes import make_probes

MODES = ("none", "base", "scd")
GRAMMAR_FOR_MODE = {"none": None, "base": "base", "scd": "scd"}
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


# ---------- Model, tokenizer, grammar engine ----------

@dataclasses.dataclass
class Engine:
    model_id: str
    revision: str          # resolved commit hash
    device: str
    dtype: str
    model: transformers.PreTrainedModel
    tokenizer: transformers.PreTrainedTokenizerBase
    eos_ids: list[int]
    vocab_size: int        # width of the model's logits
    tokenizer_info: xgr.TokenizerInfo

    def compiler(self) -> xgr.GrammarCompiler:
        # Cache disabled so that every recorded compile time is a real compile.
        return xgr.GrammarCompiler(self.tokenizer_info, cache_enabled=False)


def load_engine(model_id: str, revision: str | None, device: str, dtype: str) -> Engine:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    path = Path(snapshot_download(model_id, revision=revision))
    resolved = path.name  # snapshots/<commit hash>
    tokenizer = transformers.AutoTokenizer.from_pretrained(path)
    model = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=DTYPES[dtype]).to(device).eval()
    vocab_size = model.get_output_embeddings().weight.shape[0]
    if vocab_size != model.config.vocab_size or len(tokenizer) > vocab_size:
        raise RuntimeError(f"vocabulary mismatch: logits {vocab_size}, config {model.config.vocab_size}, "
                           f"tokenizer {len(tokenizer)}")
    eos = model.generation_config.eos_token_id
    eos_ids = sorted(set([eos] if isinstance(eos, int) else list(eos or [])) | {tokenizer.eos_token_id})
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size, stop_token_ids=eos_ids)
    if sorted(info.stop_token_ids) != eos_ids or info.vocab_size != vocab_size:
        raise RuntimeError("XGrammar tokenizer info does not match model EOS ids / vocabulary size")
    return Engine(model_id, resolved, device, dtype, model, tokenizer, eos_ids, vocab_size, info)


def render_prompt(engine: Engine, question: str) -> list[int]:
    messages = [{"role": "user", "content": question}]
    ids = engine.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                               return_dict=False)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return list(ids)


def generation_config(engine: Engine, max_new_tokens: int) -> transformers.GenerationConfig:
    return transformers.GenerationConfig(
        max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
        eos_token_id=engine.eos_ids, pad_token_id=engine.tokenizer.pad_token_id or engine.eos_ids[0],
        bos_token_id=engine.tokenizer.bos_token_id)


# ---------- Grammar checks with real XGrammar ----------

def full_accept(compiled: xgr.CompiledGrammar, text: str, eos_id: int) -> bool:
    """Whole string is in the language: accepted, then EOS accepted and terminated."""
    m = xgr.GrammarMatcher(compiled)
    return m.accept_string(text) and m.accept_token(eos_id) and m.is_terminated()


def _allowed(bitmask: torch.Tensor, token: int) -> bool:
    return bool((int(bitmask[0, token >> 5]) >> (token & 31)) & 1)


def replay_tokens(compiled: xgr.CompiledGrammar, tokens: list[int], eos_ids: list[int],
                  vocab_size: int) -> dict:
    """Replay tokens through token masks, as constrained decoding would see them.

    Returns the first rejected step (or None), whether every EOS id is allowed
    after the last token, and whether accepting EOS terminates the matcher.
    """
    m = xgr.GrammarMatcher(compiled)
    bitmask = xgr.allocate_token_bitmask(1, vocab_size)
    for step, token in enumerate(tokens):
        m.fill_next_token_bitmask(bitmask)
        if not _allowed(bitmask, token) or not m.accept_token(token):
            return {"rejected_at": step, "eos_allowed": False, "terminated": False}
    m.fill_next_token_bitmask(bitmask)
    eos_allowed = all(_allowed(bitmask, e) for e in eos_ids)
    terminated = eos_allowed and m.accept_token(eos_ids[0]) and m.is_terminated()
    return {"rejected_at": None, "eos_allowed": eos_allowed, "terminated": terminated}


def verify_dataset(engine: Engine, rows: list[dict]) -> dict:
    """Check every record's probes with real XGrammar and the selected tokenizer."""
    compiler = engine.compiler()
    eos = engine.eos_ids[0]
    failures: list[str] = []
    counts: dict[str, int] = {}
    compile_s = 0.0
    for row in rows:
        task, catalog, typing = load_instance(row)
        compiled = {}
        for name in ("base", "scd"):
            t0 = time.perf_counter()
            compiled[name] = compiler.compile_grammar(row["grammars"][name])
            compile_s += time.perf_counter() - t0
        for probe in make_probes(row):
            counts[probe.kind] = counts.get(probe.kind, 0) + 1
            tag = f"{row['id']} {probe.kind} {probe.text!r}"
            score = check_completion(probe.text, task, catalog, typing)
            if any(score.get(k) != v for k, v in probe.expected.items()):
                failures.append(f"{tag}: checker gave {score}, expected {probe.expected}")
            tokens = engine.tokenizer(probe.text, add_special_tokens=False)["input_ids"]
            if engine.tokenizer.decode(tokens) != probe.text:
                failures.append(f"{tag}: tokenizer round trip changed the text")
            for name, expect in (("base", probe.base_accepts), ("scd", probe.scd_accepts)):
                got = full_accept(compiled[name], probe.text, eos)
                if got != expect:
                    failures.append(f"{tag}: {name} full-string acceptance {got}, expected {expect}")
                replay = replay_tokens(compiled[name], tokens, engine.eos_ids, engine.vocab_size)
                # Token-level and string-level acceptance must agree.
                if replay["terminated"] != expect:
                    failures.append(f"{tag}: {name} token replay {replay}, expected accept={expect}")
    return {"records": len(rows), "probes": counts, "compile_seconds_total": compile_s,
            "failures": failures, "passed": not failures}


# ---------- Generation ----------

def generate_one(engine: Engine, prompt_ids: list[int], gen_cfg: transformers.GenerationConfig,
                 compiled: xgr.CompiledGrammar | None) -> dict:
    input_ids = torch.tensor([prompt_ids], device=engine.device)
    processors = transformers.LogitsProcessorList()
    if compiled is not None:
        processors.append(LogitsProcessor(compiled))  # fresh matcher state per generation
    t0 = time.perf_counter()
    with torch.no_grad():
        out = engine.model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                    generation_config=gen_cfg, logits_processor=processors)
    seconds = time.perf_counter() - t0
    generated = out[0, len(prompt_ids):].tolist()
    if generated and generated[-1] in engine.eos_ids:
        stop, body = "eos", generated[:-1]
    elif len(generated) >= gen_cfg.max_new_tokens:
        stop, body = "max_new_tokens", generated
    else:
        stop, body = "other", generated
    return {
        "generated_token_ids": generated,
        "raw_output": engine.tokenizer.decode(generated, skip_special_tokens=False),
        # Completion = everything before the terminating EOS, special tokens kept, nothing stripped.
        "completion": engine.tokenizer.decode(body, skip_special_tokens=False),
        "stop_reason": stop,
        "generated_tokens": len(generated),
        "generation_seconds": seconds,
    }


# ---------- Run bookkeeping ----------

def environment_info(engine: Engine | None = None) -> dict:
    versions = {}
    for pkg in ("torch", "transformers", "tokenizers", "xgrammar", "huggingface_hub", "numpy",
                "safetensors"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    try:
        root = Path(__file__).resolve().parents[1]
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                                    text=True).stdout.strip())
    except OSError:
        commit, dirty = None, None
    info = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available(),
        "versions": versions, "git_commit": commit, "git_dirty": dirty,
    }
    if engine is not None and engine.device == "cuda":
        info["cuda_device"] = torch.cuda.get_device_name()
    return info


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(results: list[dict]) -> list[dict]:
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
        comp = [r["compile_seconds"] for r in rs if r.get("compile_seconds") is not None]
        rows.append({
            "mode": mode, "n": n, "errors": sum(1 for r in rs if r.get("error")),
            "G_count": len(g), "G": round(len(g) / n, 4),
            "C_given_G_count": n_c, "C_given_G": round(n_c / len(g), 4) if g else "",
            "F_given_G_count": n_f, "F_given_G": round(n_f / len(g), 4) if g else "",
            "CF_count": n_cf, "CF": round(n_cf / n, 4),
            "stop_eos": sum(1 for r in rs if r.get("stop_reason") == "eos"),
            "stop_max_new_tokens": sum(1 for r in rs if r.get("stop_reason") == "max_new_tokens"),
            "prompt_tokens_mean": round(sum(r.get("prompt_tokens", 0) for r in rs) / n, 1),
            "generated_tokens_mean": round(sum(r.get("generated_tokens", 0) for r in rs) / n, 1),
            "generated_tokens_total": sum(r.get("generated_tokens", 0) for r in rs),
            "compile_seconds_mean": round(sum(comp) / len(comp), 6) if comp else "",
            "generation_seconds_mean": round(sum(r.get("generation_seconds", 0) for r in rs) / n, 3),
            "generation_seconds_total": round(sum(r.get("generation_seconds", 0) for r in rs), 2),
        })
    return rows


def write_summary(results: list[dict], path: Path) -> list[dict]:
    rows = summarize(results)
    if rows:
        with path.open("w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
