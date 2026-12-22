"""Minimal Transformers + XGrammar inference runner.

Modes: none (unconstrained), base (grammars.base), scd (grammars.scd).
All modes use the same prompt (the record's question in the model's chat
template), batch size 1, greedy decoding, and the same max_new_tokens.

Requires torch, transformers, xgrammar (see requirements-infer.txt); those are
imported only by this module, so the generator stays standard-library only.
"""
from __future__ import annotations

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
from xgrammar.contrib.hf import LogitsProcessor

from .checking import check_completion
from .dataset import load_instance
from .models import ModelSpec
from .models import download as download_model
from .probes import make_probes
from .runstate import MODES  # noqa: F401  (re-exported)
GRAMMAR_FOR_MODE = {"none": None, "base": "base", "scd": "scd"}
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


# ---------- Model, tokenizer, grammar engine ----------

class DeviceError(RuntimeError):
    """The requested device or dtype cannot be used. Never followed by a CPU fallback."""


def device_string(device: str, gpu: int) -> str:
    """'cpu' or 'cuda:<gpu>'. The GPU index is relative to CUDA_VISIBLE_DEVICES."""
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        if gpu < 0:
            raise DeviceError(f"--gpu must be >= 0, got {gpu}")
        return f"cuda:{gpu}"
    raise DeviceError(f"unknown device {device!r}")


def check_device(device: str, dtype: str) -> dict:
    """Validate the device and dtype before any weights are downloaded or loaded.

    Checks CUDA availability and the GPU index, native bfloat16 support, a
    small matmul in the requested dtype, and one XGrammar token-mask
    application on the device (Triton kernel on CUDA). Raises DeviceError.
    """
    if dtype not in DTYPES:
        raise DeviceError(f"unsupported dtype {dtype!r}; choose one of {sorted(DTYPES)}")
    info: dict = {"device": device, "dtype": dtype}
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise DeviceError(
                f"CUDA requested but torch.cuda.is_available() is False (torch {torch.__version__}, "
                f"built for CUDA {torch.version.cuda}). Install a CUDA build of torch and check the "
                "NVIDIA driver; not falling back to CPU.")
        index = int(device.split(":", 1)[1]) if ":" in device else 0
        count = torch.cuda.device_count()
        if index >= count:
            raise DeviceError(f"GPU index {index} requested but only {count} visible "
                              f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
        if dtype == "bfloat16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise DeviceError(f"{torch.cuda.get_device_name(index)} has no native bfloat16 support; "
                              "use --dtype float16 or float32")
        info.update(gpu_name=torch.cuda.get_device_name(index))
    try:
        a = torch.ones(16, 16, dtype=DTYPES[dtype], device=device)
        ok = float((a @ a).sum()) == 16 * 16 * 16
        # Logits reach the grammar processor as float32 (transformers upcasts them).
        logits = torch.zeros(1, 64, dtype=torch.float32, device=device)
        bitmask = xgr.allocate_token_bitmask(1, 64)
        bitmask[0, 0] = 1           # allow token 0 only (bit set = allowed)
        bitmask[0, 1] = 0
        xgr.apply_token_bitmask_inplace(logits, bitmask.to(device))
        masked = logits[0].tolist()
        ok = ok and masked[0] == 0.0 and all(x == float("-inf") for x in masked[1:])
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
    except Exception as e:  # noqa: BLE001
        raise DeviceError(f"{dtype} computation or XGrammar masking failed on {device}: "
                          f"{type(e).__name__}: {e}") from e
    if not ok:
        raise DeviceError(f"{dtype} computation or XGrammar masking gave wrong results on {device}")
    return info


@dataclasses.dataclass
class Engine:
    alias: str
    model_id: str
    revision: str          # resolved commit hash
    device: str            # "cpu" or "cuda:<index>"
    dtype: str
    model: transformers.PreTrainedModel
    tokenizer: transformers.PreTrainedTokenizerBase
    eos_ids: list[int]
    vocab_size: int        # width of the model's logits
    tokenizer_info: xgr.TokenizerInfo

    @property
    def device_type(self) -> str:
        return self.device.split(":", 1)[0]

    def synchronize(self) -> None:
        if self.device_type == "cuda":
            torch.cuda.synchronize(self.device)

    def compiler(self) -> xgr.GrammarCompiler:
        # Cache disabled so that every recorded compile time is a real compile.
        return xgr.GrammarCompiler(self.tokenizer_info, cache_enabled=False)


def load_engine(spec: ModelSpec, device: str, dtype: str) -> Engine:
    """device: "cpu" or "cuda:<index>" (see device_string). Validates before downloading."""
    check_device(device, dtype)
    path = download_model(spec)
    resolved = path.name  # snapshots/<commit hash>
    tokenizer = transformers.AutoTokenizer.from_pretrained(path)
    model = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=DTYPES[dtype]).to(device).eval()
    placement = {(str(p.device), p.dtype) for p in model.parameters()}
    if placement != {(str(torch.device(device)), DTYPES[dtype])}:
        raise DeviceError(f"model weights are on {sorted(map(str, placement))}, expected {device} {dtype}")
    vocab_size = model.get_output_embeddings().weight.shape[0]
    if vocab_size != model.config.vocab_size or len(tokenizer) > vocab_size:
        raise RuntimeError(f"vocabulary mismatch: logits {vocab_size}, config {model.config.vocab_size}, "
                           f"tokenizer {len(tokenizer)}")
    eos = model.generation_config.eos_token_id
    eos_ids = sorted(set([eos] if isinstance(eos, int) else list(eos or [])) | {tokenizer.eos_token_id})
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size, stop_token_ids=eos_ids)
    if sorted(info.stop_token_ids) != eos_ids or info.vocab_size != vocab_size:
        raise RuntimeError("XGrammar tokenizer info does not match model EOS ids / vocabulary size")
    return Engine(spec.alias, spec.repo_id, resolved, device, dtype, model, tokenizer, eos_ids, vocab_size, info)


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
    # Generation time only (grammar compilation is timed separately by the caller).
    # On CUDA, synchronize so queued kernels are not counted before or missed after.
    engine.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = engine.model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                    generation_config=gen_cfg, logits_processor=processors)
    engine.synchronize()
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


# ---------- Run identity and environment ----------

PACKAGES = ("torch", "transformers", "tokenizers", "xgrammar", "huggingface_hub", "numpy", "safetensors")
ROOT = Path(__file__).resolve().parents[1]


def dependency_versions() -> dict:
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return {"python": sys.version.split()[0], "versions": versions}


def code_files() -> list[Path]:
    """Source files whose changes invalidate a run: the package and the runner."""
    return sorted((ROOT / "scd_bench").glob("*.py")) + [ROOT / "scd_infer.py"]


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def performance_profile(engine: Engine) -> dict:
    """Settings that change speed; compared on resume (part of the run identity)."""
    profile = {
        "device_type": engine.device_type, "cpu_model": _cpu_model(),
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "attn_implementation": getattr(engine.model.config, "_attn_implementation", None),
        "xgrammar_mask_backend": "triton" if engine.device_type == "cuda" else "cpu",
    }
    if engine.device_type == "cuda":
        props = torch.cuda.get_device_properties(engine.device)
        profile.update(
            gpu_name=props.name, compute_capability=f"{props.major}.{props.minor}",
            gpu_memory_total_gb=round(props.total_memory / 2**30, 1),
            cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
            allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
            allow_tf32_cudnn=torch.backends.cudnn.allow_tf32)
    return profile


def _nvidia_driver() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def session_environment(engine: Engine) -> dict:
    """Recorded for every session (not compared): profile plus host details."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                                    text=True).stdout.strip())
    except OSError:
        commit, dirty = None, None
    env = {
        "hostname": platform.node(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "device": engine.device, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "git_commit": commit, "git_dirty": dirty, "performance": performance_profile(engine),
    }
    if engine.device_type == "cuda":
        free, total = torch.cuda.mem_get_info(engine.device)
        env.update(gpu_index=int(engine.device.split(":")[1]), gpu_memory_free_gb=round(free / 2**30, 1),
                   nvidia_driver=_nvidia_driver())
    return env


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
