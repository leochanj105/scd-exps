# SCD E0 benchmark: reference

Details behind the [README](../README.md): scores, generator commands, file formats, grammar and
prompt versions, device checks, caching, resuming, verification, run outputs and code layout.

## Scores


`check` scores an answer on four independent criteria:

| Score | Meaning |
|---|---|
| `G` | The answer parses: one expression using only declared variables and functions, binary calls only. |
| `C` | The answer is well typed under the record's typing environment (`null` if `G` fails). |
| `F` | The answer is functionally correct: after mapping each alias to its operation, it equals the reference expression on every input in the domain (or on fixed sampled inputs with `--functional-tests N`). Typing is never consulted. `null` if `G` fails. |
| `CF` | `C` and `F` both hold. |

## Generator commands


Validate the implementation (no model needed):

```bash
python3 scd_benchgen.py self-test
```

List the task templates:

```bash
python3 scd_benchgen.py templates
```

Generate the smoke benchmark (5 functional cases x 2 worlds = 10 records):

```bash
python3 scd_benchgen.py generate \
  --out-dir data/generated/smoke \
  --cases 5 --worlds 2 --types 2 \
  --functional-seed 42 --semantic-seed 1337 \
  --emit-cfg-files
```

On a fresh checkout `data/generated/` does not exist, so this command needs no
extra flags. Generation refuses to overwrite existing output; add `--overwrite` to regenerate.
The same seeds and options always produce byte-identical files. See
`python3 scd_benchgen.py generate --help` for all options.

Validate a generated dataset: every record loads, every reference answer scores
`G=C=F=CF=True`, and exported grammar files match the embedded grammars:

```bash
python3 scripts/validate_dataset.py data/generated/smoke --expect 10
```

Check answers against a real smoke record. In `task_0000_world_000`,
`deadline: A`, `followup: B`, `a: A`, `b: B`; `sub3: (A, A) -> B` and
`sub1: (B, A) -> A` are both subtraction.

```bash
D=data/generated/smoke/instances.jsonl
# Reference answer:                          G, C, F all true
python3 scd_benchgen.py check --dataset $D --id task_0000_world_000 \
  --answer 'sub3(add1(max4(a, b), followup), deadline)'
# Wrong subtraction alias (sub1 expects (B, A)): C false, F true
python3 scd_benchgen.py check --dataset $D --id task_0000_world_000 \
  --answer 'sub1(add1(max4(a, b), followup), deadline)'
# Well-typed but uses the wrong variable:     C true, F false
python3 scd_benchgen.py check --dataset $D --id task_0000_world_000 \
  --answer 'sub3(add1(max4(a, b), followup), a)'
# Operators are not part of the language:     G false
python3 scd_benchgen.py check --dataset $D --id task_0000_world_000 \
  --answer 'deadline - a'
```

The first call prints:

```json
{
  "G": true,
  "C": true,
  "F": true,
  "CF": true,
  "inferred_type": "B",
  "calls": 3,
  "depth": 3
}
```

## Generated files


`generate --out-dir DIR` writes:

| File | Contents |
|---|---|
| `DIR/instances.jsonl` | One full record per line (see below). The source of truth for checking. |
| `DIR/qa.jsonl` | Only `id`, `task_id`, `question` (the prompt) and `answer` (the reference), for feeding a model. |
| `DIR/config.json` | All generation options, plus the eligible templates and the number of instances per template. |
| `DIR/grammars/<id>.<name>.ebnf` | With `--emit-cfg-files` only: copies of the three embedded grammars per record. |

Everything under `data/generated/` is gitignored. A copy of the smoke benchmark's
`qa.jsonl` is tracked in [`examples/`](../examples/README.md); `tests/test_examples.py`
checks that it matches a fresh generation.

Main fields of an `instances.jsonl` record:

| Field | Contents |
|---|---|
| `id`, `task_id`, `world_index` | `task_NNNN_world_MMM`; records with the same `task_id` share the functional task and differ only in typing. |
| `question` | The prompt: task, input domain, typed variables, typed functions. |
| `answer` | The reference expression, i.e. the unique well-typed spelling of the reference. |
| `reference_type` | Type of the reference answer. |
| `grammars` | `base`, `scd` and `functional` grammars (XGrammar/GBNF EBNF; see modes below). |
| `functional_task` | Description, variables, reference expression over raw operations, input domain, test mode. No types. |
| `symbol_catalog` | Variable names and the operation behind each function alias. No types. |
| `typing_environment` | Types, variable types, function signatures. |
| `complexity` | Type, variable and symbol counts; reference call count and depth. |
| `functional_seed`, `catalog_seed`, `semantic_seed` | Seeds that produced this record. |
| `schema_version`, `grammar_version`, `prompt_version` | Record schema (`scd-e0-3`), grammar version (2) and prompt version (2); see [Grammar version](#grammar-version) and [Prompt version](#prompt-version). |

## Experiment modes


`scd_infer.py` decodes the same prompts under three modes (see the [README](../README.md)):

| Mode | Decoding constraint | Guaranteed by construction | Measured |
|---|---|---|---|
| `none` | None (free-form text) | nothing | `G`, `C`, `F` |
| `base` | `grammars.base`: any declared variable, or any declared function applied to two expressions | `G` | `C`, `F` |
| `scd` | `grammars.scd`: one nonterminal per type; a function is allowed only where its argument types match | `G` and `C` | `F` |

The guarantees assume decoding finishes, that is, it is not cut off by a token limit.
Comparing `F` across modes shows whether the type constraint helps or hurts
functional correctness. The `functional` grammar ranges over the raw operation
names (`add`, `sub`, ...) and is used only to validate the reference expression;
it is not an experiment mode.

### Grammar version


Records carry `grammar_version` (current: **2**).

| Version | Whitespace rule | Root |
|---|---|---|
| 1 | `ws ::= [ \t\r\n]*` (unbounded) | `root ::= ws expr ws` |
| 2 | `ws ::= " "?` (at most one space per position) | `root ::= expr` (no leading or trailing whitespace) |

In version 2, every position between tokens (after a function name, after `(`,
around `,`, before `)`) admits at most one space, and nothing else. So once an
expression is complete, the only allowed token is end-of-sequence. Version 1
let constrained decoding append whitespace until the token limit. Both versions
apply the same rule to the base, scd and functional grammars. Nesting depth is
not limited. The checker (`G`) stays whitespace-insensitive, so the grammars
are stricter about whitespace than `G`. `scd_infer.py` and
`scripts/validate_dataset.py` refuse datasets with another grammar version.

### Prompt version


Records carry `prompt_version` (current: **2**). The prompt is the record's
`question`; it is generated by `make_question` in `scd_bench/dataset.py`.

| Version | Contents |
|---|---|
| 1 | Task, domain, typed variables and functions, one closing line of format rules |
| 2 | A rules block first: all listed functions already exist (compose calls, never define functions); exactly one `f(arg, arg)` expression using names declared for the actual task; no explanations, code fences, definitions, infix operators, numeric literals or other text; stop right after the expression. Then one worked example on a separate toy task with its own types (`Red`, `Blue`) and names, between `=== Example ... ===` and `=== End of example ===`. Then the actual task under `=== Actual task ===`, ending with `Answer:`. |

Changing the prompt changes only `question` (and `qa.jsonl`). Tasks, typing
worlds, answers and grammars stay identical for the same seeds. The self-test
checks that the example answer is well typed and computes its stated result,
and that example names never collide with task names.

## Device checks (CUDA)

### CUDA builds of torch

The PyTorch index offers torch 2.14.1 for CUDA 12.6, 13.0 and 13.2: index URLs
`https://download.pytorch.org/whl/cu126`, `.../cu130` and `.../cu132`. Choose a
build whose CUDA version is not newer than the "CUDA Version" that `nvidia-smi`
reports. If the driver is older than CUDA 12.6, update the driver; this
project pins torch 2.14.1, which has no older CUDA builds. The CUDA builds of
torch install Triton. XGrammar uses Triton to apply its token mask on the GPU,
compiling the kernel at first use, which needs a C compiler such as `gcc`.

### Checks before loading weights

`--device cuda` never falls back to the CPU. Before any weights are downloaded
or loaded, `check_device` (also available as `scd_infer.py check-device`) fails
with exit code 3 and a clear message if any of these fail:

- CUDA is available (`torch.cuda.is_available()`);
- `--gpu` names a visible device (indices are relative to `CUDA_VISIBLE_DEVICES`);
- `--dtype bfloat16` is supported natively by the GPU;
- a small matmul in the chosen dtype gives the correct result;
- one XGrammar token mask is applied correctly on the device.

After loading, every weight must be on the requested device in the requested
dtype. Generation time is measured between `torch.cuda.synchronize()` calls
placed immediately before and after `generate()`. Grammar compilation is
timed separately (`compile_seconds`, XGrammar cache disabled).

## Checkpoint caching and downloads

- **No weights in the repository.** `scd_infer.py download` fetches the pinned
  revisions explicitly (`huggingface_hub.snapshot_download`, no model loading).
  `run` and `verify` also download a model that is not cached yet. Only config,
  tokenizer and `*.safetensors` files are fetched, not ONNX or other formats.
- **Cache location.** Weights go into the Hugging Face cache:
  `~/.cache/huggingface/hub`, or `$HF_HOME/hub` if `HF_HOME` is set. This is
  outside the repository.
- **Later runs.** Later runs and resumes reuse the cache. They still contact
  the Hub briefly to check the revision; set `HF_HUB_OFFLINE=1` to skip that
  once all models are cached.
- **What the full GPU sweep downloads on a machine without the cache:** about
  269 MB + 724 MB + 3.4 GB ≈ **4.4 GB**. Nothing else is downloaded during
  runs; packages are installed separately.
- **Stalled downloads.** If a download stalls on the Xet transfer backend, set
  `HF_HUB_DISABLE_XET=1` to download over plain HTTP. This helped on our
  machine.
- **Memory.** The 1.7B model needs about 7 GB of GPU memory in float32, about
  3.5 GB in bfloat16 or float16.

## Resuming


Re-running the same command resumes the run: finished `(id, mode)` pairs are
skipped.

- **When resuming is refused:** the run is refused, with exit code 2 and the
  differing fields listed, if any part of the stored *run identity* differs:
  - **settings:** dataset hash, grammar and prompt versions, records, modes,
    model and resolved revision, device type, dtype, decoding, EOS ids;
  - **code:** SHA-256 of `scd_bench/*.py` and `scd_infer.py`;
  - **dependencies:** Python and package versions;
  - **performance:** CPU model; torch intra-op and inter-op threads;
    `OMP_NUM_THREADS` and `MKL_NUM_THREADS`; float32 matmul precision;
    attention implementation; XGrammar mask backend; on CUDA also the GPU
    model, compute capability, GPU memory, CUDA and cuDNN versions, and TF32
    switches.

  Resuming on another GPU of the same model is allowed, because the GPU index
  is not part of the identity.
- **Metadata:** `config.json` is written once, when the run is created, and is
  never rewritten. It stores the identity and the first session's environment.
- **Session log:** every start or resume is appended to `sessions.jsonl`, with
  the full environment: the performance profile plus host name, platform,
  device string, `CUDA_VISIBLE_DEVICES`, GPU index, free GPU memory, NVIDIA
  driver version and git commit.
- **Interrupted writes:** if a crash left an incomplete last line in
  `results.jsonl`, that line is moved to `results.jsonl.incomplete-<time>` and
  regenerated. A corrupt complete line or a duplicate record stops the run, and
  the file is left unchanged.

Runs created before the performance profile existed (`runs/smoke-g2-p*`) cannot
be resumed by the current code; they are complete.

## What verification checks


For every record, `verify` builds probe answers with known expected outcomes
(`scd_bench/probes.py`) and checks each one three ways:

| Probe | `base` accepts | `scd` accepts | Expected score |
|---|---|---|---|
| reference answer | yes | yes | `G`, `C`, `F` true |
| wrong type (root alias with another signature) | yes | no | `C` false, `F` true |
| wrong function (one operation changed, re-typed) | yes | yes | `C` true, `F` false |
| alternative correct answer (commutative arguments swapped, re-typed) | yes | yes | `CF` true |
| whitespace ok (2: no spaces; one space at every position) | yes | yes | `CF` true |
| whitespace rejected (5: trailing space, leading space, trailing newline, double space, inner newline) | no | no | `CF` true (the checker ignores whitespace) |
| invalid syntax (7 strings: empty, trailing text, explanation, code fence, operator, unknown symbol, trailing comma) | no | no | `G` false |

1. **Full string:** XGrammar accepts the whole string, then accepts EOS and terminates.
2. **Token replay:** the string is tokenized with the model's tokenizer, and each
   token is checked against XGrammar's token mask, as during decoding. After the
   last token, every EOS id must be allowed, and accepting EOS must terminate
   the matcher. The result must agree with the full-string check.
3. **Checker:** `check_completion()` must give the expected scores.

## Run outputs


`runs/<dataset>-g<grammar version>-p<prompt version>/<model>-<device>-<dtype>/` (gitignored) contains:

| File | Contents |
|---|---|
| `config.json` | Run identity (settings, code fingerprint, dependency versions), environment metadata (platform, CPU, torch threads, git commit), creation time and command line. Written once. |
| `sessions.jsonl` | One line per start or resume: time, command line, records already done, any recovered incomplete record |
| `verify-session<N>.json` | Verification report of session `N` |
| `results.jsonl` | One line per `(record, mode)`, appended and flushed as it finishes: generated token ids, `raw_output`, `completion`, `stop_reason`, token counts, compile and generation seconds, `score` (from `check_completion`), whether the completion is fully accepted by each grammar, `error` |
| `summary.csv` | One row per mode (columns explained below) |

`completion` is the decoded output without the terminating EOS token. Nothing
is stripped or repaired, so an explanation after the expression makes `G` false.
`stop_reason` (`eos`, `max_new_tokens` or `other`) is recorded separately from
correctness.

The `summary.csv` columns are:

| Column | Meaning |
|---|---|
| `G` | Fraction of the `n` outputs that parse (`G_count / n`). |
| `C_given_G` | Fraction of the parsing outputs that are well typed (`C_given_G_count / G_count`). |
| `F_given_G` | Fraction of the parsing outputs that are functionally correct (`F_given_G_count / G_count`). |
| `CF` | Overall success: well typed and functionally correct (`CF_count / n`). It does not require matching the reference string. |
| `truncation_rate` | Fraction of outputs cut off by `max_new_tokens` (`truncated_count / n`); `stop_eos` counts outputs that ended with EOS. |
| token columns | Prompt and generated token counts; `tokens_per_second` = generated tokens / generation seconds. |
| timing columns | Grammar compile time (XGrammar cache disabled); generation time mean, median, total. |
| `errors` | Number of generation errors. Errors count as failures. |

## Code layout


`scd_benchgen.py` is the generator entry point; the implementation lives in
`scd_bench/`:

| Module | Contents |
|---|---|
| `lang.py` | Operations, AST, parser, structural helpers |
| `tasks.py` | Task templates, functional tasks, template selection (no typing) |
| `environment.py` | Symbol catalogs, typing environments, typed lifting of the reference |
| `cfg.py` | Grammar generation (with `GRAMMAR_VERSION`) and an independent recognizer used as a test oracle |
| `checking.py` | Functional checking (typing-free), type checking, `G/C/F/CF` scoring |
| `dataset.py` | Prompts, records, loading, validation |
| `export.py` | The `generate` pipeline |
| `selftest.py`, `cli.py`, `seeding.py` | Self-test, CLI, seed derivation |
| `probes.py` | Probe answers with known expected outcomes, for verification |
| `models.py` | Model registry with pinned revisions |
| `runstate.py` | Run identity, resume checks, results file, summaries (standard library only) |
| `inference.py` | Transformers + XGrammar loading, verification, generation (needs `requirements-infer.txt`) |

Other files:

| Path | Contents |
|---|---|
| `scd_infer.py` | Inference entry point (`models`, `download`, `check-device`, `verify`, `run`, `summarize`, `compare`) |
| `scripts/run_gpu_smoke.sh` | GPU sweep: 3 models × 10 records × 3 modes (unverified) |
| `scripts/validate_dataset.py` | Validates a generated dataset without a model |
| `examples/` | Tracked prompt samples |
| `tests/` | Model-free regression tests: run state, device checks, downloads (mocked), examples |
| `docs/reference.md` | This document |
