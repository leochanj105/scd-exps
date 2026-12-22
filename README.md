# SCD E0 benchmark

A synthetic benchmark for **semantically constrained decoding (SCD)**: decoding
that is restricted by a grammar encoding *types*, not only syntax.

Each instance asks a model to write one nested function-call expression, such as
`sub3(add1(max4(a, b), followup), deadline)`, that solves a short arithmetic
task stated in words. Every function symbol is an alias of one integer operation
(`add`, `sub`, `mul`, `min`, `max`) with a **nominal type signature** such as
`(A, B) -> B`. Type labels never change arithmetic; they only restrict which
arguments a symbol accepts. For each operation and each ordered argument-type
pair there is exactly one alias, so every functionally correct expression has
exactly one well-typed spelling.

Each functional task is paired with several independently generated typing
environments ("worlds"). The task (description, reference expression, test
inputs) is generated without any typing data, and the typing environment is
generated from the variable names alone. This keeps functional correctness and
type correctness independent.

Standard library only; Python 3.10+.

## Scores

`check` scores an answer on four independent criteria:

| Score | Meaning |
|---|---|
| `G` | The answer parses: one expression using only declared variables and functions, binary calls only. |
| `C` | The answer is well typed under the record's typing environment (`null` if `G` fails). |
| `F` | The answer is functionally correct: after mapping each alias to its operation, it equals the reference expression on every input in the domain (or on fixed sampled inputs with `--functional-tests N`). Typing is never consulted. `null` if `G` fails. |
| `CF` | `C` and `F` both hold. |

## Commands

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

Generation refuses to overwrite existing output; add `--overwrite` to regenerate.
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

## Output files

`generate --out-dir DIR` writes:

| File | Contents |
|---|---|
| `DIR/instances.jsonl` | One full record per line (see below). The source of truth for checking. |
| `DIR/qa.jsonl` | Only `id`, `task_id`, `question` (the prompt) and `answer` (the reference), for feeding a model. Tracked in git under `data/generated/`; all other generated files are gitignored. |
| `DIR/config.json` | All generation options, plus the eligible templates and the number of instances per template. |
| `DIR/grammars/<id>.<name>.ebnf` | With `--emit-cfg-files` only: copies of the three embedded grammars per record. |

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

## Experiment modes

`scd_infer.py` decodes the same prompts under three modes (see [Inference](#inference)):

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

## Inference

`scd_infer.py` runs a Hugging Face Transformers model with XGrammar constrained
decoding. Defaults: `HuggingFaceTB/SmolLM2-135M-Instruct`, CPU, float32.
Every mode uses the same prompt (the record's `question` as the only user
message, rendered with the model's chat template), batch size 1, greedy
decoding and `max_new_tokens=256`. Constrained modes use XGrammar's Hugging Face
logits processor, with a new processor (fresh matcher state) per generation. The
processor's tokenizer info uses the model's logits width and EOS ids.

### Installation

```bash
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements-infer.txt
```

For CUDA, install a CUDA build of torch instead of the CPU one and pass
`--device cuda` (CUDA is untested so far). Model weights are downloaded on first
use into the Hugging Face cache (`~/.cache/huggingface`, or `$HF_HOME`), outside
the repository.

### Commands

Verify grammars against reference answers with real XGrammar and the model's
tokenizer (no generation):

```bash
.venv/bin/python scd_infer.py verify --dataset data/generated/smoke/instances.jsonl
```

Run all records in all three modes (verification runs first; the run aborts if it fails):

```bash
.venv/bin/python scd_infer.py run \
  --dataset data/generated/smoke/instances.jsonl \
  --run-dir runs/smoke_smollm2-135m_cpu_fp32
```

Rebuild and print the summary from the saved results:

```bash
.venv/bin/python scd_infer.py summarize --run-dir runs/smoke_smollm2-135m_cpu_fp32
```

Useful options: `--model`, `--revision`, `--device cpu|cuda`,
`--dtype float32|float16|bfloat16`, `--modes`, `--max-new-tokens`, `--limit N`,
`--overwrite`. An interrupted run resumes: finished `(id, mode)` pairs are
skipped, but only when the saved settings match.

### What verification checks

For every record, `verify` builds probe answers with known expected outcomes
(`scd_bench/probes.py`) and checks each one three ways:

| Probe | `base` accepts | `scd` accepts | Expected score |
|---|---|---|---|
| reference answer | yes | yes | `G`, `C`, `F` true |
| wrong type (root alias with another signature) | yes | no | `C` false, `F` true |
| wrong function (one operation changed, re-typed) | yes | yes | `C` true, `F` false |
| alternative correct answer (commutative arguments swapped, re-typed) | yes | yes | `CF` true |
| invalid syntax (7 strings: empty, trailing text, explanation, code fence, operator, unknown symbol, trailing comma) | no | no | `G` false |

1. **Full string:** XGrammar accepts the whole string, then accepts EOS and terminates.
2. **Token replay:** the string is tokenized with the model's tokenizer, and each
   token is checked against XGrammar's token mask, as during decoding. After the
   last token, every EOS id must be allowed, and accepting EOS must terminate
   the matcher. The result must agree with the full-string check.
3. **Checker:** `check_completion()` must give the expected scores.

### Run outputs

`runs/<name>/` (gitignored) contains:

| File | Contents |
|---|---|
| `config.json` | Settings (dataset and its SHA-256, model and resolved commit, device, dtype, decoding, EOS ids, vocabulary sizes), environment (Python, package versions, CPU, git commit), command line |
| `verify.json` | Verification report |
| `results.jsonl` | One line per `(record, mode)`, appended as it finishes: generated token ids, `raw_output`, `completion`, `stop_reason`, token counts, compile and generation seconds, `score` (from `check_completion`), whether the completion is fully accepted by each grammar, `error` |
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
| `stop_eos`, `stop_max_new_tokens` | Number of outputs per stop reason. |
| token columns | Prompt and generated token counts. |
| timing columns | Grammar compile time (XGrammar cache disabled) and generation time. |
| `errors` | Number of generation errors. Errors count as failures. |

## Code layout

`scd_benchgen.py` is the command-line entry point; the implementation lives in
`scd_bench/`:

| Module | Contents |
|---|---|
| `lang.py` | Operations, AST, parser, structural helpers |
| `tasks.py` | Task templates, functional tasks, template selection (no typing) |
| `environment.py` | Symbol catalogs, typing environments, typed lifting of the reference |
| `cfg.py` | Grammar generation and an independent recognizer used as a test oracle |
| `checking.py` | Functional checking (typing-free), type checking, `G/C/F/CF` scoring |
| `dataset.py` | Prompts, records, loading, validation |
| `export.py` | The `generate` pipeline |
| `selftest.py`, `cli.py`, `seeding.py` | Self-test, CLI, seed derivation |
| `probes.py` | Probe answers with known expected outcomes, for verification |
| `inference.py` | Transformers + XGrammar loading, verification, generation, summaries (needs `requirements-infer.txt`) |

`scd_infer.py` is the inference entry point; `scripts/validate_dataset.py`
validates a generated dataset without a model.
