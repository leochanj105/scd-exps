# SCD E0 benchmark

A small synthetic benchmark for **semantically constrained decoding (SCD)**:
decoding restricted by a grammar that encodes *types*, not only syntax.

Each instance asks a model for one nested function-call expression, such as
`sub3(add1(max4(a, b), followup), deadline)`, that solves an arithmetic task
stated in words. Every function is an alias of `add`, `sub`, `mul`, `min` or
`max` with a nominal type signature such as `(A, B) -> B`. An answer is scored
on four criteria:

| Score | Meaning |
|---|---|
| `G` | parses: one expression using only declared names |
| `C` | is well typed |
| `F` | is functionally correct on the whole input domain (types are ignored) |
| `CF` | `C` and `F` both hold; this is overall success |

Each model is run in three decoding modes:

| Mode | Constraint | SCD? |
|---|---|---|
| `none` | no grammar (free text) | without |
| `base` | syntax grammar: any declared function or variable | without |
| `scd` | typed grammar: a function only where its argument types match | **with** |

**Status:** CPU smoke results for the 135M and 360M models are in
[`REPORT_inference_smoke.md`](REPORT_inference_smoke.md). **GPU execution is
unverified.** The GPU path has passed model-free tests and a dry run only.

## Requirements

**To generate and check the benchmark:** Python 3.10 or newer, standard library only.

**To run the experiments on a GPU:**

| Requirement | Details |
|---|---|
| OS | Linux x86_64 |
| GPU | NVIDIA. Memory: about 10 GB for float32 (the 1.7B model's weights alone are 7 GB); about 6 GB for bfloat16 or float16. bfloat16 needs compute capability 8.0 or newer (Ampere or later). |
| NVIDIA driver | Must support CUDA 12.6: `nvidia-smi` shows "CUDA Version: 12.6" or higher |
| Tools | `git`, Python 3.10+ (tested with 3.10.12), [`uv`](https://docs.astral.sh/uv/) (or `pip`), `gcc` (Triton compiles XGrammar's GPU kernel with it) |
| Python packages | `torch==2.14.1` (CUDA 12.6 build), plus [`requirements-infer.txt`](requirements-infer.txt): `transformers==5.20.2`, `xgrammar==0.2.9`, `huggingface-hub==2.8.0`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `numpy==2.2.6` |
| Disk | about 12 GB: 4.4 GB of model weights plus the Python environment with CUDA libraries |
| Network | `huggingface.co` (models), `download.pytorch.org` and `pypi.org` (packages) |

## Running the experiments on a new GPU machine

The experiment is 3 model sizes × 10 instances × 3 modes = **90 outputs**.
Every model uses the same prompts, batch size 1, greedy decoding, a 256-token
limit and one dtype. Run all commands from the repository root.

### Step 0: install dependencies and check the GPU

```bash
git clone git@github.com:leochanj105/scd-exps.git && cd scd-exps
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python -r requirements-infer.txt
.venv/bin/python scd_infer.py check-device --device cuda --gpu 0 --dtype float32
```

The last command must print `device check passed`. It tests CUDA, the GPU
index, the dtype and XGrammar's GPU kernel without loading a model. If it fails,
fix the reported problem first. The experiment never falls back to the CPU.

Without `uv`, use `python3 -m venv .venv` and `.venv/bin/pip install` with the
same arguments. If the driver reports a CUDA version older than 12.6, see
[`docs/reference.md`](docs/reference.md#device-checks-cuda).

### Step 1: download the models

```bash
.venv/bin/python scd_infer.py download --model all
```

This fetches the three pinned checkpoints into the Hugging Face cache,
`~/.cache/huggingface/hub`; set `HF_HOME` to change it. Nothing is stored in
the repository.

| Model | Checkpoint | Revision | Size |
|---|---|---|---|
| `smollm2-135m` | `HuggingFaceTB/SmolLM2-135M-Instruct` | `12fd25f7…` | 269 MB |
| `smollm2-360m` | `HuggingFaceTB/SmolLM2-360M-Instruct` | `a10cc151…` | 724 MB |
| `smollm2-1.7b` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `31b70e2e…` | 3.4 GB |

If the download stalls, run it again with `HF_HUB_DISABLE_XET=1` in front of
the command. Already-downloaded models are skipped.

### Step 2: set up the benchmark

```bash
python3 scd_benchgen.py generate \
  --out-dir data/generated/smoke \
  --cases 5 --worlds 2 --types 2 \
  --functional-seed 42 --semantic-seed 1337 \
  --emit-cfg-files
python3 scripts/validate_dataset.py data/generated/smoke --expect 10
```

This creates 10 instances (5 tasks × 2 typing worlds); the validator must print
`PASS`. The same seeds always produce identical files: the prompts must match
[`examples/smoke/qa.jsonl`](examples/smoke/qa.jsonl).

### Step 3: run every model size with and without SCD, and collect results

Run everything with one command:

```bash
scripts/run_gpu_smoke.sh --gpu 0 --dtype float32
```

For each model in turn (135M, 360M, 1.7B), the script runs `none`, `base`
(both without SCD) and `scd` (with SCD) on all 10 instances. Before generating,
each run checks the grammars against the reference answers. At the end, it
writes the combined table to **`runs/gpu-smoke-g2-p2-float32/comparison.csv`**.
The script repeats steps 0–2 as checks; already-completed steps are skipped.

The same experiment, command by command:

```bash
for m in smollm2-135m smollm2-360m smollm2-1.7b; do
  .venv/bin/python scd_infer.py run --dataset data/generated/smoke/instances.jsonl \
    --model $m --device cuda --gpu 0 --dtype float32 --modes none base scd \
    --run-dir runs/gpu-smoke-g2-p2-float32/$m-cuda-float32
done
python3 scd_infer.py compare runs/gpu-smoke-g2-p2-float32/*/ \
  --out runs/gpu-smoke-g2-p2-float32/comparison.csv
```

- **Resume after an interruption:** re-run the same command. Finished outputs
  are skipped. A resume is refused if the code, packages, hardware, thread
  settings or run settings changed.
- **Results:** `comparison.csv` has one row per model and mode:
  - `G`, `C_given_G`, `F_given_G` and `CF`, with their counts;
  - `truncation_rate`, the fraction of outputs cut off at 256 tokens;
  - `errors`;
  - token counts;
  - `compile_seconds_mean` (grammar compilation);
  - `generation_seconds_mean` and `_median` (latency).

  Raw outputs are in each model's `results.jsonl`. The `runs/` folder is
  gitignored, so to share results, send the `runs/gpu-smoke-g2-p2-<dtype>/` folder.
- **Other dtype:** use `--dtype bfloat16` or `--dtype float16`. Results go to a
  separate folder. Never mix dtypes within one comparison.

## Other uses

```bash
python3 scd_benchgen.py self-test                  # generator self-test (no model)
python3 -m unittest discover -s tests              # model-free tests (device tests need .venv/bin/python)
python3 scd_benchgen.py check --dataset data/generated/smoke/instances.jsonl \
  --id task_0000_world_000 --answer 'sub3(add1(max4(a, b), followup), deadline)'
.venv/bin/python scd_infer.py run --dataset data/generated/smoke/instances.jsonl --model smollm2-135m  # CPU
```

For CPU-only use, install torch from `https://download.pytorch.org/whl/cpu`
instead of `cu126` in step 0.

## More information

| Document | Contents |
|---|---|
| [`docs/reference.md`](docs/reference.md) | Scores, generator commands, record fields, grammar and prompt versions, device checks, caching, resume rules, verification, run outputs, code layout |
| [`REPORT_inference_smoke.md`](REPORT_inference_smoke.md) | CPU smoke results and analysis |
| [`examples/README.md`](examples/README.md) | Tracked prompt samples |
