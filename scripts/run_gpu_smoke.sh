#!/usr/bin/env bash
# GPU smoke sweep: 3 pinned models x 10 records (5 tasks x 2 worlds) x none/base/scd = 90 outputs.
#
# UNVERIFIED: written and dry-run tested without GPU access; not yet executed on a GPU.
#
# Every model uses the same grammar-v2 / prompt-v2 dataset, prompts, batch size 1,
# greedy decoding, max_new_tokens=256 and dtype. Each model writes to its own resumable
# run directory; re-running the same command resumes. Steps match the README:
# 0 check dependencies and GPU, 1 download models (~4.4 GB on first run), 2 set up
# the benchmark, 3 run every model with and without SCD and collect results.
#
# Usage: scripts/run_gpu_smoke.sh [--gpu N] [--dtype float32|bfloat16|float16]
#                                 [--models "smollm2-135m smollm2-360m smollm2-1.7b"]
#                                 [--python .venv/bin/python] [--out-root DIR] [--dry-run]
set -euo pipefail

GPU=0
DTYPE=float32
MODELS="smollm2-135m smollm2-360m smollm2-1.7b"
PYTHON=.venv/bin/python
DATA=data/generated/smoke
OUT_ROOT=""
DRY_RUN=0
MAX_NEW_TOKENS=256   # fixed for comparability; not an option

usage() { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU=$2; shift 2 ;;
    --dtype) DTYPE=$2; shift 2 ;;
    --models) MODELS=$2; shift 2 ;;
    --python) PYTHON=$2; shift 2 ;;
    --out-root) OUT_ROOT=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done
case "$DTYPE" in float32|bfloat16|float16) ;; *) echo "invalid --dtype $DTYPE" >&2; exit 2 ;; esac
case "$GPU" in ''|*[!0-9]*) echo "invalid --gpu $GPU (non-negative integer)" >&2; exit 2 ;; esac
OUT_ROOT=${OUT_ROOT:-runs/gpu-smoke-g2-p2-$DTYPE}

cd "$(dirname "$0")/.."
run() { echo "+ $*"; if [ "$DRY_RUN" = 0 ]; then "$@"; fi; }

echo "== GPU smoke sweep: gpu=$GPU dtype=$DTYPE models=[$MODELS] out=$OUT_ROOT dry_run=$DRY_RUN"

# Step 0. Dependencies and GPU (fails before any download if CUDA, the GPU index or dtype is unusable).
run "$PYTHON" -c "import torch, transformers, xgrammar; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
run "$PYTHON" scd_infer.py check-device --device cuda --gpu "$GPU" --dtype "$DTYPE"

# Step 1. Download the pinned checkpoints into the Hugging Face cache (skipped if cached).
run "$PYTHON" scd_infer.py download --model $MODELS

# Step 2. Benchmark: generate once (same command as the README), then validate.
if [ ! -f "$DATA/instances.jsonl" ]; then
  run python3 scd_benchgen.py generate --out-dir "$DATA" --cases 5 --worlds 2 --types 2 \
    --functional-seed 42 --semantic-seed 1337 --emit-cfg-files
fi
run python3 scripts/validate_dataset.py "$DATA" --expect 10
run python3 -c "
import json, sys
v = {(r['grammar_version'], r.get('prompt_version')) for r in map(json.loads, open('$DATA/instances.jsonl'))}
sys.exit(0 if v == {(2, 2)} else f'expected grammar v2 / prompt v2, found {sorted(v)}; regenerate with --overwrite')"

# Step 3. Each model in turn: none, base (without SCD) and scd (with SCD); then one combined CSV.
for model in $MODELS; do
  run "$PYTHON" scd_infer.py run --dataset "$DATA/instances.jsonl" --model "$model" \
    --device cuda --gpu "$GPU" --dtype "$DTYPE" --max-new-tokens "$MAX_NEW_TOKENS" \
    --modes none base scd --run-dir "$OUT_ROOT/$model-cuda-$DTYPE"
done
dirs=()
for model in $MODELS; do dirs+=("$OUT_ROOT/$model-cuda-$DTYPE"); done
run python3 scd_infer.py compare "${dirs[@]}" --out "$OUT_ROOT/comparison.csv"
echo "== done: $OUT_ROOT/comparison.csv"
