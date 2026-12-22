# Smoke inference report: grammar v2, model ladder, prompt v2

Date: 2026-12-22. All runs: 10 smoke records (5 tasks x 2 typing worlds,
2 types), modes none/base/scd, CPU (8 torch threads), float32, batch size 1,
greedy decoding, `max_new_tokens=256`, model chat template. **CUDA untested**
(no GPU on this machine). Each run directory is gitignored.

| Run directory | Model | Grammar | Prompt |
|---|---|---|---|
| `runs/smoke_smollm2-135m_cpu_fp32` (old layout) | 135M | v1 | v1 |
| `runs/smoke-g2-p1/smollm2-135m-cpu-float32` | 135M | v2 | v1 |
| `runs/smoke-g2-p1/smollm2-360m-cpu-float32` | 360M | v2 | v1 |
| `runs/smoke-g2-p2/smollm2-135m-cpu-float32` | 135M | v2 | v2 |

Models are pinned in `scd_bench/models.py`:

| Model | Revision |
|---|---|
| SmolLM2-135M-Instruct | `12fd25f7…` |
| SmolLM2-360M-Instruct | `a10cc151…` |
| SmolLM2-1.7B-Instruct | `31b70e2e…` |

The **1.7B model was not run**: by decision, it is kept as an option for a
later GPU run, and its partial download was deleted.

Versions: Python 3.10.12, torch 2.14.1+cpu, transformers 5.20.2, xgrammar 0.2.9.

## What changed

1. **Resume bookkeeping** (`scd_bench/runstate.py`):
   - **Identity check:** `config.json` stores the run identity (settings,
     including the model revision; SHA-256 of `scd_bench/*.py` and
     `scd_infer.py`; Python and package versions). It is written once and never
     rewritten. Resuming with any difference is refused (exit 2, differing
     fields listed).
   - **Session log:** every start or resume is logged in `sessions.jsonl`.
   - **Interrupted writes:** an incomplete last JSONL line is moved to a
     sidecar file and regenerated. A corrupt complete line or a duplicate
     record stops the run, and the file is left unchanged.
   - **Tests:** 14 regression tests in `tests/test_runstate.py` (all pass).
     An end-to-end check with the real runner (results line cut in half,
     resume, then a changed setting) behaved as intended.
2. **Grammar v2 (bounded whitespace):** `ws ::= " "?` and `root ::= expr`, in
   the base, scd and functional grammars. After a complete expression, the only
   allowed token is EOS. Records carry `grammar_version`.
   - **Unchanged:** apart from the grammars and version fields, records are
     identical to before.
   - **Scores:** the 918 baseline candidate scores are identical.
   - **Recognizer:** the standard-library grammar recognizer now models the
     whitespace rule exactly. The self-test adds 540 whitespace rejections.
   - **Verification:** XGrammar verification adds 70 whitespace probes, for
     180 probes in total; all pass. Nesting depth is still unrestricted.
3. **Model ladder:** `--model` takes a registry alias or any Hugging Face id.
   Each model gets its own run directory; `scd_infer.py compare` combines them
   into one table.
4. **Prompt v2:** a rules block (functions already exist: compose, never
   define; exactly one expression; no explanations, fences, definitions, infix
   operators or literals; stop right after the expression), plus one worked
   example on a separate toy task (types `Red`/`Blue`, its own names), clearly
   delimited from the actual task.
   - **Unchanged:** the smoke set was regenerated with the same seeds. Tasks,
     worlds, answers and grammars are byte-identical; only `question` changed.
   - **Inference input:** the runner reads `instances.jsonl`, so it uses the
     new questions.
   - **Prompt length:** mean prompt length grew from 552.6 to 828.6 tokens.

## Results

C|G and F|G are rates among outputs that parse. "Trunc" counts outputs cut off
at 256 tokens. Latency is the mean generation time per output, including
prompt processing.

### 1. Grammar v1 → v2 (135M, prompt v1)

| Mode | G | C given G | F given G | CF | Trunc | Mean tokens |
|---|---|---|---|---|---|---|
| base, grammar v1 | 10/10 | 5/10 | 0/10 | 0/10 | 8/10 | 205.6 |
| base, grammar v2 | 10/10 | 5/10 | 0/10 | 0/10 | **0/10** | **6.6** |
| scd, grammar v1 | 6/10 | 6/6 | 0/6 | 0/10 | 8/10 | 205.6 |
| scd, grammar v2 | 6/10 | 6/6 | 0/6 | 0/10 | **4/10** | 105.6 |

The answers are the same; only the runaway trailing whitespace is gone. The
4 remaining scd truncations are runaway nesting.

### 2. Model size (grammar v2, prompt v1)

| Model | Mode | G | C given G | F given G | CF | Trunc | Mean tokens | Latency (s) |
|---|---|---|---|---|---|---|---|---|
| 135M | none | 0/10 | n/a | n/a | 0/10 | 10/10 | 256.0 | 12.5 |
| 135M | base | 10/10 | 5/10 | 0/10 | 0/10 | 0/10 | 6.6 | 0.6 |
| 135M | scd | 6/10 | 6/6 | 0/6 | 0/10 | 4/10 | 105.6 | 5.4 |
| 360M | none | 1/10 | 0/1 | 0/1 | 0/10 | 0/10 | 9.9 | 2.3 |
| 360M | base | 9/10 | 3/9 | 0/9 | 0/10 | 1/10 | 36.1 | 4.8 |
| 360M | scd | 6/10 | 6/6 | 0/6 | 0/10 | 4/10 | 106.0 | 10.9 |

In `none` mode, the 360M model stops with EOS and sometimes gets the *meaning*
roughly right, but in the wrong syntax. Examples: `abs(x - y) * scaling_factor`
for the weighted-spread task, and `(waste, capacity)`. Neither model produces
a functionally correct answer.

### 3. Prompt v1 → v2 (135M, grammar v2)

| Mode | Prompt | G | C given G | F given G | CF | Trunc | Mean tokens | Latency (s) |
|---|---|---|---|---|---|---|---|---|
| none | v1 | 0/10 | n/a | n/a | 0/10 | 10/10 | 256.0 | 12.5 |
| none | v2 | 0/10 | n/a | n/a | 0/10 | 10/10 | 256.0 | 16.2 |
| base | v1 | 10/10 | 5/10 | 0/10 | 0/10 | 0/10 | 6.6 | 0.6 |
| base | v2 | 6/10 | 4/6 | 0/6 | 0/10 | 4/10 | 106.1 | 7.0 |
| scd | v1 | 6/10 | 6/6 | 0/6 | 0/10 | 4/10 | 105.6 | 5.4 |
| scd | v2 | 5/10 | 5/5 | 0/5 | 0/10 | 5/10 | 130.0 | 8.4 |

**Formatting vs. functional correctness.**

- **Formatting changed, but did not improve in a way that counts.**
  - In `none` mode, prompt v1 produced Python code fences with `def` in 10/10
    outputs; prompt v2 produced 0/10. Instead, all 10 v2 outputs start with
    `===` and copy the prompt's delimiters and task text, so G stays 0/10.
  - In base mode, G fell from 10/10 to 6/10, because 4 outputs now nest calls
    until truncation. With v1 they were short (often a single variable).
- **Functional correctness did not improve:** F given G = 0 and CF = 0 in
  every mode, with both prompts.
- **Interpretation (speculation):** the 135M model cannot use the extra
  instructions, and the worked example mainly encourages it to continue the
  document's structure. With n = 10 and one greedy run, differences of one to
  four cases are not statistically meaningful.

### Worked case: `task_0001_world_000`, 135M, prompt v2

Reference answer: `add2(max2(route_a, route_b), backup)` (type A), which is
`add(max(route_a, route_b), backup)` with raw operations. Full prompt as the
model sees it, after the chat template (828 tokens):

```text
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
Write one expression that solves the actual task below by composing calls to its listed functions.

Rules:
- All listed functions already exist. Call them; never define or implement a function.
- Write exactly one expression of the form function(argument, argument), nested as needed.
  Each argument is a declared variable or another call.
- Use only the variable and function names declared for the actual task.
- All values are integers. Type labels are nominal: they do not change arithmetic.
- Each function takes two arguments whose types must match its signature, in order.
  The final result may have any type.
- Output only the expression: no explanations, code fences, definitions, infix operators
  (such as + - * /), numeric literals, or any other text. Stop immediately after the expression.

=== Example (a separate toy task; its names do not exist in the actual task) ===
Task: Add the weights of the two boxes, then subtract the packaging weight.
Variables (name: type; meaning):
  box_a: Red; weight of box A
  box_b: Blue; weight of box B
  packing: Red; packaging weight
Functions (name: input types -> result type; meaning):
  plus_rb: (Red, Blue) -> Red; addition: first + second
  plus_br: (Blue, Red) -> Blue; addition: first + second
  minus_rr: (Red, Red) -> Blue; subtraction: first - second
  minus_br: (Blue, Red) -> Red; subtraction: first - second
Answer: minus_rr(plus_rb(box_a, box_b), packing)
=== End of example ===

=== Actual task ===
Task: Choose the route with greater capacity, then include the backup capacity.
Each input independently ranges from 0 to 5, inclusive.
Variables (name: type; meaning):
  route_b: B; second route capacity
  route_a: A; first route capacity
  backup: B; backup capacity available only after choosing a route
Functions (name: input types -> result type; meaning):
  add4: (B, A) -> B; addition: first + second
  min3: (A, A) -> A; minimum of the two arguments
  add1: (A, A) -> A; addition: first + second
  sub4: (A, A) -> A; subtraction: first - second
  mul4: (A, A) -> A; multiplication: first * second
  sub3: (B, B) -> B; subtraction: first - second
  add3: (A, B) -> B; addition: first + second
  max1: (B, B) -> A; maximum of the two arguments
  add2: (B, B) -> A; addition: first + second
  sub1: (A, B) -> A; subtraction: first - second
  mul3: (B, B) -> B; multiplication: first * second
  sub2: (B, A) -> B; subtraction: first - second
  max3: (A, A) -> A; maximum of the two arguments
  max4: (B, A) -> B; maximum of the two arguments
  mul1: (B, A) -> B; multiplication: first * second
  min2: (A, B) -> B; minimum of the two arguments
  min1: (B, A) -> A; minimum of the two arguments
  max2: (A, B) -> B; maximum of the two arguments
  mul2: (A, B) -> A; multiplication: first * second
  min4: (B, B) -> B; minimum of the two arguments

Answer:<|im_end|>
<|im_start|>assistant
```

**none:** stop = `max_new_tokens` (256 tokens). G false (`invalid character at offset 0`).
The model repeats the actual task's declarations instead of answering:

```text
=== End of example ===

The task is to choose the route with greater capacity, then include the backup capacity.

Variables (name: type; meaning):
  route_b: B; second route capacity
  route_a: A; first route capacity
  backup: B; backup capacity available only after choosing a route
Functions (name: input types -> result type; meaning):
  add4: (B, A) -> B; addition: first + second
  min3: (A, A) -> A; minimum of the two arguments
  add1: (A, A) -> A; addition: first + second
  sub4: (A, A) -> A; subtraction: first - second
  mul4: (A, A) -> A; multiplication: first * second
  sub3: (B, B) -> B; subtraction: first - second
  add3: (A, B) -> B; addition: first + second
  max1: (B, B) -> A; maximum of the two arguments
  add2: (B, B) -> A; addition: first + second
  sub1: (A, B) -> A; subtraction: first - second
  mul3:
```

**base:** stop = `eos` (17 tokens). G true, C false, F false. Raw output:

```text
min3(add4(route_a, route_b), backup)<|im_end|>
```

This has the reference's shape (an inner binary call on the two routes, then
`backup`), but uses the wrong operations (min/add instead of add/max). It is
also ill-typed: `add4` expects `(B, A)` but gets `(A, B)`.

**scd:** stop = `max_new_tokens` (256 tokens). G false (truncated mid-symbol:
`unknown symbol 'sub'`). Every prefix is well typed, but the expression never
closes:

```text
min3(add1(add2(add3(sub4(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub1(sub
```

## Conclusions and open decisions

- **Too weak, all variants:** the 135M and 360M models solve none of the
  10 instances with any grammar, prompt or mode (CF = 0 throughout).
  Constrained decoding enforces what it promises: every parsing scd output is
  well typed. It does not supply task competence.
- **Runaway nesting is now the main cause of truncation** in constrained
  modes. It got worse with prompt v2. Limiting depth is the next grammar
  decision (left unrestricted, as requested).
- **G is whitespace-insensitive and stricter grammars don't change it:** the
  checker accepts any whitespace, so the bounded-whitespace grammars do not
  change how existing outputs are scored.
- **Possible next steps:** run the 1.7B model on GPU (`--model smollm2-1.7b
  --device cuda`), and consider a depth-limited grammar variant. Whether to
  keep prompt v2 is open: it changed the failure style, not success.
- **Different code fingerprints:** the 135M/360M prompt-v1 runs record an
  earlier code fingerprint than the 135M prompt-v2 run. The changes in between
  (prompt generation, run-directory naming) do not affect how a given dataset
  is decoded or scored.
