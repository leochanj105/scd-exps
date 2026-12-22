# Smoke inference report: SmolLM2-135M-Instruct, CPU float32

Date: 2026-12-22. Run directory: `runs/smoke_smollm2-135m_cpu_fp32/` (gitignored).

## Setup

| Item | Value |
|---|---|
| Dataset | `data/generated/smoke/instances.jsonl` (10 records = 5 tasks x 2 worlds, 2 types) |
| Model | `HuggingFaceTB/SmolLM2-135M-Instruct`, commit `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| Device, dtype | CPU (8 torch threads), float32. **CUDA untested**: this machine has no GPU. |
| Decoding | Same for all modes: question as the only user message, model chat template, batch size 1, greedy, `max_new_tokens=256` |
| Constraint | XGrammar HF logits processor, a new one per generation; logits width 49152 = tokenizer size = config vocab; EOS id `[2]` (`<|im_end|>`) in both XGrammar and `generate` |
| Versions | Python 3.10.12, torch 2.14.1+cpu, transformers 5.20.2, xgrammar 0.2.9, tokenizers 0.23.3, huggingface-hub 2.8.0 |

Note: the SmolLM2 chat template adds its default system prompt ("You are a
helpful AI assistant named SmolLM...") when no system message is given. The
mean prompt length is 552.6 tokens.

## Pre-inference verification: PASS

Real XGrammar with the SmolLM2 tokenizer checked 110 probes (10 records x 11).
Each probe was checked for full-string acceptance, token-mask replay (including
EOS acceptance and termination) and `check_completion()` scores.

| Probe | Count | base | scd | Scores |
|---|---|---|---|---|
| reference answer | 10 | accept | accept | G, C, F true |
| wrong type | 10 | accept | reject | C false, F true |
| wrong function | 10 | accept | accept | C true, F false |
| alternative correct | 10 | accept | accept | CF true |
| invalid syntax | 70 | reject | reject | G false |

Negative control: replacing each scd grammar with its base grammar makes
verification fail (exit code 1) on the wrong-type probes.

## Results (all 30 generations, 0 errors)

| Mode | n | G | C given G | F given G | CF | Stop: EOS / max tokens | Mean generated tokens | Mean compile | Mean generation time |
|---|---|---|---|---|---|---|---|---|---|
| none | 10 | 0/10 | n/a | n/a | **0/10** | 0 / 10 | 256.0 | n/a | 15.5 s |
| base | 10 | 10/10 | 5/10 | 0/10 | **0/10** | 2 / 8 | 205.6 | 1.7 ms | 11.7 s |
| scd | 10 | 6/10 | 6/6 | 0/6 | **0/10** | 2 / 8 | 205.6 | 1.6 ms | 12.5 s |

CF (overall success) is 0 in every mode, so this run does not show whether the
type constraint helps.

## What the model produced (from `raw_output`)

- **none:** all 10 outputs start a Python code fence and define functions
  (`def min4(a, b): ...`) until the token limit. None is an expression.
- **base:** all 10 outputs are a short, valid expression, but none is correct.
  Examples: `min4(a, b)`, `sub2(waste, capacity)`, or a single variable `x`.
  In 8 of the 10, the expression is followed by whitespace until the token
  limit (245 to 988 whitespace characters). The grammar's `ws ::= [ \t\r\n]*`
  rule allows unlimited trailing whitespace. EOS is allowed at every one of
  those steps, but greedy decoding never chooses it.
- **scd:** in 4 of the 10, the model opens nested calls endlessly
  (`sub3(sub1(sub2(sub4(...`) and is cut off, so G is false. In the other 6,
  it writes a short, well-typed but wrong expression; 4 of these also end in
  runaway whitespace.
- **Consistency check:** every scd output that parses is well typed (6/6), as
  the scd grammar guarantees.

## Interpretation and open decisions

1. **The model is too weak for this task.** Even when the output is
   well-formed, it is a trivial expression unrelated to the task (F given G = 0).
   A larger instruction-tuned model is needed for a meaningful comparison.
2. **Runaway whitespace (a grammar design issue).** The trailing `ws` lets
   constrained decoding avoid EOS indefinitely. As a result, many
   G=true outputs have `stop_reason = max_new_tokens`. Possible fixes include
   removing trailing whitespace from `root`, or limiting `ws` to a single
   space. Either changes the benchmark grammars, so I did not change them.
3. **Runaway nesting.** The scd grammar does not limit nesting depth, so a weak
   model can keep opening calls until the token limit. A depth limit is a
   possible design change; it is not implemented.
4. **G counts whitespace-padded outputs.** The checker ignores surrounding
   whitespace, so G is true for those outputs; truncation shows only in
   `stop_reason`. Both are recorded, as requested; answers are not repaired.

## Reproduce

```bash
.venv/bin/python scd_infer.py verify --dataset data/generated/smoke/instances.jsonl
.venv/bin/python scd_infer.py run --dataset data/generated/smoke/instances.jsonl \
  --run-dir runs/smoke_smollm2-135m_cpu_fp32
.venv/bin/python scd_infer.py summarize --run-dir runs/smoke_smollm2-135m_cpu_fp32
```
