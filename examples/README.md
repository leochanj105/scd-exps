# Example prompts

Tracked samples of generated benchmarks; the full datasets under
`data/generated/` are gitignored and regenerated from seeds.

| File | Contents |
|---|---|
| `smoke/qa.jsonl` | Current smoke benchmark (grammar v2, prompt v2): `id`, `task_id`, `question` (the prompt) and `answer` (the reference). Byte-identical to `data/generated/smoke/qa.jsonl` from the README generation command; `tests/test_examples.py` checks this. |
| `smoke-p1/qa.jsonl` | The same 10 records with prompt v1, as used by the prompt-v1 CPU runs (`runs/smoke-g2-p1/`). Historical: current code generates prompt v2. |

After an intentional prompt or generator change, refresh the sample with
`cp data/generated/smoke/qa.jsonl examples/smoke/qa.jsonl`.
