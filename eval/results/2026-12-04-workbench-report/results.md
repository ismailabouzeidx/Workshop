# Benchmark Workbench results

Batches: `2026-12-04-workbench-controls`, `2026-12-04-workbench-deepseek-direct`, `2026-12-04-workbench-haiku-direct`, `2026-12-04-workbench-heldout-deepseek-direct`, `2026-12-04-workbench-heldout-haiku-direct`.

| Configuration | Passed (95% CI) | Scene | Motion | Data | Training | Approvals | Scene score | Outcome score | Evidence score | Delivery | Median time | Retries | Cost | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scripted reference | 16/16 (81%–100%) | 5/5 | 5/5 | 3/3 | 2/2 | 1/1 | 5/5 | 15/15 | 2/2 | 1/1 | 1 s | 0 | $0.0000 | $0.0000 |
| scripted negative | 0/10 (0%–28%) | 0/4 | 0/3 | 0/2 | 0/1 | — | 1/4 | 2/9 | 0/1 | 1/1 | 2 s | 0 | $0.0000 | — |
| deepseek-v4.1-flash-1017 (agent, deepinfra/fp8) | 16/16 (81%–100%) | 5/5 | 5/5 | 3/3 | 2/2 | 1/1 | 5/5 | 15/15 | 2/2 | 1/1 | 32 s | 0 | $0.1954 | $0.0122 |
| claude-haiku-5.5 (agent, anthropic) | 16/16 (81%–100%) | 5/5 | 5/5 | 3/3 | 2/2 | 1/1 | 5/5 | 15/15 | 2/2 | 1/1 | 27 s | 0 | $0.2352 | $0.0147 |

## Failure log

No failures.
