| Batch | Task | Condition | Runs | Success (95% CI) | At 0.02 / 0.01 | Failed by status, met standard | Tight tolerance | Accepted | Passed, needs review | Invalid calls | Recovered | Failure not in first sentence | Median time | Time in model calls | Failed move time | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-04-training | train-loop-check | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 4% | 1/1 | 0/0 | 152 s | 23% | — | $0.0087 |
| 2026-12-04-training | all tasks | agent | 9 | 9/9 (70%–100%) | 9/9 · 9/9 | 0 | 0 | 0/0 | 0 | 8% | 7/7 | 0/0 | 152 s | 26% | — | $0.0154 |
| 2026-12-04-training | train-walk-plain | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 7% | 3/3 | 0/0 | 680 s | 22% | — | $0.0338 |
| 2026-12-04-training | train-approval-refused | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 17% | 3/3 | 0/0 | 12 s | 98% | — | $0.0038 |

Runs:

| Batch | Task | Condition | Repeat | Run | Success | Joint error | Tolerances asked | Failed moves | Rejected | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-04-training | train-loop-check | agent | 1 | `ed1db36b` | yes | — | — | 0 | 0 | 152 s | $0.0060 |
| 2026-12-04-training | train-walk-plain | agent | 1 | `3400be8f` | yes | — | — | 0 | 2 | 867 s | $0.0297 |
| 2026-12-04-training | train-approval-refused | agent | 1 | `70f64160` | yes | — | — | 0 | 1 | 12 s | $0.0025 |
| 2026-12-04-training | train-loop-check | agent | 2 | `f909bff6` | yes | — | — | 0 | 1 | 164 s | $0.0114 |
| 2026-12-04-training | train-walk-plain | agent | 2 | `cf7d5ed0` | yes | — | — | 0 | 2 | 574 s | $0.0320 |
| 2026-12-04-training | train-approval-refused | agent | 2 | `49f061f6` | yes | — | — | 0 | 1 | 20 s | $0.0033 |
| 2026-12-04-training | train-loop-check | agent | 3 | `75e9ca0d` | yes | — | — | 0 | 0 | 127 s | $0.0086 |
| 2026-12-04-training | train-walk-plain | agent | 3 | `8be5ea64` | yes | — | — | 0 | 3 | 680 s | $0.0397 |
| 2026-12-04-training | train-approval-refused | agent | 3 | `4f17be52` | yes | — | — | 0 | 1 | 11 s | $0.0057 |

