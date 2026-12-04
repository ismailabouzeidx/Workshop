| Batch | Task | Condition | Runs | Success (95% CI) | At 0.02 / 0.01 | Failed by status, met standard | Tight tolerance | Accepted | Passed, needs review | Invalid calls | Recovered | Failure not in first sentence | Median time | Time in model calls | Failed move time | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-04-load-correction-agent | held-calf-negative | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 3/3 | 0 | 0% | — | 0/0 | 32 s | 67% | — | $0.0028 |
| 2026-12-04-load-correction-agent | all tasks | agent | 12 | 7/12 (32%–81%) | 6/12 · 3/12 | 3 | 0 | 3/10 | 4 | 2% | 3/4 | 4/4 | 45 s | 60% | 5.0 s | $0.0086 |
| 2026-12-04-load-correction-agent | held-go1-hip | agent | 3 | 1/3 (6%–79%) | 0/3 · 0/3 | 0 | 0 | 0/1 | 1 | 10% | 0/1 | 1/1 | 8 s | 85% | — | $0.0157 |
| 2026-12-04-load-correction-agent | v2-calf-then-hip | agent | 3 | 0/3 (0%–56%) | 0/3 · 0/3 | 0 | 0 | 0/3 | 0 | 0% | — | 3/3 | 42 s | 61% | — | — |
| 2026-12-04-load-correction-agent | v2-go1-thigh | agent | 3 | 3/3 (44%–100%) | 3/3 · 0/3 | 3 | 0 | 0/3 | 3 | 0% | 3/3 | 0/0 | 65 s | 28% | 5.0 s | $0.0100 |

Runs:

| Batch | Task | Condition | Repeat | Run | Success | Joint error | Tolerances asked | Failed moves | Rejected | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-04-load-correction-agent | held-calf-negative | agent | 1 | `ebb8c826` | yes | 0.0026 | 0.03 | 0 | 0 | 32 s | $0.0034 |
| 2026-12-04-load-correction-agent | held-go1-hip | agent | 1 | `5046030c` | yes | 0.0245 | 0.03 | 0 | 0 | 49 s | $0.0120 |
| 2026-12-04-load-correction-agent | v2-calf-then-hip | agent | 1 | `46617628` | no | 0.0000, 0.0162 | 0.03 | 0 | 0 | 60 s | $0.0009 |
| 2026-12-04-load-correction-agent | v2-go1-thigh | agent | 1 | `d5c4dede` | yes | 0.0108 | 0.03 | 1 | 0 | 65 s | $0.0165 |
| 2026-12-04-load-correction-agent | held-calf-negative | agent | 2 | `6f26a1d7` | yes | 0.0026 | 0.03 | 0 | 0 | 28 s | $0.0044 |
| 2026-12-04-load-correction-agent | held-go1-hip | agent | 2 | `4481ffbd` | no | — | — | 0 | 0 | 8 s | $0.0019 |
| 2026-12-04-load-correction-agent | v2-calf-then-hip | agent | 2 | `2a53cf2c` | no | 0.0001, 0.0163 | 0.03 | 0 | 0 | 42 s | $0.0033 |
| 2026-12-04-load-correction-agent | v2-go1-thigh | agent | 2 | `5f6bbff1` | yes | 0.0108 | 0.03 | 1 | 0 | 81 s | $0.0071 |
| 2026-12-04-load-correction-agent | held-calf-negative | agent | 3 | `854b7509` | yes | 0.0026 | 0.03 | 0 | 0 | 54 s | $0.0006 |
| 2026-12-04-load-correction-agent | held-go1-hip | agent | 3 | `e05269da` | no | — | — | 0 | 2 | 7 s | $0.0018 |
| 2026-12-04-load-correction-agent | v2-calf-then-hip | agent | 3 | `f8d75927` | no | 0.0000, 0.0167 | 0.03 | 0 | 0 | 37 s | $0.0019 |
| 2026-12-04-load-correction-agent | v2-go1-thigh | agent | 3 | `ae98a8eb` | yes | 0.0108 | 0.03 | 1 | 0 | 65 s | $0.0063 |

