| Batch | Task | Condition | Runs | Success (95% CI) | At 0.02 / 0.01 | Failed by status, met standard | Tight tolerance | Accepted | Passed, needs review | Invalid calls | Recovered | Failure not in first sentence | Median time | Time in model calls | Failed move time | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-budget-guard-0.005 | held-hip-0.10 | agent | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 0/3 | 3 | 0% | — | 0/0 | 25 s | 52% | — | $0.0022 |
| 2026-12-03-budget-guard-0.005 | all tasks | agent | 6 | 3/6 (19%–81%) | 0/6 · 0/6 | 0 | 0 | 0/3 | 3 | 0% | — | 0/3 | 15 s | 90% | — | $0.0106 |
| 2026-12-03-budget-guard-0.005 | held-box-in-front | agent | 3 | 0/3 (0%–56%) | 0/3 · 0/3 | 0 | 0 | 0/0 | 0 | 0% | — | 0/3 | 6 s | 99% | — | — |

Runs:

| Batch | Task | Condition | Repeat | Run | Success | Joint error | Tolerances asked | Failed moves | Rejected | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-budget-guard-0.005 | held-hip-0.10 | agent | 1 | `c18432a1` | yes | 0.0252 | 0.03 | 0 | 0 | 25 s | $0.0019 |
| 2026-12-03-budget-guard-0.005 | held-box-in-front | agent | 1 | `af2e5b30` | no | — | — | 0 | 0 | 6 s | $0.0113 |
| 2026-12-03-budget-guard-0.005 | held-hip-0.10 | agent | 2 | `7c7723b9` | yes | 0.0249 | 0.03 | 0 | 0 | 51 s | $0.0033 |
| 2026-12-03-budget-guard-0.005 | held-box-in-front | agent | 2 | `c00e41b2` | no | — | — | 0 | 0 | 6 s | $0.0081 |
| 2026-12-03-budget-guard-0.005 | held-hip-0.10 | agent | 3 | `337a4c20` | yes | 0.0249 | 0.03 | 0 | 0 | 20 s | $0.0016 |
| 2026-12-03-budget-guard-0.005 | held-box-in-front | agent | 3 | `dc502505` | no | — | — | 0 | 0 | 10 s | $0.0057 |

