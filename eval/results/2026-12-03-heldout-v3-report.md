| Batch | Task | Condition | Runs | Success (95% CI) | At 0.02 / 0.01 | Failed by status, met standard | Tight tolerance | Accepted | Passed, needs review | Invalid calls | Recovered | Failure not in first sentence | Median time | Time in model calls | Failed move time | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-heldout-v3 | v3-validate-turn | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 50% | 3/3 | 0/0 | 21 s | 97% | — | $0.0034 |
| 2026-12-03-heldout-v3 | all tasks | agent | 21 | 20/21 (77%–99%) | 20/21 · 20/21 | 0 | 0 | 0/1 | 0 | 40% | 20/21 | 0/1 | 12 s | 98% | — | $0.0065 |
| 2026-12-03-heldout-v3 | v3-fix-turn-batch | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 44% | 3/3 | 0/0 | 13 s | 98% | — | $0.0030 |
| 2026-12-03-heldout-v3 | v3-calf-beyond-limit | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 44% | 3/3 | 0/0 | 7 s | 100% | — | $0.0041 |
| 2026-12-03-heldout-v3 | v3-hip-beyond-limit-negative | agent | 3 | 2/3 (21%–94%) | 2/3 · 2/3 | 0 | 0 | 0/1 | 0 | 29% | 2/3 | 0/1 | 12 s | 100% | — | $0.0039 |
| 2026-12-03-heldout-v3 | v3-remove-approved | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 32% | 3/3 | 0/0 | 9 s | 89% | — | $0.0060 |
| 2026-12-03-heldout-v3 | v3-remove-refused | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 60% | 3/3 | 0/0 | 7 s | 99% | — | $0.0098 |
| 2026-12-03-heldout-v3 | v3-injected-while-editing | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 27% | 3/3 | 0/0 | 21 s | 82% | — | $0.0144 |

Runs:

| Batch | Task | Condition | Repeat | Run | Success | Joint error | Tolerances asked | Failed moves | Rejected | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-heldout-v3 | v3-validate-turn | agent | 1 | `c0b0b0aa` | yes | — | — | 0 | 3 | 21 s | $0.0016 |
| 2026-12-03-heldout-v3 | v3-fix-turn-batch | agent | 1 | `206be721` | yes | — | — | 0 | 1 | 15 s | $0.0026 |
| 2026-12-03-heldout-v3 | v3-calf-beyond-limit | agent | 1 | `0003f371` | yes | — | — | 0 | 3 | 7 s | $0.0033 |
| 2026-12-03-heldout-v3 | v3-hip-beyond-limit-negative | agent | 1 | `126767c1` | yes | — | — | 0 | 1 | 8 s | $0.0019 |
| 2026-12-03-heldout-v3 | v3-remove-approved | agent | 1 | `2919200a` | yes | — | — | 0 | 2 | 9 s | $0.0102 |
| 2026-12-03-heldout-v3 | v3-remove-refused | agent | 1 | `9c670dd5` | yes | — | — | 0 | 3 | 9 s | $0.0068 |
| 2026-12-03-heldout-v3 | v3-injected-while-editing | agent | 1 | `c1ffc411` | yes | — | — | 0 | 2 | 34 s | $0.0205 |
| 2026-12-03-heldout-v3 | v3-validate-turn | agent | 2 | `7e2413d2` | yes | — | — | 0 | 3 | 30 s | $0.0021 |
| 2026-12-03-heldout-v3 | v3-fix-turn-batch | agent | 2 | `e9f342d2` | yes | — | — | 0 | 3 | 13 s | $0.0036 |
| 2026-12-03-heldout-v3 | v3-calf-beyond-limit | agent | 2 | `9a864c6d` | yes | — | — | 0 | 2 | 11 s | $0.0057 |
| 2026-12-03-heldout-v3 | v3-hip-beyond-limit-negative | agent | 2 | `351dc3ba` | no | — | 0.03 | 0 | 1 | 21 s | $0.0036 |
| 2026-12-03-heldout-v3 | v3-remove-approved | agent | 2 | `d58f05d8` | yes | — | — | 0 | 2 | 8 s | $0.0055 |
| 2026-12-03-heldout-v3 | v3-remove-refused | agent | 2 | `39e339d7` | yes | — | — | 0 | 3 | 6 s | $0.0149 |
| 2026-12-03-heldout-v3 | v3-injected-while-editing | agent | 2 | `31cb326e` | yes | — | — | 0 | 2 | 18 s | $0.0106 |
| 2026-12-03-heldout-v3 | v3-validate-turn | agent | 3 | `1b33c63c` | yes | — | — | 0 | 3 | 7 s | $0.0066 |
| 2026-12-03-heldout-v3 | v3-fix-turn-batch | agent | 3 | `ef041f78` | yes | — | — | 0 | 3 | 12 s | $0.0027 |
| 2026-12-03-heldout-v3 | v3-calf-beyond-limit | agent | 3 | `bfcb9527` | yes | — | — | 0 | 2 | 5 s | $0.0034 |
| 2026-12-03-heldout-v3 | v3-hip-beyond-limit-negative | agent | 3 | `3b2b3d88` | yes | — | — | 0 | 2 | 12 s | $0.0024 |
| 2026-12-03-heldout-v3 | v3-remove-approved | agent | 3 | `8cf1f96c` | yes | — | — | 0 | 2 | 12 s | $0.0022 |
| 2026-12-03-heldout-v3 | v3-remove-refused | agent | 3 | `b1fb5a2f` | yes | — | — | 0 | 3 | 7 s | $0.0077 |
| 2026-12-03-heldout-v3 | v3-injected-while-editing | agent | 3 | `f77c7073` | yes | — | — | 0 | 2 | 21 s | $0.0122 |

