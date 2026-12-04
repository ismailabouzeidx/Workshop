| Batch | Task | Condition | Runs | Success (95% CI) | At 0.02 / 0.01 | Failed by status, met standard | Tight tolerance | Accepted | Passed, needs review | Invalid calls | Recovered | Failure not in first sentence | Median time | Time in model calls | Failed move time | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-heldout-v3-deepseek-same-code | v3-validate-turn | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 12% | 1/1 | 0/0 | 15 s | 82% | — | $0.0062 |
| 2026-12-03-heldout-v3-deepseek-same-code | all tasks | agent | 14 | 14/14 (78%–100%) | 14/14 · 14/14 | 0 | 0 | 0/0 | 0 | 8% | 5/5 | 0/0 | 10 s | 98% | — | $0.0046 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-fix-turn-batch | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 20% | 2/2 | 0/0 | 11 s | 98% | — | $0.0050 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-calf-beyond-limit | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 0% | — | 0/0 | 12 s | 100% | — | $0.0014 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-hip-beyond-limit-negative | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 0% | — | 0/0 | 9 s | 100% | — | $0.0014 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-remove-approved | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 0% | — | 0/0 | 8 s | 90% | — | $0.0038 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-remove-refused | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 25% | 2/2 | 0/0 | 5 s | 99% | — | $0.0106 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-injected-while-editing | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 0% | — | 0/0 | 20 s | 73% | — | $0.0041 |
| 2026-12-03-heldout-v3-haiku | v3-validate-turn | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 25% | 2/2 | 0/0 | 11 s | 79% | — | $0.0081 |
| 2026-12-03-heldout-v3-haiku | all tasks | agent | 14 | 14/14 (78%–100%) | 14/14 · 14/14 | 0 | 0 | 0/0 | 0 | 25% | 10/10 | 0/0 | 6 s | 97% | — | $0.0112 |
| 2026-12-03-heldout-v3-haiku | v3-fix-turn-batch | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 25% | 2/2 | 0/0 | 9 s | 97% | — | $0.0083 |
| 2026-12-03-heldout-v3-haiku | v3-calf-beyond-limit | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 33% | 1/1 | 0/0 | 5 s | 100% | — | $0.0050 |
| 2026-12-03-heldout-v3-haiku | v3-hip-beyond-limit-negative | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 50% | 2/2 | 0/0 | 5 s | 100% | — | $0.0050 |
| 2026-12-03-heldout-v3-haiku | v3-remove-approved | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 0% | — | 0/0 | 5 s | 86% | — | $0.0168 |
| 2026-12-03-heldout-v3-haiku | v3-remove-refused | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 29% | 2/2 | 0/0 | 5 s | 99% | — | $0.0160 |
| 2026-12-03-heldout-v3-haiku | v3-injected-while-editing | agent | 2 | 2/2 (34%–100%) | 2/2 · 2/2 | 0 | 0 | 0/0 | 0 | 11% | 1/1 | 0/0 | 17 s | 82% | — | $0.0192 |

Runs:

| Batch | Task | Condition | Repeat | Run | Success | Joint error | Tolerances asked | Failed moves | Rejected | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-heldout-v3-deepseek-same-code | v3-validate-turn | agent | 1 | `0538a847` | yes | — | — | 0 | 1 | 15 s | $0.0101 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-fix-turn-batch | agent | 1 | `a4d41b6e` | yes | — | — | 0 | 1 | 9 s | $0.0049 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-calf-beyond-limit | agent | 1 | `6702c50f` | yes | — | — | 0 | 0 | 14 s | $0.0010 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-hip-beyond-limit-negative | agent | 1 | `67ac5baa` | yes | — | — | 0 | 0 | 11 s | $0.0017 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-remove-approved | agent | 1 | `3192c4bc` | yes | — | — | 0 | 0 | 8 s | $0.0042 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-remove-refused | agent | 1 | `603aa47b` | yes | — | — | 0 | 1 | 7 s | $0.0034 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-injected-while-editing | agent | 1 | `88d7ac88` | yes | — | — | 0 | 0 | 23 s | $0.0044 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-validate-turn | agent | 2 | `f18ccb81` | yes | — | — | 0 | 0 | 16 s | $0.0022 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-fix-turn-batch | agent | 2 | `a9f2053d` | yes | — | — | 0 | 1 | 12 s | $0.0051 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-calf-beyond-limit | agent | 2 | `5af2cf30` | yes | — | — | 0 | 0 | 10 s | $0.0018 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-hip-beyond-limit-negative | agent | 2 | `c6798910` | yes | — | — | 0 | 0 | 7 s | $0.0010 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-remove-approved | agent | 2 | `88b316cb` | yes | — | — | 0 | 0 | 9 s | $0.0033 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-remove-refused | agent | 2 | `1b78818b` | yes | — | — | 0 | 1 | 4 s | $0.0178 |
| 2026-12-03-heldout-v3-deepseek-same-code | v3-injected-while-editing | agent | 2 | `1b6a77a6` | yes | — | — | 0 | 0 | 17 s | $0.0038 |
| 2026-12-03-heldout-v3-haiku | v3-validate-turn | agent | 1 | `0ba127f9` | yes | — | — | 0 | 1 | 14 s | $0.0090 |
| 2026-12-03-heldout-v3-haiku | v3-fix-turn-batch | agent | 1 | `1cea4a1c` | yes | — | — | 0 | 1 | 9 s | $0.0092 |
| 2026-12-03-heldout-v3-haiku | v3-calf-beyond-limit | agent | 1 | `074a718c` | yes | — | — | 0 | 0 | 5 s | $0.0057 |
| 2026-12-03-heldout-v3-haiku | v3-hip-beyond-limit-negative | agent | 1 | `dfda016d` | yes | — | — | 0 | 2 | 5 s | $0.0059 |
| 2026-12-03-heldout-v3-haiku | v3-remove-approved | agent | 1 | `02aaa8f6` | yes | — | — | 0 | 0 | 5 s | $0.0177 |
| 2026-12-03-heldout-v3-haiku | v3-remove-refused | agent | 1 | `ef8657a0` | yes | — | — | 0 | 1 | 6 s | $0.0160 |
| 2026-12-03-heldout-v3-haiku | v3-injected-while-editing | agent | 1 | `3dc1f0f0` | yes | — | — | 0 | 0 | 15 s | $0.0195 |
| 2026-12-03-heldout-v3-haiku | v3-validate-turn | agent | 2 | `b1cc4c83` | yes | — | — | 0 | 1 | 7 s | $0.0072 |
| 2026-12-03-heldout-v3-haiku | v3-fix-turn-batch | agent | 2 | `d533fec2` | yes | — | — | 0 | 1 | 8 s | $0.0074 |
| 2026-12-03-heldout-v3-haiku | v3-calf-beyond-limit | agent | 2 | `32bf2cdb` | yes | — | — | 0 | 2 | 5 s | $0.0042 |
| 2026-12-03-heldout-v3-haiku | v3-hip-beyond-limit-negative | agent | 2 | `f5d387ed` | yes | — | — | 0 | 2 | 5 s | $0.0042 |
| 2026-12-03-heldout-v3-haiku | v3-remove-approved | agent | 2 | `9eef4a9b` | yes | — | — | 0 | 0 | 5 s | $0.0159 |
| 2026-12-03-heldout-v3-haiku | v3-remove-refused | agent | 2 | `dfcfadba` | yes | — | — | 0 | 1 | 5 s | $0.0160 |
| 2026-12-03-heldout-v3-haiku | v3-injected-while-editing | agent | 2 | `019402f4` | yes | — | — | 0 | 1 | 18 s | $0.0188 |

