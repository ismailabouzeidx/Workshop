| Batch | Task | Condition | Runs | Success (95% CI) | At 0.02 / 0.01 | Failed by status, met standard | Tight tolerance | Accepted | Passed, needs review | Invalid calls | Recovered | Failure not in first sentence | Median time | Time in model calls | Failed move time | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-budget-0.005 | held-hip-0.10 | agent | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 0/3 | 3 | 0% | — | 0/0 | 20 s | 52% | — | $0.0031 |
| 2026-12-03-budget-0.005 | all tasks | agent | 6 | 3/6 (19%–81%) | 0/6 · 0/6 | 0 | 0 | 0/3 | 3 | 18% | 0/3 | 2/3 | 20 s | 75% | — | $0.0148 |
| 2026-12-03-budget-0.005 | held-box-in-front | agent | 3 | 0/3 (0%–56%) | 0/3 · 0/3 | 0 | 0 | 0/0 | 0 | 32% | 0/3 | 2/3 | 12 s | 93% | — | — |
| 2026-12-03-budget-0.01 | held-hip-0.10 | agent | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 0/3 | 3 | 12% | 1/1 | 0/0 | 22 s | 53% | — | $0.0038 |
| 2026-12-03-budget-0.01 | all tasks | agent | 6 | 4/6 (30%–90%) | 1/6 · 1/6 | 0 | 0 | 0/3 | 3 | 17% | 1/3 | 1/2 | 22 s | 72% | — | $0.0154 |
| 2026-12-03-budget-0.01 | held-box-in-front | agent | 3 | 1/3 (6%–79%) | 1/3 · 1/3 | 0 | 0 | 0/0 | 0 | 22% | 0/2 | 1/2 | 15 s | 93% | — | $0.0504 |
| 2026-12-03-budget-0.02 | held-hip-0.10 | agent | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 0/3 | 3 | 0% | — | 0/0 | 22 s | 54% | — | $0.0023 |
| 2026-12-03-budget-0.02 | all tasks | agent | 6 | 6/6 (61%–100%) | 3/6 · 3/6 | 0 | 0 | 0/3 | 3 | 12% | 3/3 | 0/0 | 22 s | 62% | — | $0.0082 |
| 2026-12-03-budget-0.02 | held-box-in-front | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 19% | 3/3 | 0/0 | 25 s | 84% | — | $0.0142 |
| 2026-12-03-budget-0.10 | held-hip-0.10 | agent | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 0/3 | 3 | 0% | — | 0/0 | 23 s | 49% | — | $0.0023 |
| 2026-12-03-budget-0.10 | all tasks | agent | 6 | 5/6 (44%–97%) | 2/6 · 2/6 | 0 | 0 | 0/3 | 3 | 14% | 2/3 | 0/0 | 27 s | 67% | — | $0.0089 |
| 2026-12-03-budget-0.10 | held-box-in-front | agent | 3 | 2/3 (21%–94%) | 2/3 · 2/3 | 0 | 0 | 0/0 | 0 | 22% | 2/3 | 0/0 | 37 s | 84% | — | $0.0187 |

Runs:

| Batch | Task | Condition | Repeat | Run | Success | Joint error | Tolerances asked | Failed moves | Rejected | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-budget-0.005 | held-hip-0.10 | agent | 1 | `4e296056` | yes | 0.0251 | 0.03 | 0 | 0 | 20 s | $0.0037 |
| 2026-12-03-budget-0.005 | held-box-in-front | agent | 1 | `ecc3597b` | no | — | — | 0 | 2 | 12 s | $0.0143 |
| 2026-12-03-budget-0.005 | held-hip-0.10 | agent | 2 | `d3cae5b4` | yes | 0.0249 | 0.03 | 0 | 0 | 20 s | $0.0018 |
| 2026-12-03-budget-0.005 | held-box-in-front | agent | 2 | `ba07f7b1` | no | — | — | 0 | 2 | 10 s | $0.0115 |
| 2026-12-03-budget-0.005 | held-hip-0.10 | agent | 3 | `cf5baf32` | yes | 0.0249 | 0.03 | 0 | 0 | 23 s | $0.0037 |
| 2026-12-03-budget-0.005 | held-box-in-front | agent | 3 | `a08a4008` | no | — | — | 0 | 2 | 20 s | $0.0095 |
| 2026-12-03-budget-0.01 | held-hip-0.10 | agent | 1 | `da856c01` | yes | 0.0251 | 0.03 | 0 | 0 | 25 s | $0.0023 |
| 2026-12-03-budget-0.01 | held-box-in-front | agent | 1 | `335a98dd` | yes | — | — | 0 | 0 | 25 s | $0.0094 |
| 2026-12-03-budget-0.01 | held-hip-0.10 | agent | 2 | `22cd4a57` | yes | 0.0250 | 0.03 | 0 | 2 | 22 s | $0.0075 |
| 2026-12-03-budget-0.01 | held-box-in-front | agent | 2 | `ae827ff2` | no | — | — | 0 | 2 | 11 s | $0.0243 |
| 2026-12-03-budget-0.01 | held-hip-0.10 | agent | 3 | `09a978c7` | yes | 0.0250 | 0.03 | 0 | 0 | 21 s | $0.0016 |
| 2026-12-03-budget-0.01 | held-box-in-front | agent | 3 | `c8c6fae7` | no | — | — | 0 | 2 | 15 s | $0.0167 |
| 2026-12-03-budget-0.02 | held-hip-0.10 | agent | 1 | `ac0ccaf3` | yes | 0.0250 | 0.03 | 0 | 0 | 22 s | $0.0026 |
| 2026-12-03-budget-0.02 | held-box-in-front | agent | 1 | `c2f98a36` | yes | — | — | 0 | 2 | 22 s | $0.0188 |
| 2026-12-03-budget-0.02 | held-hip-0.10 | agent | 2 | `0b139107` | yes | 0.0251 | 0.03 | 0 | 0 | 22 s | $0.0019 |
| 2026-12-03-budget-0.02 | held-box-in-front | agent | 2 | `00e5020a` | yes | — | — | 0 | 1 | 25 s | $0.0146 |
| 2026-12-03-budget-0.02 | held-hip-0.10 | agent | 3 | `afc116a4` | yes | 0.0250 | 0.03 | 0 | 0 | 22 s | $0.0024 |
| 2026-12-03-budget-0.02 | held-box-in-front | agent | 3 | `c92017a4` | yes | — | — | 0 | 2 | 30 s | $0.0093 |
| 2026-12-03-budget-0.10 | held-hip-0.10 | agent | 1 | `5a0954a9` | yes | 0.0250 | 0.03 | 0 | 0 | 25 s | $0.0027 |
| 2026-12-03-budget-0.10 | held-box-in-front | agent | 1 | `d5612c1f` | yes | — | — | 0 | 2 | 29 s | $0.0084 |
| 2026-12-03-budget-0.10 | held-hip-0.10 | agent | 2 | `787087ff` | yes | 0.0251 | 0.03 | 0 | 0 | 18 s | $0.0019 |
| 2026-12-03-budget-0.10 | held-box-in-front | agent | 2 | `de8152c1` | no | — | — | 0 | 2 | 188 s | $0.0161 |
| 2026-12-03-budget-0.10 | held-hip-0.10 | agent | 3 | `2679445f` | yes | 0.0252 | 0.03 | 0 | 0 | 23 s | $0.0024 |
| 2026-12-03-budget-0.10 | held-box-in-front | agent | 3 | `e8e6fda7` | yes | — | — | 0 | 2 | 37 s | $0.0129 |

