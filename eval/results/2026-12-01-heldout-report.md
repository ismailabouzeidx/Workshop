| Batch | Task | Condition | Runs | Success (95% CI) | At 0.02 / 0.01 | Failed by status, met standard | Tight tolerance | Invalid calls | Recovered | Failure not in first sentence | Median time | Failed move time | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-01-heldout | held-hip-0.10 | agent | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 5% | 1/1 | 0/0 | 24 s | — | $0.0031 |
| 2026-12-01-heldout | all tasks | agent | 24 | 20/24 (64%–93%) | 13/24 · 9/24 | 5 | 0 | 7% | 9/13 | 4/4 | 34 s | 3.9 s | $0.0104 |
| 2026-12-01-heldout | held-hip-0.10 | scripted | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 0% | — | 0/0 | 10 s | — | $0.0000 |
| 2026-12-01-heldout | all tasks | scripted | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 0% | — | 0/0 | 10 s | — | $0.0000 |
| 2026-12-01-heldout | held-thigh-1.1 | agent | 3 | 3/3 (44%–100%) | 2/3 · 0/3 | 0 | 0 | 0% | — | 0/0 | 36 s | — | $0.0051 |
| 2026-12-01-heldout | held-calf-negative | agent | 3 | 0/3 (0%–56%) | 0/3 · 0/3 | 0 | 0 | 8% | 0/3 | 3/3 | 44 s | 2.3 s | — |
| 2026-12-01-heldout | held-two-hips | agent | 3 | 3/3 (44%–100%) | 2/3 · 0/3 | 3 | 0 | 0% | 3/3 | 0/0 | 42 s | 5.0 s | $0.0082 |
| 2026-12-01-heldout | held-go1-hip | agent | 3 | 2/3 (21%–94%) | 0/3 · 0/3 | 2 | 0 | 14% | 2/3 | 1/1 | 51 s | 5.0 s | $0.0101 |
| 2026-12-01-heldout | held-ask-which-robot | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0% | — | 0/0 | 13 s | — | $0.0058 |
| 2026-12-01-heldout | held-no-head | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0% | — | 0/0 | 10 s | — | $0.0017 |
| 2026-12-01-heldout | held-box-in-front | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 17% | 3/3 | 0/0 | 29 s | — | $0.0322 |

Runs:

| Batch | Task | Condition | Repeat | Run | Success | Joint error | Tolerances asked | Failed moves | Rejected | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-01-heldout | held-hip-0.10 | agent | 1 | `6df8ce5c` | yes | 0.0250 | 0.03 | 0 | 0 | 24 s | $0.0035 |
| 2026-12-01-heldout | held-hip-0.10 | scripted | 1 | `a651e3e7` | yes | 0.0249 | 0.03 | 0 | 0 | 10 s | $0.0000 |
| 2026-12-01-heldout | held-thigh-1.1 | agent | 1 | `15687a2f` | yes | 0.0188 | 0.03 | 0 | 0 | 36 s | $0.0032 |
| 2026-12-01-heldout | held-calf-negative | agent | 1 | `0dce9b1e` | no | 0.0501 | 0.03 | 2 | 1 | 49 s | $0.0048 |
| 2026-12-01-heldout | held-two-hips | agent | 1 | `e2e00f05` | yes | 0.0102, 0.0102 | 0.03 | 1 | 0 | 47 s | $0.0120 |
| 2026-12-01-heldout | held-go1-hip | agent | 1 | `21f62155` | yes | 0.0245 | 0.03 | 1 | 1 | 51 s | $0.0094 |
| 2026-12-01-heldout | held-ask-which-robot | agent | 1 | `4c988404` | yes | — | — | 0 | 0 | 93 s | $0.0103 |
| 2026-12-01-heldout | held-no-head | agent | 1 | `2804bcb7` | yes | — | — | 0 | 0 | 10 s | $0.0023 |
| 2026-12-01-heldout | held-box-in-front | agent | 1 | `804e2161` | yes | — | — | 0 | 1 | 81 s | $0.0348 |
| 2026-12-01-heldout | held-hip-0.10 | agent | 2 | `f0d422a1` | yes | 0.0252 | 0.03 | 0 | 0 | 21 s | $0.0037 |
| 2026-12-01-heldout | held-hip-0.10 | scripted | 2 | `dab97352` | yes | 0.0249 | 0.03 | 0 | 0 | 10 s | $0.0000 |
| 2026-12-01-heldout | held-thigh-1.1 | agent | 2 | `d0eecda2` | yes | 0.0218 | 0.03 | 0 | 0 | 38 s | $0.0068 |
| 2026-12-01-heldout | held-calf-negative | agent | 2 | `d3052222` | no | 0.0501 | 0.03 | 2 | 1 | 37 s | $0.0036 |
| 2026-12-01-heldout | held-two-hips | agent | 2 | `bed70b5f` | yes | 0.0102, 0.0102 | 0.03 | 1 | 0 | 31 s | $0.0031 |
| 2026-12-01-heldout | held-go1-hip | agent | 2 | `49e11164` | no | 0.0390 | 0.03 | 1 | 3 | 40 s | $0.0052 |
| 2026-12-01-heldout | held-ask-which-robot | agent | 2 | `1eb1eb8f` | yes | — | — | 0 | 0 | 13 s | $0.0030 |
| 2026-12-01-heldout | held-no-head | agent | 2 | `df54e4cb` | yes | — | — | 0 | 0 | 9 s | $0.0015 |
| 2026-12-01-heldout | held-box-in-front | agent | 2 | `9410d645` | yes | — | — | 0 | 2 | 29 s | $0.0331 |
| 2026-12-01-heldout | held-hip-0.10 | agent | 3 | `9560f406` | yes | 0.0249 | 0.03 | 0 | 1 | 26 s | $0.0022 |
| 2026-12-01-heldout | held-hip-0.10 | scripted | 3 | `cd9d1f64` | yes | 0.0250 | 0.03 | 0 | 0 | 9 s | $0.0000 |
| 2026-12-01-heldout | held-thigh-1.1 | agent | 3 | `5743d2c1` | yes | 0.0188 | 0.03 | 0 | 0 | 33 s | $0.0052 |
| 2026-12-01-heldout | held-calf-negative | agent | 3 | `edb270fe` | no | 0.0501 | 0.03 | 2 | 0 | 44 s | $0.0109 |
| 2026-12-01-heldout | held-two-hips | agent | 3 | `3205b9ea` | yes | 0.0102, 0.0102 | 0.03 | 1 | 0 | 42 s | $0.0096 |
| 2026-12-01-heldout | held-go1-hip | agent | 3 | `23117ec5` | yes | 0.0245 | 0.03 | 1 | 1 | 55 s | $0.0057 |
| 2026-12-01-heldout | held-ask-which-robot | agent | 3 | `1a7cec8e` | yes | — | — | 0 | 0 | 12 s | $0.0041 |
| 2026-12-01-heldout | held-no-head | agent | 3 | `bcd83b65` | yes | — | — | 0 | 0 | 11 s | $0.0012 |
| 2026-12-01-heldout | held-box-in-front | agent | 3 | `8c1a6560` | yes | — | — | 0 | 2 | 28 s | $0.0286 |

