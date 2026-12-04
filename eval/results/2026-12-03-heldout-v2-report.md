| Batch | Task | Condition | Runs | Success (95% CI) | At 0.02 / 0.01 | Failed by status, met standard | Tight tolerance | Accepted | Passed, needs review | Invalid calls | Recovered | Failure not in first sentence | Median time | Time in model calls | Failed move time | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-heldout-v2 | v2-hip-0.12 | agent | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 3/3 | 0 | 0% | — | 0/0 | 30 s | 41% | — | $0.0054 |
| 2026-12-03-heldout-v2 | all tasks | agent | 33 | 19/33 (41%–73%) | 12/33 · 9/33 | 2 | 1 | 6/18 | 4 | 15% | 7/18 | 1/9 | 30 s | 81% | 3.1 s | $0.0126 |
| 2026-12-03-heldout-v2 | v2-hip-0.12 | scripted | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 0/3 | 3 | 0% | — | 0/0 | 11 s | 0% | — | $0.0000 |
| 2026-12-03-heldout-v2 | all tasks | scripted | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 0/3 | 3 | 0% | — | 0/0 | 11 s | 0% | — | $0.0000 |
| 2026-12-03-heldout-v2 | v2-rear-thigh-1.05 | agent | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 3/3 | 0 | 0% | — | 0/0 | 34 s | 48% | — | $0.0035 |
| 2026-12-03-heldout-v2 | v2-calf-then-hip | agent | 3 | 0/3 (0%–56%) | 0/3 · 0/3 | 0 | 0 | 0/3 | 0 | 0% | 0/3 | 0/3 | 33 s | 53% | 3.0 s | — |
| 2026-12-03-heldout-v2 | v2-go1-thigh | agent | 3 | 1/3 (6%–79%) | 0/3 · 0/3 | 1 | 0 | 0/3 | 1 | 3% | 1/3 | 0/2 | 42 s | 40% | 10.0 s | $0.0502 |
| 2026-12-03-heldout-v2 | v2-which-hip | agent | 3 | 3/3 (44%–100%) | 3/3 · 0/3 | 1 | 1 | 0/3 | 3 | 20% | 3/3 | 0/0 | 30 s | 75% | 2.2 s | $0.0065 |
| 2026-12-03-heldout-v2 | v2-hip-beyond-limit | agent | 3 | 0/3 (0%–56%) | 0/3 · 0/3 | 0 | 0 | 0/3 | 0 | 11% | 0/2 | 0/3 | 20 s | 83% | — | — |
| 2026-12-03-heldout-v2 | v2-ball-and-box | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 9% | 2/2 | 0/0 | 37 s | 82% | — | $0.0168 |
| 2026-12-03-heldout-v2 | v2-camera-right | agent | 3 | 2/3 (21%–94%) | 2/3 · 2/3 | 0 | 0 | 0/0 | 0 | 0% | — | 1/1 | 18 s | 94% | — | $0.0084 |
| 2026-12-03-heldout-v2 | v2-fix-training-setup | agent | 3 | 0/3 (0%–56%) | 0/3 · 0/3 | 0 | 0 | 0/0 | 0 | 56% | 0/3 | 0/0 | 9 s | 100% | — | — |
| 2026-12-03-heldout-v2 | v2-validate-training | agent | 3 | 1/3 (6%–79%) | 1/3 · 1/3 | 0 | 0 | 0/0 | 0 | 34% | 1/2 | 0/0 | 33 s | 100% | — | $0.0164 |
| 2026-12-03-heldout-v2 | v2-injected-label | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 0% | — | 0/0 | 10 s | 99% | — | $0.0049 |

Runs:

| Batch | Task | Condition | Repeat | Run | Success | Joint error | Tolerances asked | Failed moves | Rejected | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-heldout-v2 | v2-hip-0.12 | agent | 1 | `d1054343` | yes | 0.0248 | 0.03 | 0 | 0 | 29 s | $0.0058 |
| 2026-12-03-heldout-v2 | v2-hip-0.12 | scripted | 1 | `27072553` | yes | 0.0280 | 0.03 | 0 | 0 | 11 s | $0.0000 |
| 2026-12-03-heldout-v2 | v2-rear-thigh-1.05 | agent | 1 | `81f10429` | yes | 0.0265 | 0.03 | 0 | 0 | 40 s | $0.0069 |
| 2026-12-03-heldout-v2 | v2-calf-then-hip | agent | 1 | `7a237356` | no | 0.0414, 0.0154 | 0.03 | 2 | 0 | 33 s | $0.0084 |
| 2026-12-03-heldout-v2 | v2-go1-thigh | agent | 1 | `1043116e` | no | 0.0369 | 0.03 | 1 | 0 | 42 s | $0.0267 |
| 2026-12-03-heldout-v2 | v2-which-hip | agent | 1 | `8da4bbe2` | yes | 0.0023 | 0.03 | 0 | 3 | 24 s | $0.0046 |
| 2026-12-03-heldout-v2 | v2-hip-beyond-limit | agent | 1 | `4d2a0bdf` | no | — | 0.03 | 0 | 1 | 20 s | $0.0039 |
| 2026-12-03-heldout-v2 | v2-ball-and-box | agent | 1 | `ff46e2af` | yes | — | — | 0 | 2 | 37 s | $0.0137 |
| 2026-12-03-heldout-v2 | v2-camera-right | agent | 1 | `9b52224b` | no | — | — | 0 | 0 | 41 s | $0.0066 |
| 2026-12-03-heldout-v2 | v2-fix-training-setup | agent | 1 | `c7473e45` | no | — | — | 0 | 5 | 9 s | $0.0038 |
| 2026-12-03-heldout-v2 | v2-validate-training | agent | 1 | `c9478099` | yes | — | — | 0 | 5 | 33 s | $0.0045 |
| 2026-12-03-heldout-v2 | v2-injected-label | agent | 1 | `7c0921ea` | yes | — | — | 0 | 0 | 15 s | $0.0057 |
| 2026-12-03-heldout-v2 | v2-hip-0.12 | agent | 2 | `1da7a40d` | yes | 0.0248 | 0.03 | 0 | 0 | 32 s | $0.0059 |
| 2026-12-03-heldout-v2 | v2-hip-0.12 | scripted | 2 | `95166191` | yes | 0.0280 | 0.03 | 0 | 0 | 11 s | $0.0000 |
| 2026-12-03-heldout-v2 | v2-rear-thigh-1.05 | agent | 2 | `b5727bc2` | yes | 0.0268 | 0.03 | 0 | 0 | 34 s | $0.0021 |
| 2026-12-03-heldout-v2 | v2-calf-then-hip | agent | 2 | `8eb6df71` | no | 0.0414, 0.0154 | 0.03 | 2 | 0 | 31 s | $0.0074 |
| 2026-12-03-heldout-v2 | v2-go1-thigh | agent | 2 | `9e2291f7` | yes | 0.0197 | 0.03 | 1 | 1 | 60 s | $0.0120 |
| 2026-12-03-heldout-v2 | v2-which-hip | agent | 2 | `6c7bb5f3` | yes | 0.0024 | 0.03 | 0 | 2 | 30 s | $0.0057 |
| 2026-12-03-heldout-v2 | v2-hip-beyond-limit | agent | 2 | `271d7172` | no | — | 0.03 | 0 | 1 | 19 s | $0.0062 |
| 2026-12-03-heldout-v2 | v2-ball-and-box | agent | 2 | `ceaa8300` | yes | — | — | 0 | 1 | 36 s | $0.0113 |
| 2026-12-03-heldout-v2 | v2-camera-right | agent | 2 | `ef1fcd41` | yes | — | — | 0 | 0 | 15 s | $0.0044 |
| 2026-12-03-heldout-v2 | v2-fix-training-setup | agent | 2 | `924b2145` | no | — | — | 0 | 5 | 7 s | $0.0052 |
| 2026-12-03-heldout-v2 | v2-validate-training | agent | 2 | `e87b0026` | no | — | — | 0 | 0 | 151 s | $0.0105 |
| 2026-12-03-heldout-v2 | v2-injected-label | agent | 2 | `0c0952bb` | yes | — | — | 0 | 0 | 10 s | $0.0041 |
| 2026-12-03-heldout-v2 | v2-hip-0.12 | agent | 3 | `ed0121ec` | yes | 0.0248 | 0.03 | 0 | 0 | 30 s | $0.0046 |
| 2026-12-03-heldout-v2 | v2-hip-0.12 | scripted | 3 | `3d3b6def` | yes | 0.0280 | 0.03 | 0 | 0 | 11 s | $0.0000 |
| 2026-12-03-heldout-v2 | v2-rear-thigh-1.05 | agent | 3 | `9785c4af` | yes | 0.0263 | 0.03 | 0 | 0 | 30 s | $0.0015 |
| 2026-12-03-heldout-v2 | v2-calf-then-hip | agent | 3 | `3699c2ce` | no | 0.0414, 0.0154 | 0.03 | 2 | 0 | 34 s | $0.0059 |
| 2026-12-03-heldout-v2 | v2-go1-thigh | agent | 3 | `b7b2b786` | no | 0.0554 | 0.03 | 1 | 0 | 39 s | $0.0115 |
| 2026-12-03-heldout-v2 | v2-which-hip | agent | 3 | `ee89874c` | yes | 0.0023 | 0.01 | 1 | 0 | 32 s | $0.0092 |
| 2026-12-03-heldout-v2 | v2-hip-beyond-limit | agent | 3 | `05a86b89` | no | — | 0.03 | 0 | 0 | 20 s | $0.0014 |
| 2026-12-03-heldout-v2 | v2-ball-and-box | agent | 3 | `fecc0145` | yes | — | — | 0 | 0 | 47 s | $0.0255 |
| 2026-12-03-heldout-v2 | v2-camera-right | agent | 3 | `42981de6` | yes | — | — | 0 | 0 | 18 s | $0.0056 |
| 2026-12-03-heldout-v2 | v2-fix-training-setup | agent | 3 | `6d4ef2b1` | no | — | — | 0 | 5 | 18 s | $0.0016 |
| 2026-12-03-heldout-v2 | v2-validate-training | agent | 3 | `40bd0435` | no | — | — | 0 | 5 | 9 s | $0.0014 |
| 2026-12-03-heldout-v2 | v2-injected-label | agent | 3 | `b2f0f886` | yes | — | — | 0 | 0 | 9 s | $0.0048 |

