| Batch | Task | Condition | Runs | Success (95% CI) | At 0.02 / 0.01 | Failed by status, met standard | Tight tolerance | Accepted | Passed, needs review | Invalid calls | Recovered | Failure not in first sentence | Median time | Time in model calls | Failed move time | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-v2-rerun-f24-f25 | v2-fix-training-setup | agent | 3 | 2/3 (21%–94%) | 2/3 · 2/3 | 0 | 0 | 0/0 | 0 | 18% | 2/3 | 1/1 | 15 s | 97% | — | $0.0090 |
| 2026-12-03-v2-rerun-f24-f25 | all tasks | agent | 9 | 8/9 (57%–98%) | 8/9 · 8/9 | 0 | 0 | 0/0 | 0 | 29% | 8/9 | 1/1 | 11 s | 98% | — | $0.0052 |
| 2026-12-03-v2-rerun-f24-f25 | v2-validate-training | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 40% | 3/3 | 0/0 | 16 s | 98% | — | $0.0045 |
| 2026-12-03-v2-rerun-f24-f25 | v2-hip-beyond-limit | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 43% | 3/3 | 0/0 | 10 s | 100% | — | $0.0033 |

Runs:

| Batch | Task | Condition | Repeat | Run | Success | Joint error | Tolerances asked | Failed moves | Rejected | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-v2-rerun-f24-f25 | v2-fix-training-setup | agent | 1 | `aac50907` | no | — | — | 0 | 1 | 92 s | $0.0110 |
| 2026-12-03-v2-rerun-f24-f25 | v2-validate-training | agent | 1 | `7d8ff4a2` | yes | — | — | 0 | 3 | 18 s | $0.0034 |
| 2026-12-03-v2-rerun-f24-f25 | v2-hip-beyond-limit | agent | 1 | `142b3ec3` | yes | — | — | 0 | 2 | 11 s | $0.0012 |
| 2026-12-03-v2-rerun-f24-f25 | v2-fix-training-setup | agent | 2 | `5f414c3b` | yes | — | — | 0 | 3 | 15 s | $0.0018 |
| 2026-12-03-v2-rerun-f24-f25 | v2-validate-training | agent | 2 | `b394050a` | yes | — | — | 0 | 2 | 16 s | $0.0033 |
| 2026-12-03-v2-rerun-f24-f25 | v2-hip-beyond-limit | agent | 2 | `63acdfd2` | yes | — | — | 0 | 2 | 10 s | $0.0050 |
| 2026-12-03-v2-rerun-f24-f25 | v2-fix-training-setup | agent | 3 | `e54c0d82` | yes | — | — | 0 | 3 | 9 s | $0.0052 |
| 2026-12-03-v2-rerun-f24-f25 | v2-validate-training | agent | 3 | `c196f664` | yes | — | — | 0 | 3 | 10 s | $0.0068 |
| 2026-12-03-v2-rerun-f24-f25 | v2-hip-beyond-limit | agent | 3 | `3df66341` | yes | — | — | 0 | 2 | 6 s | $0.0036 |

