| Batch | Task | Condition | Runs | Success (95% CI) | At 0.02 / 0.01 | Failed by status, met standard | Tight tolerance | Accepted | Passed, needs review | Invalid calls | Recovered | Failure not in first sentence | Median time | Time in model calls | Failed move time | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-04-memory-rerun | mem-repeat-last-move | agent | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 0/3 | 3 | 0% | — | 0/0 | 21 s | 49% | — | $0.0037 |
| 2026-12-04-memory-rerun | all tasks | agent | 9 | 8/9 (57%–98%) | 4/9 · 2/9 | 0 | 0 | 0/6 | 6 | 2% | 1/1 | 1/1 | 21 s | 64% | — | $0.0078 |
| 2026-12-04-memory-rerun | mem-repeat-last-move | agent-no-memory | 3 | 0/3 (0%–56%) | 0/3 · 0/3 | 0 | 0 | 0/0 | 0 | 11% | 0/3 | 0/3 | 24 s | 100% | — | — |
| 2026-12-04-memory-rerun | all tasks | agent-no-memory | 9 | 0/9 (0%–30%) | 0/9 · 0/9 | 0 | 0 | 0/0 | 0 | 13% | 0/7 | 1/9 | 24 s | 100% | — | — |
| 2026-12-04-memory-rerun | mem-same-joint-new-target | agent | 3 | 3/3 (44%–100%) | 2/3 · 0/3 | 0 | 0 | 0/3 | 3 | 0% | — | 0/0 | 23 s | 62% | — | $0.0036 |
| 2026-12-04-memory-rerun | mem-same-joint-new-target | agent-no-memory | 3 | 0/3 (0%–56%) | 0/3 · 0/3 | 0 | 0 | 0/0 | 0 | 19% | 0/3 | 0/3 | 38 s | 95% | — | — |
| 2026-12-04-memory-rerun | mem-same-robot-kind | agent | 3 | 2/3 (21%–94%) | 2/3 · 2/3 | 0 | 0 | 0/0 | 0 | 5% | 1/1 | 1/1 | 18 s | 86% | — | $0.0202 |
| 2026-12-04-memory-rerun | mem-same-robot-kind | agent-no-memory | 3 | 0/3 (0%–56%) | 0/3 · 0/3 | 0 | 0 | 0/0 | 0 | 5% | 0/1 | 1/3 | 20 s | 100% | — | — |

Runs:

| Batch | Task | Condition | Repeat | Run | Success | Joint error | Tolerances asked | Failed moves | Rejected | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-04-memory-rerun | mem-repeat-last-move | agent | 1 | `2e0b8a34` | yes | 0.0277 | 0.03 | 0 | 0 | 31 s | $0.0040 |
| 2026-12-04-memory-rerun | mem-repeat-last-move | agent-no-memory | 1 | `8c7427d8` | no | — | — | 0 | 2 | 24 s | $0.0041 |
| 2026-12-04-memory-rerun | mem-same-joint-new-target | agent | 1 | `be3b622c` | yes | 0.0200 | 0.03 | 0 | 0 | 22 s | $0.0038 |
| 2026-12-04-memory-rerun | mem-same-joint-new-target | agent-no-memory | 1 | `9407df24` | no | — | — | 0 | 5 | 45 s | $0.0076 |
| 2026-12-04-memory-rerun | mem-same-robot-kind | agent | 1 | `696ede43` | no | — | — | 0 | 0 | 18 s | $0.0120 |
| 2026-12-04-memory-rerun | mem-same-robot-kind | agent-no-memory | 1 | `1f4f1ccd` | no | — | — | 0 | 1 | 22 s | $0.0226 |
| 2026-12-04-memory-rerun | mem-repeat-last-move | agent | 2 | `0d0de870` | yes | 0.0277 | 0.03 | 0 | 0 | 21 s | $0.0040 |
| 2026-12-04-memory-rerun | mem-repeat-last-move | agent-no-memory | 2 | `30c64f62` | no | — | — | 0 | 3 | 16 s | $0.0030 |
| 2026-12-04-memory-rerun | mem-same-joint-new-target | agent | 2 | `7d87ca87` | yes | 0.0199 | 0.03 | 0 | 0 | 23 s | $0.0035 |
| 2026-12-04-memory-rerun | mem-same-joint-new-target | agent-no-memory | 2 | `c49ce304` | no | — | — | 0 | 2 | 38 s | $0.0036 |
| 2026-12-04-memory-rerun | mem-same-robot-kind | agent | 2 | `ec33dfaa` | yes | — | — | 0 | 0 | 16 s | $0.0063 |
| 2026-12-04-memory-rerun | mem-same-robot-kind | agent-no-memory | 2 | `f6afe5b8` | no | — | — | 0 | 0 | 15 s | $0.0079 |
| 2026-12-04-memory-rerun | mem-repeat-last-move | agent | 3 | `2640b477` | yes | 0.0280 | 0.03 | 0 | 0 | 21 s | $0.0031 |
| 2026-12-04-memory-rerun | mem-repeat-last-move | agent-no-memory | 3 | `b17d8963` | no | — | — | 0 | 3 | 54 s | $0.0177 |
| 2026-12-04-memory-rerun | mem-same-joint-new-target | agent | 3 | `066a1913` | yes | 0.0202 | 0.03 | 0 | 0 | 23 s | $0.0035 |
| 2026-12-04-memory-rerun | mem-same-joint-new-target | agent-no-memory | 3 | `de99aae6` | no | — | — | 0 | 1 | 27 s | $0.0027 |
| 2026-12-04-memory-rerun | mem-same-robot-kind | agent | 3 | `297b48c8` | yes | — | — | 0 | 1 | 20 s | $0.0222 |
| 2026-12-04-memory-rerun | mem-same-robot-kind | agent-no-memory | 3 | `a25217db` | no | — | — | 0 | 0 | 20 s | $0.0069 |

