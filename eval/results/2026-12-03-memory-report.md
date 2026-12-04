| Batch | Task | Condition | Runs | Success (95% CI) | At 0.02 / 0.01 | Failed by status, met standard | Tight tolerance | Accepted | Passed, needs review | Invalid calls | Recovered | Failure not in first sentence | Median time | Time in model calls | Failed move time | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-memory | mem-repeat-last-move | agent | 3 | 3/3 (44%–100%) | 0/3 · 0/3 | 0 | 0 | 0/3 | 3 | 0% | — | 0/0 | 22 s | 51% | — | $0.0035 |
| 2026-12-03-memory | all tasks | agent | 9 | 9/9 (70%–100%) | 6/9 · 3/9 | 0 | 0 | 0/6 | 6 | 2% | 1/1 | 0/0 | 20 s | 56% | — | $0.0042 |
| 2026-12-03-memory | mem-repeat-last-move | agent-no-memory | 3 | 0/3 (0%–56%) | 0/3 · 0/3 | 0 | 0 | 0/0 | 0 | 0% | — | 1/3 | 58 s | 99% | — | — |
| 2026-12-03-memory | all tasks | agent-no-memory | 9 | 0/9 (0%–30%) | 0/9 · 0/9 | 0 | 0 | 0/0 | 0 | 1% | 0/2 | 3/9 | 58 s | 97% | — | — |
| 2026-12-03-memory | mem-same-joint-new-target | agent | 3 | 3/3 (44%–100%) | 3/3 · 0/3 | 0 | 0 | 0/3 | 3 | 0% | — | 0/0 | 20 s | 56% | — | $0.0038 |
| 2026-12-03-memory | mem-same-joint-new-target | agent-no-memory | 3 | 0/3 (0%–56%) | 0/3 · 0/3 | 0 | 0 | 0/0 | 0 | 11% | 0/2 | 0/3 | 17 s | 88% | — | — |
| 2026-12-03-memory | mem-same-robot-kind | agent | 3 | 3/3 (44%–100%) | 3/3 · 3/3 | 0 | 0 | 0/0 | 0 | 4% | 1/1 | 0/0 | 16 s | 83% | — | $0.0052 |
| 2026-12-03-memory | mem-same-robot-kind | agent-no-memory | 3 | 0/3 (0%–56%) | 0/3 · 0/3 | 0 | 0 | 0/0 | 0 | 0% | — | 2/3 | 70 s | 97% | — | — |

Runs:

| Batch | Task | Condition | Repeat | Run | Success | Joint error | Tolerances asked | Failed moves | Rejected | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03-memory | mem-repeat-last-move | agent | 1 | `c1aeb788` | yes | 0.0277 | 0.03 | 0 | 0 | 22 s | $0.0035 |
| 2026-12-03-memory | mem-repeat-last-move | agent-no-memory | 1 | `0595c140` | no | — | — | 0 | 0 | 50 s | $0.0268 |
| 2026-12-03-memory | mem-same-joint-new-target | agent | 1 | `93bdf534` | yes | 0.0199 | 0.03 | 0 | 0 | 49 s | $0.0048 |
| 2026-12-03-memory | mem-same-joint-new-target | agent-no-memory | 1 | `6a4f5e15` | no | — | — | 0 | 0 | 17 s | $0.0039 |
| 2026-12-03-memory | mem-same-robot-kind | agent | 1 | `1137d3d7` | yes | — | — | 0 | 1 | 16 s | $0.0064 |
| 2026-12-03-memory | mem-same-robot-kind | agent-no-memory | 1 | `53af6058` | no | — | — | 0 | 0 | 68 s | $0.0076 |
| 2026-12-03-memory | mem-repeat-last-move | agent | 2 | `7d368836` | yes | 0.0277 | 0.03 | 0 | 0 | 19 s | $0.0030 |
| 2026-12-03-memory | mem-repeat-last-move | agent-no-memory | 2 | `5c206bf0` | no | — | — | 0 | 0 | 58 s | $0.0286 |
| 2026-12-03-memory | mem-same-joint-new-target | agent | 2 | `28fccb70` | yes | 0.0199 | 0.03 | 0 | 0 | 20 s | $0.0030 |
| 2026-12-03-memory | mem-same-joint-new-target | agent-no-memory | 2 | `f06c399d` | no | — | — | 0 | 1 | 20 s | $0.0045 |
| 2026-12-03-memory | mem-same-robot-kind | agent | 2 | `620ae2ad` | yes | — | — | 0 | 0 | 24 s | $0.0055 |
| 2026-12-03-memory | mem-same-robot-kind | agent-no-memory | 2 | `4619a700` | no | — | — | 0 | 0 | 70 s | $0.0323 |
| 2026-12-03-memory | mem-repeat-last-move | agent | 3 | `344b8b47` | yes | 0.0280 | 0.03 | 0 | 0 | 23 s | $0.0040 |
| 2026-12-03-memory | mem-repeat-last-move | agent-no-memory | 3 | `5b4bbc29` | no | — | — | 0 | 0 | 70 s | $0.0260 |
| 2026-12-03-memory | mem-same-joint-new-target | agent | 3 | `abb3b30e` | yes | 0.0199 | 0.03 | 0 | 0 | 20 s | $0.0036 |
| 2026-12-03-memory | mem-same-joint-new-target | agent-no-memory | 3 | `769adef2` | no | — | — | 0 | 1 | 13 s | $0.0063 |
| 2026-12-03-memory | mem-same-robot-kind | agent | 3 | `a42f4181` | yes | — | — | 0 | 0 | 16 s | $0.0038 |
| 2026-12-03-memory | mem-same-robot-kind | agent-no-memory | 3 | `2c91f01d` | no | — | — | 0 | 0 | 83 s | $0.0221 |

