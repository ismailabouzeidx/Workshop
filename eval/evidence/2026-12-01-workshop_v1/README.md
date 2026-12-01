# Evidence: workshop_v1 manual session, 2026-12-01

Raw files copied unchanged from the project folder `~/Documents/Workshop/workshop_v1/.workshop/`.
They back the failures listed in [the Failure Matrix](../../../docs/failure-matrix.md).

| File | What it holds | Trace detail |
|---|---|---|
| `conversation.json` | Turns 1–12 of a manual session: each prompt, the agent's final answer, and a summary line such as "14 tool calls · 1 rejected" | Text only. Turns 1–10 ran before run records existed, so they have **no tool calls, arguments or costs**; turns 11 and 12 have the run records below. |
| `runs/9c516751-dc98-4ea3-9623-c26b14fc2b4e.json` | Turn 11, the B3 run: every model call (time, tokens, cost), every tool call (arguments, result, status, time) and the final scene state | Full run record, format `RunRecord` version 1 |
| `runs/05e26b73-fdcf-4519-8c85-47e805d266a2.json` | Turn 12, a smaller hip move (0.05 rad) and back | Full run record, format `RunRecord` version 1 |

## Conditions

- Model: `deepseek/deepseek-v4.1-flash-1017` via OpenRouter. The B3 record stores the model itself; for turns 1–10 it comes from the Workshop settings at the time.
- Physics: mjlab on `cpu`, timestep 1/240 s. Camera capture and training are unavailable on CPU.
- Code: turns 1–10 ran on `main` at `2c319a3`. Turn 11 (B3) used the run-instrumentation code committed minutes later as `7d464f8`. Turn 12 used `748f734` plus the uncommitted summary-wording fix (F1), which is why its summary says "reached its joint target" instead of "verified".
- Context: Workshop sends a project's last six turns with each new task. Turn 11 was sent turns 5–10; turn 12 was sent turns 6–11, so it saw turn 11's answer, including its tolerance and its "tug-of-war" explanation. The run records do not yet store which turns were sent.
- Scene: ground plane + Unitree Go2 (`go2_1`); turns 4–6 added a camera, stairs, five hurdles and a Go1.

## Turn index (`conversation.json`)

Summary lines keep the wording of the time. "Physical movement verified" meant only that the
joint reached its target; the summary now says exactly that (Failure Matrix F1). Details of
turns 1–10 beyond the summary lines come from the agent's own answers, not from a record.

| Turn | Prompt (short) | Summary line | Failure Matrix |
|---|---|---|---|
| 1 | Which tools and robots are available? | 3 tool calls | — |
| 2 | Inspect the scene, clock and contacts | 2 tool calls | — |
| 3 | Move the Go2's front-right hip to 3 rad | 4 tool calls · 1 physical movement verified | F1, F3 |
| 4 | Add a camera | 12 tool calls | F6, F8 |
| 5 | Build stairs and low obstacles, settle, still on four feet? | 14 tool calls · 1 rejected | F5 |
| 6 | Spawn a Go1, select it, show its joint limits | 5 tool calls | F8 |
| 7 | List training tasks, validate Go1 walking (128 × 24, minibatch 1024) | 4 tool calls · 1 rejected | F7 |
| 8 | Validate again with minibatch 1000 | 7 tool calls · 2 rejected | F4 |
| 9 | What did you change and which actions failed? | 2 tool calls | F5 |
| 10 | Find Unitree humanoids, let me choose, download | 5 tool calls | — |
| 11 | B3: settle, FR hip to 0.08 rad, return (run `9c516751`) | 5 tool calls · 1 physical movement verified. 1 movement did not succeed. | F2, F3, F9 |
| 12 | Settle, FR hip to 0.05 rad and back (run `05e26b73`) | 7 tool calls · 1 rejected · 1 movement reached its joint target. 1 movement did not succeed. | F2, F3, F9, F10 |

Turn 11 (B3) prompt: "Let the Go2 settle, move its front-right hip to 0.08 radians, then return it
to its starting target and report the measured results."

Turn 12 prompt: "Let the Go2 settle, then move its front-right hip to 0.05 radians and back."

