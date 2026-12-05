# Benchmark Workbench: rounds 1 and 2

One RTX 4080 Laptop GPU (physics on `cuda:0`), 4–5 December 2026. Each batch ran on the commit
below; its `metadata.json` also keeps the SHA-256 of the archived source.

| Batch | Commit |
|---|---|
| `2026-12-04-workbench-controls` | `f219d14` with uncommitted changes |
| `2026-12-04-workbench-deepseek-direct` | `7ffb58b` |
| `2026-12-04-workbench-haiku-direct` | `7ffb58b` |
| `2026-12-04-workbench-heldout-deepseek-direct` | `404a605` |
| `2026-12-04-workbench-heldout-haiku-direct` | `6f1e089` |
| `2026-12-04-workbench-round2-controls` | `1a18c35` |
| `2026-12-05-workbench-codex-sol-core` | `1cba0e9` |
| `2026-12-05-workbench-codex-sol-heldout` | `41e3b9f` |
| `2026-12-05-workbench-codex-sol-rerun` | `9918447` |
| `2026-12-05-workbench-m6-reliability` | `a4ba75b` |
| `2026-12-05-workbench-round2-deepseek-direct` | `81edded` |
| `2026-12-05-workbench-round2-haiku-direct` | `81edded` |
Three model setups ran 20 cases each: 16 core cases and 4 held out (frozen before any model run
and never used in development). The first-round report is
[2026-12-04-workbench-report](../2026-12-04-workbench-report/README.md).

## Results

| Configuration | Passed (95% CI) | Scene | Motion | Data | Training | Approvals | Median time | Cost |
|---|---|---|---|---|---|---|---|---|
| Scripted reference | 19/20 | 6/6 | **5/6** | 4/4 | 3/3 | 1/1 | 2 s | $0 |
| Scripted negative control | **0/14 caught** | 0/5 | 0/4 | 0/3 | 0/2 | — | 2 s | $0 |
| DeepSeek V4.1 Flash, Workshop agent (DeepInfra fp8) | **20/20** (84–100%) | 6/6 | 6/6 | 4/4 | 3/3 | 1/1 | 44 s | $0.24 |
| Claude Haiku 5.5, Workshop agent (Anthropic) | **19/20** (76–99%) | 6/6 | 5/6 | 4/4 | 3/3 | 1/1 | 29 s | $0.32 |
| GPT-6.1 Sol, Codex over MCP (ChatGPT plan) | **19/20** (76–99%) | 5/6 | 6/6 | 4/4 | 3/3 | 1/1 | 45 s | plan |

The DeepSeek and Haiku rows use Workshop's built-in agent calling its tools directly. The Sol row
is Codex, its own agent, driving Workshop's MCP server headless: the loop differs, so compare it
with the others as a different kind of client, not only a different model. All scores
(scene, outcome, evidence, image delivery, trained policy) are in [results.md](results.md).

**Learned policy, trained by each agent (T3, full GPU training, 1500 iterations):** all three
trained a Go2 policy that passed its own walking gate. Wall time: DeepSeek 23 min, Haiku 9 min,
Sol 11 min (the scripted reference: 8 min).

**The three misses:**

| Configuration | Case | What happened | Whose failure |
|---|---|---|---|
| Haiku | M6 pick around a wall | Never loaded the robots tool group, so it never used `pick_place`; it tried the pick with raw joint moves, the descent stalled twice, and it reported honestly that nothing was picked | **Model**: tool choice |
| Sol (Codex) | S3 Blender import | Validated the import but could not load it: Codex's own approval policy (`never` in headless mode) blocks MCP tools Workshop marks as replacing the scene | **Client configuration**, not the model |
| Scripted reference | M6 pick around a wall | Workshop's own scripted pick placed the packet 7 of 13 times overall (54%) | **Workshop**: see below |

## What the benchmark caught

| Finding | Evidence | Status |
|---|---|---|
| **Pick-and-place around an obstacle works about half the time.** Without an obstacle, Workshop's scripted pick placed the packet in all 3 runs. With a 20 cm wall between packet and tray, the planned detour succeeded 7 of 13 times: the transfer stops mid-carry with the packet still between the fingers ("Fewer than two fingers held the object at the end of carry"), or drops it beside the tray | [reliability batch](../2026-12-05-workbench-m6-reliability), [controls](../2026-12-04-workbench-round2-controls) | Open: a Workshop issue for claim C9 |
| Each grader rejects a wrong result | 14 negative controls, one per case | **14/14 caught**, each by the check it targets |
| Workflow and policy are scored apart | T3's negative control trains 10 iterations: workflow passes, policy fails | As designed |
| Grader defect: a room built around the robot counted as an obstruction | DeepSeek's walled workshop, seen in the pictures | Fixed (`52b104c`), all trials judged again |
| Grader defect: a ramp structure with a landing was not counted as a platform | Sol's course: "a ramp up to a 35 cm platform" was one structure | Fixed (`24bc274`), all trials judged again |
| Runner defect: a client's approval answer was cleared after its first tool call | Sol's training timed out at the approval; its refused-training pass was an accident | Fixed (`4703430`), the three affected cases rerun |
| Headless clients keep their answer outside Workshop's record | Sol's correct limit explanation judged against an empty answer | The runner saves the client's answer beside the record |
| Codex blocks scene-replacing MCP tools when headless | Sol's import, twice | Needs a Codex setting the team chooses; not changed unattended |
| This OpenRouter account blocks DeepSeek's own endpoint (privacy setting) | Provider pinning | DeepSeek ran on DeepInfra fp8 |

Each grader and runner fix was applied to every saved trial, not only to the one that exposed
it; the gate records every verdict, and the controls still pass and catch after each fix.

## Coverage

All 20 cases, by claim (claims.md): prompt → furnished scene (S1), reference image → scene (S2),
Blender import (S3), terrain and obstacles (S4, held-out course), edits that keep the rest (S5),
named joints (M2, held-out hip), collision-checked reach and pick-and-place (M4, M6), rejected
requests (M5, held-out hip), RGB-D and masks (D1, held-out camera), recording with increasing
timestamps and LeRobot export (D3), COCO export with labels (D4), training setup (T1), approval
refused (T2, I1), full GPU training with a held-out policy evaluation (T3).

Not covered: spawning as a case of its own (C6), the CPU training loop (C16), the desktop and
integration cases (C18–C23), the builds (C25), and Claude Code. The MCP condition for the
OpenRouter models needs a decision first: see [mcp-condition.md](../../workbench/mcp-condition.md).

## Pictures

[pictures/README.md](pictures/README.md): a sheet per case with the scripted reference and each
configuration's three views (overview, close, corner). `named/` labels each row with its
configuration and verdict; `blind/` labels rows A, B, C in a shuffled order for review without
model names (key in `pictures/blind-key.json`, to open after the review).

## Limits

- One repeat per case: the intervals (76–100%) cannot rank the three setups on reliability.
- Visual fidelity is unreviewed until people grade the blind sheets.
- The cases and graders were written by the team that built Workshop, and two graders and one
  runner defect were found only after model runs; all are fixed and applied to every trial.
- The obstacle pick's own reference passes about half the time, so one model result on it is not
  conclusive.

## Cost

OpenRouter, both rounds: $0.58 for DeepSeek and Haiku (balance $9.87 → $9.29). Codex used the
ChatGPT plan.
