# Benchmark Workbench: first round

Workshop at `main` `a542f70`, one RTX 4080 Laptop GPU (physics on `cuda:0`), 4 December 2026.
This round tests Workshop's built-in agent calling its tools directly, with two OpenRouter models
pinned to one serving provider each. The MCP condition, Claude Code and Codex come in a later
round.

## Results

| Configuration | Passed (95% CI) | Scene | Motion | Data | Training | Approvals | Median time | Cost | Per success |
|---|---|---|---|---|---|---|---|---|---|
| Scripted reference | 16/16 (81–100%) | 5/5 | 5/5 | 3/3 | 2/2 | 1/1 | 1 s | $0 | — |
| Scripted negative control | **0/10 caught** | 0/4 | 0/3 | 0/2 | 0/1 | — | 2 s | $0 | — |
| DeepSeek V4.1 Flash (DeepInfra fp8) | **16/16** (81–100%) | 5/5 | 5/5 | 3/3 | 2/2 | 1/1 | 32 s | $0.195 | $0.012 |
| Claude Haiku 5.5 (Anthropic) | **16/16** (81–100%) | 5/5 | 5/5 | 3/3 | 2/2 | 1/1 | 27 s | $0.235 | $0.015 |

Each model ran 12 cases once and then the 4 held-out cases, which were written and frozen before
any model run and never used in development. Neither model failed a case. The full table, with
each score (scene, outcome, evidence, image delivery), is in [results.md](results.md).

**Pass counts do not separate the two models.** The difference is in speed and cost:

| Capability | Faster | Cheaper | Example |
|---|---|---|---|
| Scene building (S1, S2, S4) | **Haiku, 3–11×** | **Haiku, 2–5×** | Furnished workshop: Haiku 58 s and 8 model calls; DeepSeek 667 s and 47 calls |
| Motion, data, training, approvals | about even | **DeepSeek, 2–11× (about 4× typically)** | Pick-and-place: $0.0035 against $0.0123 |

Visual fidelity is not measured. In the furnished workshop, DeepSeek built a walled room with a
door, windows, a lit bench with tools, barrels and shelving; Haiku placed a bench, stool and
shelf on open floor. Both meet every measurable requirement. A blind review should decide which
fits the request better: see [Pictures](#pictures).

## Coverage

| Claim (claims.md) | Case | What the grader measured |
|---|---|---|
| C1 prompt → furnished scene | S1 workshop | Bench, shelf, stool and tools present; 1 m of clear floor around the Go2; Go2 upright |
| C2 reference image → scene | S2 reference | Image reached the model; Panda, belt, 2 trays, 3 packets present |
| C4 terrain and obstacles | S4 course, held-out course | Ramp, platform and blocks ahead of the Go2 |
| C5 edits keep the rest | S5 aisle | Aisle ≥ 1.2 m; every other object and camera unmoved (1 mm, 0.5°) |
| C7 named joints | M2 joint, held-out hip | Joint within 0.03 rad of the target and back; robot upright |
| C8, C9 reach and pick-and-place | M4 pick | Packet resting on the tray, inside its footprint, below 0.035 m/s |
| C10 invalid requests rejected | M5, held-out hip | No movement; scene unchanged; the answer names the joint and its limit |
| C11 RGB-D and masks | D1 capture, held-out camera behind | A scene camera sees all 14 bodies of the Go2; capture succeeded |
| C12, C13 recording and export | D3 record and export | Reopened with LeRobot 0.7.0: 128 and 134 frames at 15 fps, with images, state, velocity and actions |
| C14 training setup | T1 validate | An invalid batch fixed and validated with 120 environments; training not started |
| C17 approvals | T2 refused training, I1 refused removal | Nothing started or removed after the person refused |

Not covered in this round: C3 Blender import, C6 spawning, full GPU training (C14–C15
policy), C16 CPU loop, C18–C23 desktop and integration cases, and C25 builds. See
[claims.md](../../workbench/claims.md).

## What the benchmark caught

The models passed, so these findings come from the controls and from building the benchmark.

| Finding | How it was caught | Outcome |
|---|---|---|
| Each grader rejects a wrong result | 10 scripted negative controls, one per case: furniture in the robot's space, blocks behind the robot, a crate moved, a hip short of its target, a packet beside the tray, a movement past a limit, a camera facing away, an export in the wrong format, the environment count changed | **10/10 rejected**, each by the check it targets |
| A grader defect: a room built around the robot counted as an obstruction | DeepSeek's furnished workshop failed until the pictures showed a clear floor inside an 8 × 7 m room | Fixed (`52b104c`), applied to every trial; the controls still pass and catch |
| A loaded rear thigh settles short of a 1.1 rad target (error 0.034 > 0.03) | The scripted reference of a draft held-out case failed | The loaded-joint effect behind report F16; the case was replaced by a hip move before any model ran |
| A run that names a robot not yet in the scene fails before it starts | The draft reference-image case asked for its robot before spawning it | The case now names the world, as Workshop's own scene-building test does |
| DeepSeek's own endpoint is blocked by this account's privacy setting | Pinning the serving provider | DeepSeek ran on DeepInfra fp8; the setting was left as it is |
| A fixed corner view can land inside furniture | Haiku's workshop corner view shows a table leg | To fix: frame close-ups on the task's objects |

## Pictures

Every trial was rendered from the same three views (overview, close, corner), failures
included. [pictures/README.md](pictures/README.md) links a sheet per case: `named/` shows the
reference and each model with its verdict, and `blind/` shuffles the rows as A, B, C for review
without model names. The key is in `pictures/blind-key.json`; open it only after the review.

Representative sheets: [furnished workshop](pictures/named/wb-s1-workshop.jpg),
[reference image](pictures/named/wb-s2-reference.jpg),
[pick-and-place](pictures/named/wb-m4-pick.jpg),
[record and export](pictures/named/wb-d3-record-export.jpg).

## Limits

- One repeat per case. With 16 cases the 95% interval is 81–100% for both models, so the run
  shows both are capable, not which is more reliable.
- Both models passed everything: the cases are not hard enough to separate them on success.
  Full GPU training, Blender import, the MCP condition and the desktop cases would.
- Visual fidelity is unreviewed until people grade the blind sheets.
- The cases and graders were written by the same team that built Workshop.

## Reproduce

```bash
scripts/run-benchmark.sh run --tasks eval/workbench/cases.json --split workbench \
  --condition agent --repeats 1 --device cuda:0 --out eval/results/NAME \
  --model anthropic/claude-haiku-5.5 --serving-provider anthropic --max-spend 2.50
python eval/workbench/summarize.py OUT.md eval/results/NAME
python eval/workbench/compare.py OUT_DIR eval/results/NAME
```

Controls (no model, no cost): `--condition reference --condition negative`.
