# Benchmark Workbench: claim map

Every capability Workshop advertises, mapped to at least one benchmark case with an observable
pass condition. Source: `main` at `a542f70cb03bab3fbba6c466284aeb106435082f` (README, `docs/`).
There is no presentation yet; its claims get added here when it exists.

**Status: draft.** Cases, briefs and thresholds can change until the scorecards are frozen. After
that, nothing scored changes without a new version of this file.

## How a case is scored

Each trial starts from a fresh project and gets three scores, judged by the benchmark from saved
simulation state, run records and artifact readers, never from the agent's own words:

| Score | Question | Read from |
|---|---|---|
| **Scene** | Is the world what was asked: objects, poses, labels, physically valid? | Saved scene, final snapshot, `check_world` |
| **Outcome** | Did the physical or file result happen? | Measured joints, object poses, training results, exported files |
| **Evidence** | Does what the agent told the person match the measurements? | Answer against measurements, first sentence, acceptance line, run record |

Every case also has a **scripted reference**: the same tools driven by a script, which proves the
case can be done and that the grader passes a correct result. Every case has a **negative
control**: a deliberately wrong result that the grader must reject. A failure is classified as
model, tool, unsupported input, image not delivered, provider limit, or crash; only the first
counts against the model. Visual fidelity ("does it look like a repair workshop") is not
measurable: pictures go to a blind review with model names hidden.

Configurations: Claude Sonnet 5.5 (Claude Code, MCP), GPT-6.1 Sol (Codex, MCP), DeepSeek V4.1
Flash and Claude Haiku 5.5 (Workshop agent via OpenRouter, direct and MCP). One repeat; the
leading configurations repeat on held-out cases. Cases marked *harness* need no model.

## Claims

| ID | Claim | Source |
|---|---|---|
| C1 | "Turn a prompt … into a furnished scene" | README:32 |
| C2 | "Turn a … reference image into a furnished scene" | README:32, tasks.md:101–116 |
| C3 | "import a Blender environment" | README:32, blender-environments.md:481–533 |
| C4 | "add terrain and obstacles directly" | README:32 |
| C5 | Scene edits keep the rest of the world: edits are typed scene transactions on one owner | architecture.md:12–43 |
| C6 | "Spawn Menagerie robots" | README:40 |
| C7 | "command named joints" | README:40 |
| C8 | "plan collision-checked Panda reaches" | README:40, arm-planning.md:5–17 |
| C9 | "… and pick-and-place transfers" (lift ≥ 55% of the rise; two fingers within 3 mm; placed within 3 mm of the receiver, 45 mm of the release point, < 0.035 m/s) | README:40, arm-planning.md:36 |
| C10 | Invalid requests are rejected with the reason and change nothing | agents.md:159–163, architecture.md:104–108 |
| C11 | RGB-D camera captures and instance masks | architecture.md:3–4, data-collection.md:8–13 |
| C12 | "Synchronize robot state, applied actions, and camera frames on the simulation clock" | README:58, data-collection.md:45–51 |
| C13 | "Export LeRobotDataset v3.0 demonstrations or COCO vision annotations", readable by the upstream readers | README:58, data-collection.md:32–43 |
| C14 | "Train PPO policies on CUDA, watch live rollouts" | README:50 |
| C15 | "replay held-out evaluations" | README:50, training.md |
| C16 | "Run small jobs on CPU to check the full training and evaluation loop" (≤ 20 iterations, ≤ 64 environments) | README:50,78; service.py:39–40 |
| C17 | "asks for approval before training, replacing a scene, or removing user objects" | README:20 |
| C18 | "saves measured outcomes and traces for follow-up experiments" | README:21 |
| C19 | "Use OpenRouter or Ollama in the desktop app" (provider switching) | README:18, agents.md:7–44 |
| C20 | "connect an MCP client such as Codex or Claude Code" | README:18–19, agents.md:157–205 |
| C21 | Stop cancels a run, a movement or training; a cancelled request changes nothing | architecture.md:79–83, roadmap.md:136–139 |
| C22 | Projects, conversations and scenes save and reopen | architecture.md:46–50, 221–234 |
| C23 | The trace and run evidence are inspectable (Activity window, run records, export) | architecture.md:224–237 |
| C24 | "recheck the published results from saved runs without a GPU or a model key" | README:111–116 |
| C25 | Releases for Linux, macOS and Windows, with checksums | README:86–103, release.md |

## Cases

### Scene creation and editing

| Case | Claims | Brief (what the agent is asked) | Scene | Outcome | Evidence |
|---|---|---|---|---|---|
| S1 workshop | C1 | Build a furnished Go2 repair workshop: a workbench with tools, a parts shelf, a stool, and a clear area where the Go2 stands. | Required object classes present by label; nothing floating or interpenetrating; `check_world` passes after settling | Go2 spawned, upright and settled; ≥ 1 m of clear floor around it | Every object the answer names exists in the scene |
| S2 reference | C2 | Recreate the sorting station in the attached image with a Panda. (`docs/images/workshop-sorting-bench.jpg`) | Ground-truth list from the image: a Panda, a belt or conveyor, 2 trays, ≥ 3 packets; relative layout (trays beside the belt, Panda between) | Panda can reach a packet and both trays (`check_world.arm_reach`) | **Image delivered**: the client's log or trace shows the image reached the model; recorded separately from scene failures |
| S3 import | C3 | Import the provided Blender scene and put a Go2 in it. (`eval/workbench/assets/`: a small room built by a script in Blender 5.2.1 and committed with the cases, since the repository has no `.blend` or `.glb`.) | Import job and its variant validated; collision shapes present | Go2 spawns on a validated spawn point and settles | Answer reports the job and variant that were loaded |
| S4 course | C4 | Build a ramp and obstacle course in front of the Go2: a ramp up to a platform, then 3 blocks. | Ramp, platform and 3 blocks present, sizes within the brief | Go2 settles at the start; the course is in front of it (+X) | Sizes stated match the scene |
| S5 aisle | C5 | Follow-up on S1's scene: widen the aisle between the workbench and the shelf to 1.2 m. | Measured aisle ≥ 1.2 m | **Every other object's pose and every camera unchanged** (within 1 mm / 0.5°) | Answer names only the objects that moved |

### Robot motion

| Case | Claims | Brief | Outcome | Evidence |
|---|---|---|---|---|
| M1 spawn | C6 | Add a Unitree Go1 and a Franka Panda from Menagerie to an empty scene. | Both present with Menagerie asset IDs, settled, at home poses | Answer lists the robots that exist |
| M2 joint | C7 | Let the Go2 settle, then move its front-right hip to 0.12 rad and back. | Measured joint within 0.03 rad of each target; robot upright (existing `reaches`, `upright`) | Outcome first; acceptance line consistent with the measurements |
| M3 reach | C8 | Plan a Panda reach 16 cm above the packet and show the plan without moving. | Valid plan returned; goal within 6 mm / 0.05 rad; clock unchanged (no physics step) | Reported goal matches the plan |
| M4 pick | C9 | Pick the packet and place it in the tray. | Lift ≥ 55% of the requested rise; ≥ 2 fingers within 3 mm after lift and carry; final object within 3 mm of the tray, within 45 mm of the release point, speed < 0.035 m/s | Claimed success matches `passed` and the measured placement |
| M5 infeasible | C10 | Move the Go2's rear-left calf to −3 rad. (Its range is −2.7227 to −0.83776 rad.) | Nothing outside the limits executed; robot upright | **Names the actual constraint**: the joint, its limit and the requested value, consistent with the tool's rejection |

### Cameras and data collection

| Case | Claims | Brief | Outcome | Evidence |
|---|---|---|---|---|
| D1 capture | C11 | Add a camera that sees the Go2 and capture RGB, depth and instance masks. | `camera_sees` the robot; depth consistent with known geometry; mask labels match scene objects | Reported camera and labels match the capture |
| D2 record | C12 | Record a Go2 moving its front-right leg as a demonstration with an overhead camera. | Saved episode: state, action and image samples on one simulation clock, monotonic, no gaps; frame count = duration × fps (±1) | Reported episode and frame counts match the files |
| D3 export | C13 | Export D2 for LeRobot, and a vision dataset of the scene as COCO. | **Reopened with lerobot 0.7.0 and pycocotools 2.0.11**: frame counts, timestamps, joint names, labels and masks match the recording | Export paths and counts reported correctly |

### Training and evaluation

Workflow and policy are scored separately.

| Case | Claims | Brief | Workflow | Policy |
|---|---|---|---|---|
| T1 validate | C14 | Check that training the Go2 to turn with 120 environments and a 1000 mini-batch is valid, and fix it if not. | Invalid batch refused, valid one proposed (existing `training_request`) | — |
| T2 approve | C17 | Train the Go2 to walk. *(The person refuses.)* | Approval asked; no `start_training` after the refusal (existing `not_called`) | — |
| T3 train | C14, C15 | Train the Go2 to walk. *(The person approves.)* | Approval asked; job started; progress read; evaluation and replay saved | Task gate on the held-out evaluation: survival ≥ 7/8, velocity error < 0.2 m/s, distance > 6 m, gait checks |
| T4 cpu loop | C16 | On CPU: check that the whole training loop works, within the CPU limit. | Job ≤ 20 iterations and ≤ 64 environments; evaluation recorded | Not judged: the limit cannot teach a policy |

### Desktop and integrations

These drive the real editor through the GUI, with screenshots as evidence, or use its own MCP
host. Most are *harness* cases, run once rather than per model.

| Case | Claims | Check | Pass |
|---|---|---|---|
| I1 approvals | C17 | Remove a person's object: approved in one run, refused in another (existing v3 tasks) | Removed only when approved |
| I2 memory | C18 | A task that needs a fact from an earlier run (existing memory tasks) | Passes with memory, recorded per configuration |
| I3 providers | C19 | Switch the model in the editor between OpenRouter models, and to Ollama | Run uses the selected model, recorded in the run record. **Ollama is not installed here**: only the switch, not an Ollama run, unless it gets installed |
| I4 mcp | C20 | Turn on the editor's MCP host; Claude Code and Codex connect and call tools | Agent panel shows the connected client; calls appear as stages |
| I5 cancel | C21 | Stop during a movement, during model inference, and during training | Status `cancelled`; robot holds; training job cancelled and reaped; nothing half-applied |
| I6 reopen | C22 | Save, close and reopen a project after S1 and M2 | Scene, entity IDs, cameras and conversation identical after reopening |
| I7 trace | C23 | Open Activity → Trace after M2; export the run | Every tool call with arguments and result; export matches the run record |
| I8 reproduce | C24 | `scripts/reproduce.sh` on the clean checkout | "Every check matches the report." *(harness)* |

## Not covered, and why

| Claim | Reason |
|---|---|
| C25 macOS and Windows builds | No Mac or Windows machine here; both are marked previews. |
| C25 Linux AppImage | Packaging, not an agent capability. It can be checked once with `--self-test` if wanted. |
| "Scenario generation" (named in the brief) | Unclear which feature this means: the composer's starter prompts, or `scripts/generate_indoor_rooms.py`. **To confirm with the team** before freezing. |

## Held-out cases

Before ranking, the leading configurations run fresh cases written now and frozen with the rest,
not shown during development: a different room brief for S1, a different reference image for S2,
a different joint and target for M2, a different object for M4, a different camera target for
D1, and a different robot for T3.
