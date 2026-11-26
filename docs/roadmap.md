# Workshop development roadmap

Each numbered increment should be a small, reviewable commit with an appropriate
check. Finish its behavior before adding the next layer. Future phases below are
design direction, not features already implemented.

## Phase 1 — Simulator and viewport

Implemented: a real mjlab drop scene, fixed-step owner thread, immutable physical
state, play/pause/step/reset, a native Qt/OpenGL scene workspace with compact Entities and
on-demand inspection, command validation, request cancellation isolation, and a
Linux application launcher. Desktop integration checks exercise actual GPU
physics through the editor's controls.

Also implemented: separate saved scene/live state contracts, scene/episode
identity, preservation of last valid evidence on runtime faults, and explicit
reset/retry behavior.

Workshop opens into a draft chat. The first message creates its project and sidebar
entry. The native workspace also supports explicit Create/Open actions, versioned
project files, atomic scene saves, unsaved-edit prompts and restoration of saved
scenes and the robot ID allocator. Opening a project creates one fresh session. Reopened Go2 projects are
verified against real native rendering and mjlab contact/settling behavior.

Remaining foundation increment: package the native application with a
reproducible Python runtime after selecting supported platforms and the CUDA
distribution strategy.

Gate: real physics and collisions work; pause/resume preserves state; reset is
reproducible; failures and disconnected clients cannot silently corrupt the
session. Viewport and physics agree on units, frames, and object identity.

## Phase 2 — Menagerie and robot spawning

Implemented in separate commits: pinned original Go2 MJCF/meshes with license,
full articulated body rendering, versioned paused Spawn/Remove through a
transactional compiled-world rebuild, stable entity IDs, and a torque-limited
home-pose hold. Successful edits reset the episode to saved poses.

Verified: gravity, four-foot contact, joint/motor limits, preserved source
physical properties, articulated reset, multiple instances, native Spawn/Remove,
and agreement between every physical link and the rendered model. A native
screenshot with the settled robot is included in the README.

Gate passed for Go2. Go1 now joins the allowlisted catalog with original meshes,
position-actuator gains and force limits, delegated to mjlab's XML actuator adapter.
Source fidelity and real gravity/contact are checked. Grow the catalog one verified
model/controller at a time. Go2's hold uses the source-motor PD adapter.

Robot discovery now delegates to `robot_descriptions`: metadata search, native
human selection before download, pinned immutable packages and source licenses.
Compatible floating-base position-actuated models can join the installed catalog
and use the existing Spawn boundary. Fixed-base and other actuator adapters remain
future increments; downloading never advertises a new learning task or balance
policy. The G1 integration check covers source fidelity, gravity/contact/reset and
the native viewport, rather than learned humanoid locomotion.

## Phase 3 — Robot actions and observations

Implemented: named Go2 joint-position goals in radians, scene/episode identity
validation, source joint/motor limits, Ruckig reference trajectories, mjlab PD
execution, and native joint controls. The shared session/API reports measured
joint state, reference targets, operation IDs and lifecycle, cancellation, and
simulation-time deadlines. Pausing freezes actions; reset restores home gains
and poses. Invalid and conflicting requests preserve the world.

Verified: a loaded Go2 hip moves through real physics, reaches its target within
tolerance, and resets. Native controls and scripted clients use the same path.
Calibrated mjlab RGB-D frame captures now share the owner boundary and retain
scene/episode/step identity. Continuous sensor recording and vision-model input
remain separate increments.

Gate: a human or scripted client can command and observe a repeatable physical
movement. Invalid targets or parameters fail without corrupting the world.
No model is needed to establish this behavior.

## Agent workflow foundation — implemented

Workshop supplies the environment/action harness. The scripted runner is its
reference client; model policies will use the same contracts.

The native workspace opens in Agent with an introductory task prompt and a live
scene preview. Scene navigation opens the larger viewport and entity rail using
the same owner. Starter prompts never execute automatically, and Activity exposes
existing run evidence and artifacts. A Go2 project template makes the flow available directly.
A typed engine-independent environment port injects the existing session into
a LangGraph reference workflow: inspect, settle, reach, return, verify.
The UI exposes configuration, progress, actual tool traces, physical evidence,
Stop, and run export. Inspect tools reveals the harness contracts, schemas, live
availability, and source joint limits without changing the world. The reference profile remains available as a local scripted baseline.

Verified: two complete native GPU runs with measured reach/return success and
four world contacts; Stop cancels the third movement and pauses without reset.
Capability rejection, stale episodes, tool failure, repeat execution, and
shutdown are tested. Movement tools use actual physical execution. Explicit scene
editing tools reset saved poses through transactional owner rebuilds and report
the resulting identity; they do not count as physical movements.

Gate passed for a local scripted workflow. A language client now uses the same
harness (see Phase 5). The recorder uses mjlab's calibrated camera sensor on the simulation clock. A second simulator adapter remains open.
The task report is deliberately distinct from a demonstration dataset.

## Phase 4 — Motion planning and demonstrations

The purpose is demonstration data for training vision-language-action (VLA)
policies. A motion planner produces many varied, collision-free executions of a
task, for example reaching, picking and placing the task's objects. Their camera
frames, joint states and actions are recorded as a dataset.

1. Plan one concrete movement on the selected robot and scene.
2. Validate and execute its trajectory through the verified action path.
3. Record observations and applied actions at control time with episode metadata.
4. Replay the recording and verify action/frame/timing interpretation.
5. Record camera frames alongside, as the selected VLA approach requires.
6. Generate many planned demonstrations with varied object poses and scenes, and
   save them in an established dataset format (for example LeRobot's) for VLA
   training.

The first two steps have been verified on the Panda with a biscuit packet and a
calibration weight. SciPy solves fingertip poses, OMPL plans around obstacles and
Ruckig feeds the physical action executor. Each transfer reports its measured
phase outcomes. Data collection records control-rate state, actuator inputs and synchronized
camera samples. Saved episodes export to LeRobotDataset v3.0 or COCO. The remaining
training gate is a varied demonstration corpus and a policy trained and evaluated on it.
[Data collection](data-collection.md). [Arm planning and pick tools](arm-planning.md)

## Phase 5 — Agent integration

Implemented: a project sidebar, persistent project conversations beside the live scene,
OpenRouter by default with remembered system-keyring credentials, native Ollama setup,
language prompts, LangChain's agent/tool
loop, initial tool discovery, capability-filtered bindings, actual arguments/results
in the trace, physical movement completion feedback, and bounded simulation waits.
The reference workflow remains available for comparison. Agents share the existing
owner and executor; no second world or replacement motion implementation is used.

Verified with explicit model/HTTP fixtures: framework tool selection, the native
Ollama SDK, real GPU reach/return from the prompt UI, unsuccessful movement feedback,
Stop during movement/inference, invalid requests, stale episodes, missing capabilities,
and bounded call counts. A live local Ollama `qwen3:1.7b` model also received the
exact Go2 walking prompt, discovered the catalog and started the real learning
worker. Its model turn completed while PPO continued independently.

The live training-tool handoff gate passed. Further language tasks need their own
measured physical verification and comparison with the reference workflow.
Keep `completed` distinct from physical movement success and model task claims.
Grow the catalog only with physically verified capabilities. Add a VLA/policy adapter
when a selected task requires continuous robot output and the referenced paper is available.

## Phase 6 — Learning and evaluation

Implemented: configured mjlab Go2/Go1 flat/rough walking and stair tasks, RSL-RL PPO, typed
start/status/list/cancel actions, an independent headless worker, native progress,
library checkpoints/configuration, held-out baseline/learned evaluation and native
replay of measured physical poses, and a native live view of one training robot
through mjlab's recorder hooks. UUIDs, world/robot/run identity, seeds, budgets,
library versions and checkpoint hashes tie the evidence to its experiment.

Verified: real GPU smoke training, checkpoint changes, evaluation failure detection,
cancellation/reaping, reopening records, native replay and the live Ollama handoff.
Training completion is separate from passing the walking gate. The gate rejects
stationary policies, falls and low-body dragging; learned locomotion requires
held-out measurements and visual inspection.

The forward-walking gate passed with all eight held-out episodes surviving,
0.479 m/s measured speed and 9.51 m mean forward travel. Native inspection
confirmed a stepping gait with the torso clear of the ground. See
[the measured run](training-verification.json).

Training tasks are JSON specs over mjlab's own terms and checked math expressions.
The built-in walking specs reproduced the earlier hand-written recipe exactly, then
gained two gait rewards once the gates judged each foot on its own.

Each task now defines its own evaluation, and preflight checks a spec on real
environments before training. Agents can write custom specs.

- **Tasks.** Go2 walking, turning in place, standing up after a fall, jumping and
  pushing a ball each trained from scratch and passed their gates. The ball resists
  rolling: a first policy kicked a frictionless ball once and followed it.
- **Objects.** Tasks can add movable objects with real Poly Haven looks; the ball is
  a real football.
- **Videos.** Every finished job films its evaluation at 50 fps over a floor grid,
  for export.
- **Robots.** Body plans are read from each robot's own model, so any quadruped
  trains every quadruped task. Menagerie's ANYmal C and Spot learned `walk`. Spot
  needed 2 ms physics steps for its soft feet, a rule for the shins its pads bottom
  out on, and gait rewards: its earlier runs crouched, slid on its shins and limped.

See [the task record](task-verification.json).

- **Training variety.** Randomness only where the user's request puts it: mjlab's
  per-episode events (friction, mass, pushes), terrain patches drawn from ranges, and
  training across a generated world's variants. Each job reports what it randomized.
  Verified on the GPU.
- **Outside agents.** Every tool is served over MCP, and a connected agent such as
  Claude Code drives training as the built-in agent does. A tool's question to the
  person goes to that agent's user. Driven this way, a Go2 learned `jump` in 400
  iterations (3.3 min).
- **Seeing the motion.** Reports come with pictures for image-capable models. A
  finished job adds twelve frames of its test and twelve of its middle second. A
  running job adds frames of one training robot's last 12 s and of its latest second,
  so an agent can cancel an attempt that games the numbers before the gate would. A
  G1 spinning in place scored body-frame speed while going nowhere; the frames show it.

Next (open items as of 2026-11-13):

- **Teacher-student training.** RSL-RL 5.0.1 already ships `Distillation` and its
  runner. A request names a finished job as the teacher; the task gains a `student`
  observation group of what a real robot senses (joints, IMU, later a camera); the
  student, optionally recurrent, is evaluated by the same gate and pictures. Today's
  walking policies read the body's exact velocity and terrain policies a perfect
  height scan, so a real robot needs this step. Proof: a blind Go2 student of a
  height-scan teacher passes the rough-terrain gate.
- **G1 walking on today's tasks.** October's spec, rerun for 3,000 iterations, stands
  but spins in place (0.58 m in 20 s). A continuation with a stronger, tighter heading
  reward was stopped at iteration 200 to free the GPU.
- **Training across world variants end to end.** Built and checked standing, never
  trained with several train seeds.
- **The gate's measures as training metrics.** Distance, speed error and swing time
  are measured only at the end; logged during training, cheating shows as numbers too.
- **Reports on the CPU.** Training tools, even read-only `training_report`, are off on
  a CPU device. The final rollout pictures' time captions are too small to read.
- **Presentation.** Replay a trained run in the editor's 3D view (replays and videos
  use the MuJoCo look at 720p), and a view of a whole training grid of robots.
- **The robustness campaign.** Ten diverse prompts, reviewed from the agent's and the
  user's side, queued in the training worktree and never run.

- **Humanoids.** G1 and Booster T1 get biped plans, and the walking task extended
  for bipeds trains them: the agent taught the G1 to walk 0.5 m/s in three attempts
  (6,000 iterations, 2.6 h on a laptop GPU), well short of mjlab's own 30,000. Its
  arms stay raised, since nothing yet asks for a natural arm swing. Booster T1
  passes training startup, and its walking performance still needs evaluation.
- **Task-specific skills.** The pinned Menagerie catalog includes training support for
  torque-driven models such as H1. Its walking policy still needs a task and evaluation.
  Fixed-base arms with grasping fingers train the `place` task since
  2026-11-16: a Panda learns to grip and lift (a 4 cm cube to 0.225 m at 800 iterations; a
  lemon by iteration 300), but in six attempts it never carried a lemon to a bowl. Next:
  carrying to a container (a curriculum from the start toward the container), and more than
  one object a task.
- **A state-of-the-art tool.** Report the current state of the art for a task,
  with citations: methods, benchmarks, reward designs and results from scholarly
  sources such as arXiv, Semantic Scholar or OpenReview. The agent then grounds its
  task specs and algorithm choices in published work.
- **The command/disturbance curriculum.**
The expanded tasks accept terrain, exact mini-batch size, rollout length and
learning rate. Native scene/robot/camera edits and configuration validation use
focused discovery within the 31-tool catalog. CUDA smoke runs produced real
checkpoints and failed locomotion evaluations for new profiles, as expected from
ten iterations. Learned rough/stair skills still need full training and measured
evaluation before their gates can be marked passed. See [tool guide](harness-tools.md).
Continuous policy control in the existing interactive scene is a separate adapter;
the training view samples its own worker and the evaluation view replays measured
poses without stepping the editor world.

Gate: results are tied to their task, scene, policy, seed, and configuration.
Training progresses independently of the UI while the studio can inspect it.

Every phase follows the [library-first policy](../.cursor/rules/library-first.mdc).

## External environment authoring

Implemented: isolated Blender Python authoring, seeded train/evaluation variants,
Trimesh solid validation, CoACD convex collisions, managed artifacts and hashes,
MuJoCo spawn/support probes, portable scene import through the existing owner,
and native Environments inspection/validation/loading. Generated-world Go1/Go2
velocity learning can evaluate on a distinct validated held-out layout. This
extends the harness's tools; it does not implement a new navigation task,
collision-aware planner or demonstration recorder. Multi-layout curricula,
texture/material import and further providers need concrete library adapters and
physical verification. See [generated environments](blender-environments.md).

Implemented: generation and import share one scene pipeline, so a model's Blender
script may build whole houses (any object count, modifiers, materials and lights) with
baked lighting. Also: import of hand-built `.blend` and `.glb` scenes as static environments,
with their materials, authored sun, convex collision shapes, automatic or tagged spawn
points, previews, and the existing validate/load path; lighting baked by Cycles and
calibrated for both the editor and robot cameras; and photoreal Cycles stills of the
posed scene on demand, optionally on the GPU.

Also implemented: the agent builds a scene in rounds rather than in one shot. It browses
Poly Haven's catalog by section and searches a whole shopping list at once, drafts the
scene unbaked with coarse collision shapes in about a minute, reads a layout report
(floating, sunk, overlapping and stray objects, the heaviest assets) and looks at Cycles
photos from the robot's eye, a corner and a cutaway from above, asks a blind critic to
score them against the request, revises up to six times, and only then bakes, validates
and loads. Authoring code gets `room()`, `box()`, `bounds_of()`, `use_model(on=...)` and
automatic decimation of dense models.

Also implemented: the editor's 3D view draws a baked display scene that matches the
Cycles photos (OIDN-denoised lightmaps, the sun's glints, a reflection probe, box-projected
textures), and heavy scenes are lightened to fit instead of refused.

Also implemented (2026-11-13): photo cameras stand in open space that sees the robot,
checked with MuJoCo's own rays and clearance (the castle's corner photo stood inside its
wall); each room gets its own reflection probe, with merged meshes regrouped by the room
each face faces; and Poly Haven models come down at 2K too.

KTX2, measured on the castle on an RTX 3060: its 95 textures take 758 MiB decoded to RGBA
and 201 MiB as KTX2 (transcoded to BC7), and the editor's whole GPU use falls by about
650 MiB, with the same load time. UASTC matches the original to 41-43 dB (no visible
difference) in a 156 MiB file; ETC1S to 36-37 dB in a 50 MiB file (139 MiB today). Images
must be resized to powers of two first: a 2048 x 2075 texture never reached the GPU and its
carpet drew grey. Generated scenes now store their display textures as UASTC KTX2, encoded
by KTX-Software 4.4.2 (`scripts/fetch_ktx.py`, pinned by SHA-1 and SHA-256, its files
checked before each use). A fresh furnished room with 2K models stored twelve 2048² KTX2
textures: 64 MiB on the GPU instead of 256, a 38 MiB file instead of 8.

Also implemented (2026-11-13): one asset search across Poly Haven, Amazon Berkeley Objects,
Objaverse (ObjaTHOR's curated 50,092), Google Scanned Objects and ambientCG, about 61,000
models and 2,000 materials, with local indexes (`scripts/fetch_catalogs.py`), each asset's
license and credit, a license filter for when a person asks, colour variants collapsed, and
ObjaTHOR's front turn (about Unity's left-handed up axis, so negated in Blender) and real
size applied to Objaverse files. Verified in generated rooms: ABO furniture at its listed
size, Objaverse fronts facing forward, scans standing on a table with `on=`.

`browse_assets` covers every source: each one's assets are filed under Poly Haven's sections
by its most telling field (Amazon's product type, ObjaTHOR's category, Google's Fuel category
or a scan's name, ambientCG's material), with a few sections Poly Haven lacks (Bathroom &
Cleaning, Rugs & Textiles, Packaged Goods); 31 of 59,600 models and 16 of 2,900 textures
fall under Other.

Next (open items as of 2026-11-13): already generated scenes keep their JPEG and PNG
textures until generated again; the corner
camera's height counts from the base floor, not the landing it stands on; the robot camera
view still looks worse than the editor; more CC0 asset sources, since
Poly Haven's 520 models thin out beyond workshops, living rooms and parks; HDRI skies in the
editor; openable doors from tagged hinges; and MuJoCo's Filament renderer for real-time PBR
lighting in the editor.

Removed on the move to MuJoCo 4 (2026-11-16): the three.js editor view, the classic OpenGL
view, the variants' previews and Cycles photos, the blind critic, looks at the live Blender
scene and the editor's Cycles photos. MuJoCo's Filament renderer draws every view, training
picture, replay and video, and **Save Image…** saves the view's own frame.

Implemented (2026-11-16/17): worlds composed directly in MuJoCo, every object physical
(`place_model`, `add_structure`, `set_surface`, `add_light`, `set_sky`, `set_atmosphere`,
`add_hills`, `look`, `critique`, `check_world`, `list_objects`). Every object carries a
label, and camera captures save a segmentation image (each pixel's object) with every
object's id, label and pose: the data a dataset needs. Training stages its world first, so
test frames and videos show the place a skill belongs in (an arm on a kitchen counter,
framed on its work). Verified over MCP with fresh agents: an obstacle course, a furnished
living room from 36 catalog models, a staged kitchen. Next: baked bounce light for
interiors (Filament has no global illumination), normal maps, and retiring the Blender world pipeline.
