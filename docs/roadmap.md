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

Also implemented: a native project hub with Create/Open/Recent flows, versioned
project files, atomic scene saves, unsaved-edit prompts, and restoration of
saved scenes and the robot ID allocator. Opening a project creates one fresh
session; browsing the hub does not allocate physics. Reopened Go2 projects are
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

Gate passed for Go2. Grow the catalog one verified model/controller at a time.
The fixed home hold now uses mjlab's PD actuator through a source-motor adapter.

## Phase 3 — Robot actions and observations

Implemented: named Go2 joint-position goals in radians, scene/episode identity
validation, source joint/motor limits, Ruckig reference trajectories, mjlab PD
execution, and native joint controls. The shared session/API reports measured
joint state, reference targets, operation IDs and lifecycle, cancellation, and
simulation-time deadlines. Pausing freezes actions; reset restores home gains
and poses. Invalid and conflicting requests preserve the world.

Verified: a loaded Go2 hip moves through real physics, reaches its target within
tolerance, and resets. Native controls and scripted clients use the same path.
Robot cameras, task observations, and other robot/control modes are still future
increments selected against a concrete task.

Gate: a human or scripted client can command and observe a repeatable physical
movement. Invalid targets or parameters fail without corrupting the world.
No model is needed to establish this behavior.

## Agent workflow foundation — implemented

Workshop supplies the environment/action harness. The scripted runner is its
reference client; model policies will use the same contracts.

The native workspace now centers the scene with an entity rail and a dedicated
agent task section. A Go2 project template makes the flow available directly.
A typed engine-independent environment port injects the existing session into
a LangGraph reference workflow: inspect, settle, reach, return, verify.
The UI exposes configuration, progress, actual tool traces, physical evidence,
Stop, and run export. Inspect tools reveals the harness contracts, schemas, live
availability, and source joint limits without changing the world. It labels the current profile Local · Scripted.

Verified: two complete native GPU runs with measured reach/return success and
four world contacts; Stop cancels the third movement and pauses without reset.
Capability rejection, stale episodes, tool failure, repeat execution, and
shutdown are tested. Agent tools never create another world or teleport joints.

Gate passed for a local scripted workflow. A model policy, second simulator
adapter, sensor interface, and control-rate recorder have not been implemented.
The task report is deliberately distinct from a demonstration dataset.

## Phase 4 — Motion planning and demonstrations

1. Plan one concrete movement on the selected robot and scene.
2. Validate and execute its trajectory through the verified action path.
3. Record observations and applied actions at control time with episode metadata.
4. Replay the recording and verify action/frame/timing interpretation.
5. Add camera recording if required by the selected VLA approach.

Gate: a physical movement can be planned, executed, recorded, and replayed;
recordings reveal failures and dropped samples. Select a planner and dataset
format against actual requirements, including the user's VLA paper.
Ruckig already supplies joint reference trajectories; collision-aware planning
must use a suitable established planner, not a bespoke solver.

## Phase 5 — Agent integration

1. Select a model/provider and one concrete decision task against the verified
   local workflow and existing typed environment tools.
2. Let the model choose operations from advertised capabilities and consume
   observations and physical execution results.
3. Add a VLA/policy adapter if the task requires continuous robot action output.
4. Compare model execution with the verified human/scripted baseline.

Gate: the agent chooses operations and receives physical evidence of what
happened. The model does not need a separate physics or movement implementation.

## Phase 6 — Learning and evaluation

1. Define one mjlab learning task with explicit observations, actions, rewards,
   resets, and terminations.
2. Add a headless training run with explicit lifecycle and resource ownership.
3. Add checkpoints, evaluation, and compatible policy playback in the studio.
4. Track reproducible experiments and compare outcomes.

Gate: results are tied to their task, scene, policy, seed, and configuration.
Training progresses independently of the UI while the studio can inspect it.

Every phase follows the [library-first policy](../.cursor/rules/library-first.mdc).
