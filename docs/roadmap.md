# Workshop development roadmap

Each numbered increment should be a small, reviewable commit with an appropriate
check. Finish its behavior before adding the next layer. Future phases below are
design direction, not features already implemented.

## Phase 1 — Simulator and viewport

Implemented: a real mjlab drop scene, fixed-step owner thread, immutable physical
state, play/pause/step/reset, a native Qt/OpenGL editor with dockable Outliner and
Properties panels, command validation, request cancellation isolation, and a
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
The fixed home hold is not yet an agent-callable robot action space.

## Phase 3 — Robot actions and observations

1. Define the first robot's joint ordering, limits, units, and control mode.
2. Apply one bounded joint command through a controller and the physics owner.
3. Expose required robot/sensor observations with explicit timing and frames.
4. Add action execution status and explicit cancellation/timeouts.

Gate: a human or scripted client can command and observe a repeatable physical
movement. Invalid targets or parameters fail without corrupting the world.
No model is needed to establish this behavior.

## Phase 4 — Motion planning and demonstrations

1. Plan one concrete movement on the selected robot and scene.
2. Validate and execute its trajectory through the verified action path.
3. Record observations and applied actions at control time with episode metadata.
4. Replay the recording and verify action/frame/timing interpretation.
5. Add camera recording if required by the selected VLA approach.

Gate: a physical movement can be planned, executed, recorded, and replayed;
recordings reveal failures and dropped samples. Select a planner and dataset
format against actual requirements, including the user's VLA paper.

## Phase 5 — Agent integration

1. Wrap one proven capability as a typed tool using the same command boundary.
2. Let the agent consume observations and execution results for one bounded task.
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
