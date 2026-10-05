# Workshop architecture

Status: simulator foundation implemented; robot control, planning, recording,
and agents are planned extensions. This document sets their boundaries rather
than introducing unfinished implementations.

## The central decision

The simulation owns the world. The viewport, human operator, planner, policy,
and agent are clients of that world. They submit validated operations and read
observations; they do not mutate physics objects or advance a second clock.

The current drop scene establishes this boundary. It is a passive physics demo,
not yet a robot environment or a VLA action interface.

```mermaid
flowchart TD
    UI[Studio UI] --> G[Validated command boundary]
    A[Future agent / tools] --> G
    G --> S[Simulation session · single owner]
    S --> E[mjlab physics adapter]
    E --> W[Physical world]
    S --> V[Latest viewport snapshot · 30 Hz]
    V --> UI
    S -. future control loop .-> X[Robot action executor]
    X -. actuator commands .-> E
    P[Future motion planner] -. trajectory .-> X
    S -. future observations + applied actions .-> R[Demo recorder]
```

Dashed connections are future work. An agent will request planning and
execution through the command boundary; it will not call the planner or engine
with unchecked arguments.

## What exists today

| Boundary | Owner | Responsibility |
|---|---|---|
| Contracts | `backend/workshop/contracts.py` | Shared command vocabulary and structural physics interface |
| Initial scene | `backend/workshop/scene.py` | Drop-scene configuration and viewport snapshot schema |
| Physics | `backend/workshop/engine.py` | mjlab construction, stepping, reset, physical transforms |
| Session | `backend/workshop/session.py` | One owner thread, serialized commands, fixed timestep, publication |
| Transport | `backend/workshop/app.py` | HTTP validation and WebSocket delivery |
| Native client | `backend/workshop/desktop/bridge.py` | Nonblocking commands, latest snapshot, session activity |
| Rendering | `backend/workshop/desktop/viewport.py` | MuJoCo OpenGL rendering, camera, selection |
| Desktop shell | `backend/workshop/desktop/window.py` | Native Qt menus, docks, properties, controls |
| Geometry | `backend/workshop/geometry.py` | Shared primitive model construction |

The engine is called only from its owner thread. The editor does not contain
physics logic. API validation and direct Python clients share the same command
enum. Unknown commands and extra HTTP arguments are rejected.

Pause preserves state. Step advances one physics timestep while paused. Reset
restores the initial scene. A request cancelled before the owner accepts it is
skipped; an accepted command completes. Cancelling a request is distinct from
cancelling a future robot movement.

Coordinates are meters in a Z-up world. Quaternions use `(w, x, y, z)`. The
native viewport uses these conventions without coordinate conversion.

## Desktop ownership and rendering

The application is a native Qt process, with menus and dock widgets around a
MuJoCo OpenGL window. There is no browser, embedded web engine, Node.js, or
required HTTP server. Qt owns the graphics context and GUI thread; the
simulation session owns its existing physics thread and clock.

`SessionBridge` submits commands without waiting on the GUI thread. Completion
crosses a queued Qt signal, and a 30 Hz timer reads the latest immutable
snapshot. Engine initialization and stepping cannot block the editor event loop.
Closing the window stops the bridge, closes the session, and releases OpenGL
resources with the graphics context current.

The viewport owns a separate CPU MuJoCo model/data for visualization. Shared
primitive construction keeps shapes and physical dimensions aligned. Published
poses update the render data; `mj_kinematics` refreshes derived transforms. The
viewport never calls `mj_step`, reads GPU buffers, or mutates the engine's data.
Grid, selection outlines, camera, and editor layout are local presentation state.
The editor camera is not a robot sensor camera.

The existing HTTP/WebSocket adapter remains optional for headless clients. Its
standalone launcher creates a separate session. Before an external agent controls
the open editor, the service must receive that same session through dependency
injection, with explicit service lifetime and access control. Do not accidentally
start a second world and present its state as the editor's world.

## Keep simulator controls separate from robot actions

`play`, `pause`, `step`, and `reset` control the simulation lifecycle. They are
not an action space for a robot.

Before robot control is added, define a robot-specific action schema: target
robot, control mode, joint ordering or end-effector frame, units, limits, and
control interval. A floating humanoid and a fixed robot arm can expose different
capabilities. A generic `move` method without those definitions is insufficient.

A high-level agent might request a grasp, a planned end-effector movement, or a
bounded policy rollout. A VLA policy might produce continuous action chunks.
Both eventually use the same validated robot executor and controller. The
executor applies the next action at the configured control tick; mjlab advances
physics at its own timestep, with explicit decimation where required.

Long operations need IDs and observable lifecycle states:
`queued → running → succeeded / failed / cancelled`. Their tool response
reports execution evidence, not just that a request was received. Define
cancellation, timeouts, ownership, and resource limits before exposing these
operations to an agent.

## Scene configuration and live state must separate before spawning

The current `Entity` payload combines primitive metadata and body state for the
small drop scene. Split those roles before importing the first robot:

- **Scene definition:** asset references, stable entity IDs, initial poses,
  physical settings, and robot/controller configuration.
- **Simulation state:** body and joint poses, velocities, contacts, simulation
  steps, episode identity, and errors.
- **Render description:** geometry/material references and a mapping from
  physics bodies to visual nodes. Robot motion requires articulated body poses,
  not only a root transform.

Physics determines motion and collisions; render assets determine appearance.
Menagerie MJCF and mesh assets must retain their model metadata and licenses.
The asset loader belongs outside the session clock and outside the viewport.

Spawn/remove operations run while paused and rebuild the compiled world. The
scene gets a new version. Plans, observations, and action requests carry that
version so operations for a previous world cannot act on a replaced robot.
Snapshot revisions are publication counters, not scene versions.

## Planning produces movements; controllers execute them

Introduce a planner when a robot with verified joint control exists. The
planner consumes a scene/robot snapshot and a typed goal, then produces a
time-parameterized trajectory with explicit frames, joint ordering, and limits.
Choose its implementation against that robot and task.

Planning and model inference must not block the real-time simulation thread.
The session accepts a completed plan, checks its scene version and starting
state, and hands it to the action executor. A matching scene version alone does
not prove a plan is current: moving objects or a changed robot pose can require
revalidation.

The controller translates trajectory targets into actuator commands and runs
inside the simulation/control loop. Human controls, scripted tests, trajectory
replay, and model-generated actions all use this execution path. None should
teleport a robot to demonstrate a successful movement.

## Record demonstrations at the execution boundary

The 30 Hz viewport feed (or optional WebSocket) is for viewing. It can omit
intermediate steps and cannot serve as the authoritative demo dataset.

The recorder observes the actions actually applied and the corresponding
observations at control time. Each sample has an unambiguous relationship:
`observation_t, applied_action_t, next_observation, termination/result`.
An intended trajectory or an agent tool call alone is not an executed demo.

Record at least:

- episode ID, simulation step/time, seed, and scene version;
- scene, model, controller, and action-space versions;
- ordered robot state, actual applied actions, and relevant contact/task state;
- camera observations when required, with timestamps and calibration;
- termination reason, execution failures, and any missing samples.

Pause does not create extra simulation samples. Reset establishes a new
episode. An asynchronous writer keeps disk and video work off the physics
thread; its queue is bounded and recording failures are explicit. It must not
silently produce a complete-looking dataset with missing frames.

Replay first through the same executor to verify timing and interpretation.
Choose a VLA dataset format and model-specific observation/action adapter only
after reviewing the referenced paper and selecting a concrete policy. That PDF
has not yet been identified in this chat or repository.

## Observations for agents differ from viewport state

Root transforms are sufficient for the current viewport, but insufficient for
robot control or a VLA. Define observations deliberately when the robot task
exists: joint state, proprioception, task state, contacts, camera data, and
their timestamps/frame conventions. The native viewport camera is an editor
camera; robot sensor observations must come from a calibrated simulation sensor
pipeline.

An agent adapter translates those observations and exposes bounded capabilities.
It does not embed planning, controller, or physics implementations in an LLM
prompt. It reads results and decides the next operation. This lets the same
capability be verified with a human or scripted client before a model uses it.

## Training is a later execution mode

Headless training uses mjlab task environments with explicit observations,
actions, rewards, resets, and termination conditions. It must not depend on an
open editor or the interactive session's wall-clock pacing.

Reuse scene assets, action conventions, controllers, and task definitions where
appropriate. An interactive session and a vectorized training environment have
different stepping and batching requirements; do not force the studio's latest
snapshot stream to become a training interface. Keep GPU allocation and training
job ownership explicit when both modes are introduced.

## Development rule

Implement and verify one capability at a time. Preserve the command/physics
boundary in every commit. Extend contracts when a real robot, sensor, planner,
or recorder needs them; do not create empty plugin systems or pretend agent
features ahead of working physics.

See [the roadmap](roadmap.md) for commit-sized increments and completion gates.
