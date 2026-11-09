# Workshop architecture

Status: native scene workspace, Go2/Go1 spawning, typed world/terrain editing,
RGB-D camera captures, library-backed joint actions, language/reference clients,
and configurable library-backed learning jobs are implemented.
Live local Ollama discovery, training-job selection and a physically evaluated
Go2 forward-walking policy have been verified.
Go1/terrain learning paths have smoke verification; learned stair/rough skills
are not established. Collision-aware planning, demonstrations, vision-model input
and other simulator adapters remain extensions. See [tools](harness-tools.md).

## The central decision

Workshop is the harness around the robotics environment: observations, tool
contracts, validated execution, cancellation, and physical feedback. Agent
runners and model policies are clients of that harness. The local scripted
workflow is a reference client for verifying its behavior.

The simulation owns the world. The viewport, human operator, planner, policy,
and agent are clients of that world. They submit validated operations and read
observations; they do not mutate physics objects or advance a second clock.

The drop scene, articulated Go2, and bounded joint commands establish this
boundary. The local Go2 joint-check workflow now exercises it end to end.
The language client chooses tools through the same boundary. Collision-aware
planning and a VLA interface remain future work.

```mermaid
flowchart TD
    UI[Studio UI] --> G[Validated command boundary]
    A[LangChain language policy / LangGraph reference] --> ENV[Environment port]
    ENV --> G
    G --> S[Simulation session · single owner]
    S --> E[mjlab physics adapter]
    E --> W[Physical world]
    S --> V[Latest viewport snapshot · 30 Hz]
    V --> UI
    S --> X[Robot action executor]
    X --> E
    P[Future motion planner] -. trajectory .-> X
    S -. future observations + applied actions .-> R[Demo recorder]
```

Dashed connections are future work. The agent submits typed goals through the
environment port and reads physical results. Planning will use this same
validated path; agents never receive engine objects.

## What exists today

| Boundary | Owner | Responsibility |
|---|---|---|
| Contracts | `backend/workshop/contracts.py` | Shared command vocabulary and structural physics interface |
| Scene/state | `backend/workshop/scene.py` | Saved definitions, scene/episode identity, live joint and body state |
| Project files | `backend/workshop/projects.py` | Versioned documents, supported scene validation, atomic writes |
| Project lifecycle | `backend/workshop/desktop/workspace.py` | Welcome screen, project opening, one editor/session at a time |
| Physics | `backend/workshop/engine.py` | mjlab construction, stepping, reset, physical transforms |
| Session | `backend/workshop/session.py` | One owner thread, serialized commands, fixed timestep, publication |
| Transport | `backend/workshop/app.py` | HTTP validation and WebSocket delivery |
| Native client | `backend/workshop/desktop/bridge.py` | Nonblocking commands, latest snapshot, session activity |
| Editor view | `backend/workshop/desktop/display_view.py`, `resources/viewer/` | three.js through Qt WebEngine: PBR, image-based light, lightmaps, camera, selection |
| Rendering | `backend/workshop/desktop/viewport.py` | MuJoCo OpenGL rendering, the fallback view and replays |
| Desktop shell | `backend/workshop/desktop/window.py` | Scene workspace, compact entities, on-demand inspector |
| Agent port | `backend/workshop/agents/environment.py` | Observations, capabilities, accepted typed tools |
| Agent lifecycle | `backend/workshop/agents/runtime.py` | Shared run ownership, identity validation, cancellation, reference graph |
| Language policy | `backend/workshop/agents/language.py` | LangChain agent, discovered tools, bounded physical feedback |
| Model provider | `backend/workshop/agents/provider.py` | Native Ollama/OpenRouter adapters, outside the environment port |
| Live Blender scene | `backend/workshop/external/session.py`, `blender_session.py` | One sandboxed Blender per run that keeps the scene: edits, quick Cycles looks, and a replay that ordinary generation builds |
| MCP server | `backend/workshop/agents/mcp_server.py` | The tool contracts served to outside agents over stdio, or over loopback HTTP from the running editor, as a hosted run of the same runtime |
| External jobs | `backend/workshop/external/` | Managed isolated Blender authorship, Trimesh/CoACD import, seed/provenance and independent physical probes |
| Sculpted ground | `backend/workshop/external/ground.py` | Large sculpted surfaces found in imports and sampled into MuJoCo heightfields that editor, validation and training collide with exactly |
| Learning contracts | `backend/workshop/training/models.py` | Validated budgets, jobs, identities and physical evaluation |
| Learning owner | `backend/workshop/training/service.py` | Worker launch/reaping, metrics, durable immutable job evidence |
| Learning tasks | `backend/workshop/training/spec.py`, `catalog.py`, `expressions.py`, `compile.py` | JSON task specs over mjlab's own terms and checked expressions, compiled to mjlab configuration |
| Learning adapter | `backend/workshop/training/task.py`, `worker.py` | Robot models prepared for mjlab, and RSL-RL execution |
| Agent UI | `backend/workshop/desktop/agent_panel.py` | Task configuration, stages, trace, evidence, export |
| Models | `backend/workshop/geometry.py`, `robots.py` | Shared primitive/Menagerie specs, catalog and source metadata |
| Terrain | `backend/workshop/terrain.py` | Saved mjlab generator configuration shared by editor, viewport and learning |
| Cameras | `backend/workshop/cameras.py` | mjlab sensor setup and bounded, calibrated RGB-D capture artifacts |
| Controller | `backend/workshop/controller.py` | mjlab PD bound to preserved source motors |
| Robot actions | `backend/workshop/actions.py`, `execution.py` | Typed goals, execution IDs, convergence, cancellation, timeouts |
| Reference trajectory | `backend/workshop/motion.py` | Bounded joint trajectories delegated to Ruckig |
| Render model | `backend/workshop/desktop/render_model.py` | Model compilation and stable body/joint/geometry mappings |
| Render look | `backend/workshop/render_look.py` | Shared sky, sun shadows, haze and matte finish for classic renders |
| Render assets | `backend/workshop/assets.py` | Content-addressed project textures and render meshes, verified on read |

The engine is called only from its owner thread. The editor does not contain
physics logic. API validation and direct Python clients share the same command
types. Unknown commands/assets and extra HTTP arguments are rejected.

Pause preserves state. Step advances one physics timestep while paused. Reset
restores the initial scene. A request cancelled before the owner accepts it is
skipped; an accepted command completes. Cancelling a request is distinct from
cancelling a future robot movement. Reset starts a new episode. On a runtime
physics fault, the last published physical state and clock remain visible;
Reset is required before continuing. Initialization failures can be retried.

Prepare constructs and warms the physical world on the same owner thread.
Snapshots publish `ready=false`, `status=initializing`, and a `preparation` stage
of `building` or `warming`. The adapter exercises a real controller/physics
step, validates it, then resets to the saved starting state. Warmup never enters
the published step/time/episode counters or changes the saved scene. A world is
ready only after its restored state passes validation. Prepare is idempotent
for an existing world, preserving running state as well as paused state.
Play/Step retain lazy preparation for headless callers. Scene rebuilds also
prepare and validate their replacement before swapping; a preparation failure
closes the replacement and preserves the old world.

Coordinates are meters in a Z-up world. Quaternions use `(w, x, y, z)`. The
native viewport uses these conventions without coordinate conversion.

## Desktop ownership and rendering

The application starts at a native project hub. No simulation owner or GPU
world is created while browsing projects. Creating a project writes a versioned
`project.workshop` document inside a new directory. Opening validates it before
closing an existing project, then injects its saved scene into a new session.
Format version 2 adds optional render appearance to generated meshes: a UV-mapped
OBJ and an albedo texture, referenced by SHA-256 from the project's `assets/`
folder (`backend/workshop/assets.py`). Version 1 files open unchanged and save as
version 2. Reads verify each file's hash once per on-disk state. The viewport,
robot cameras and replays load appearance through the shared compile path
(`geometry.add_mesh_geometry`); training and validation compile only the inline
physics geometry, so textures never use training GPU memory. A missing or altered
file falls back to the physics proxy with a viewport notice, and camera captures
record `appearance_complete`. A scene holds at most 16 textures and 8 M texels.
The editor submits Prepare immediately after showing, keeping compilation and
controller warmup off the GUI thread. Indeterminate progress and preparation
messages explain the wait, with Play disabled until readiness. Warp's normal
machine-local kernel cache persists across projects and application launches;
compiled runtime objects are never serialized into project documents.
The editor asks about unsaved scene edits before closing; failed saves and
Cancel preserve the open world. Pending scene edits finish before closing.
Closing during project preparation requests shutdown without joining on the GUI
thread; the project hub waits for that owner to stop before opening the next
world. GPU compilation already in progress cannot be interrupted safely.
Other shutdowns use a bounded join and retire the owner in the hub if necessary.

Project storage is independent of Qt and the physics adapter. It stores scene
definitions and the next robot ID, preserving removed IDs across reopen. Saves
use a temporary file and atomic replacement. Runtime joint/body state, GPU
buffers, clocks, and editor layout are not serialized into the project file.
Each opening starts a fresh session at saved poses. Episode counters are local
to that session; future demonstration datasets need their own run/session IDs.
Recent-project paths and splitter widths are user preferences, independent of the
project directory. The current file format references bundled robot catalog assets and embeds portable
static mesh geometry for generated worlds. Format migration remains a later extension.

The application is a native Qt process. A project sidebar uses the existing local
recent-project registry. Single-click switching follows the existing save/cancel,
close and worker-retirement lifecycle; a second session starts after the first
closes. Clicking the current project preserves the owner and active task.
The default Chat + scene layout places conversation and the live viewport side
by side. Scene mode hides the chat and reveals entities; its widgets, bridge,
session and agent runtime remain the same. Each mode retains splitter widths.
Properties and task artifacts open on demand. The floor grid defaults off.
There is no browser, embedded web engine, Node.js or required HTTP server. Qt owns
the graphics context and GUI thread; the session owns its physics thread and clock.

`SessionBridge` submits commands without waiting on the GUI thread. Completion
crosses a queued Qt signal, and a 30 Hz timer reads the latest immutable
snapshot. Engine initialization and stepping cannot block the editor event loop.
Closing the window stops the bridge, closes the session, and releases OpenGL
resources with the graphics context current.

The viewport owns a separate CPU MuJoCo model/data for visualization. Shared
primitive/Menagerie construction keeps shapes, body hierarchy, and joint identity
aligned. Published root and joint poses update the render data; `mj_kinematics`
refreshes derived transforms and `mj_camlight` places the lights. The viewport never calls `mj_step`, reads GPU buffers, or mutates the engine's data.
Render-model rebuilds compile on a separate worker, then install with the Qt
OpenGL context current. Results for superseded scene versions are discarded.
Collision group 3 is hidden in rendering and retained in physics. Picking maps
mesh geometry to its owning entity. Grid, selection outlines, camera, and editor
layout are local presentation state.
The viewport is a `QOpenGLWidget`, allowing ordinary Qt playback buttons to
float over the scene. MuJoCo's shadow pass rebinds window framebuffer 0, which is
not the widget's framebuffer, so MuJoCo renders into its own multisampled
offscreen buffer and the finished color image is copied into Qt's framebuffer.
Every classic render shares `render_look.py`: a gradient sky (a dark studio backdrop
in the editor, daylight over generated worlds), a shadow-casting
sun, haze and a matte default finish. Each frame fits the sun's shadow map around
the camera's focus, and ground planes do not cast shadows, which avoids
self-shadowing speckle. **Sun Shadows** in the viewport header turns them off.
The robot RGB-D camera (mujoco_warp) also renders hard shadows; it ignores the
classic sky, haze and material finish. The robot selection outline
uses the rendered mesh transforms and stencil/depth tests in MuJoCo's buffer to
draw a two-pixel border around visible articulated surfaces. It changes neither model geometry
nor physics state. Viewport and Outliner clicks share one selection handler.
Viewport errors remain separate from physics faults. Reset View (Home) retries
the renderer/model without changing the physical world. The editor camera is
not a robot sensor camera.

![Go2 with a sun shadow in the editor viewport](images/workshop-viewport-shadows.png)

### The editor's view (three.js)

The editor draws the scene with three.js r187 (MIT), vendored in `resources/viewer/`
with only the files it imports, inside a `QWebEngineView` (Qt WebEngine is part of
PySide6, LGPLv3). `WORKSHOP_VIEWER=classic` keeps the MuJoCo view above; replays and
training views use it too. Each scene version compiles the same render model as the
MuJoCo view, and `desktop/display_scene.py` turns it into the page's payload: every
visible geom with its pose, material, mesh (indexed where MuJoCo keeps one normal and
texture coordinate per vertex) and texture, so robots, props and primitives look and
move as physics has them. Each snapshot sends the poses of the geoms that move. The page
fetches files through a private `workshop://` scheme on its own off-the-record profile:
the viewer, this scene's meshes and textures, and display files from the project's
asset store by content hash; nothing else resolves. It reports clicks (its own raycast
against MuJoCo geoms), camera moves (MuJoCo's lookat, distance, azimuth and elevation,
so the window's camera code is unchanged) and errors through a Qt WebChannel, and draws
only when something changes.

An environment with a display scene (`EnvironmentSource.display`) is drawn from it
instead of its static parts, whose collision hulls stay as invisible click targets:
Blender's glTF export with every PBR texture at its authored resolution, the sky that
lit it as image-based light and background, its lights in Cycles' units (the exporter's
683 lm/W divided back out), and light-only lightmaps on the bake meshes (Cycles' diffuse
light pass without the surface colour, multiplied by the textures at full resolution;
baked surfaces skip live lights and the sky's diffuse so nothing is counted twice).
The lightmap's alpha holds the suns' own light, so baked surfaces still show the sun's
specular glint where it comes through a window, and something live shading them takes
away exactly the sun's share. What surfaces reflect is captured once per load from a
meter above the first spawn point (a cube map of the loaded scene), so a room reflects
itself instead of the sky outside. Tone mapping is AgX, as Blender's photos use;
ambient occlusion is GTAO; the sun's shadow map follows the camera's focus, as the
MuJoCo view's does. Environments without
a display scene, and every scene made before it, are drawn from their render files.

Why three.js: the decision measured the renderers that fit a PySide6 app on this
hardware. Qt Quick 3D has the features but is licensed only as commercial or GPLv3,
which would force the AppImage to GPLv3. pygfx (BSD) has PBR materials but no tone
mapping, ambient occlusion or soft or cascaded shadows. MuJoCo's own Filament renderer
needs the physics stack upgraded together (MuJoCo 3.8.1 to 4.0, mujoco-warp and mjlab).
three.js is the most established real-time PBR renderer, robotics viewers already use
it (Drake's Meshcat), and in Qt WebEngine on the RTX 3060 a million-triangle cafe with
full textures, GTAO and shadows draws in 6 to 8 ms per 960x540 frame. Qt WebEngine must
be bundled with releases (QtWebEngineProcess and its resources).

The existing HTTP/WebSocket adapter remains optional for headless clients. Its
standalone launcher creates a separate session. Before an external agent controls
the open editor, the service must receive that same session through dependency
injection, with explicit service lifetime and access control. Do not accidentally
start a second world and present its state as the editor's world.

## Agent workspace and environment port

The UI uses project navigation inspired by [Codex](https://openai.com/codex/) and
conversation beside an artifact inspired by [Claude](https://claude.com/product/overview).
A rotating greeting leads into an empty conversation. Starter buttons fill the
composer and never submit actions. The empty greeting, compact composer and starter prompts form one centered group.
The composer grows with text and remains at the bottom throughout a task. Robot selection stays in the scene, independently of the model choice.
Questions are shown inline; completed responses and failures stay in the transcript.
Activity in the project header opens execution, traces, evidence, training, cameras
and environments in a separate native window. Tools opens the typed contract inspector.

`Conversation` keeps at most 40 prose turns and the draft in the project's
`.workshop/conversation.json`, using bounded Pydantic validation and atomic replace.
The most recent six turns provide bounded user/assistant text for follow-up tasks.
Past outcomes are labeled; historical tool calls, callbacks and scene transactions
are never submitted or restored. Each run discovers capabilities and validates
current scene/episode identities. The transcript is distinct from full run evidence;
Export run still exports the latest actual execution record. Project switching
never continues or replays a completed physical action.

`Environment` is a Python protocol with `observe`, `capabilities`, and `submit`.
It uses immutable domain snapshots, advertised named-joint limits, and the same
typed operations as human controls. Coordinates are meters, Z-up, quaternion
wxyz, joint positions radians, and velocities radians/second. Scene UUID,
version, and episode bind a run to its world. The port exposes no Qt, tensors,
MuJoCo, Genesis, or rendering objects. `SessionEnvironment` injects the editor's
existing `SimulationSession`; asset metadata stays inside this adapter.

The current interactive environment vocabulary is `observe`, `move_joints`, and
`cancel_action`. Capability discovery advertises which tools the selected
robot/backend supports. Prepare, Play, Pause, Step, and Reset manage the harness
lifecycle; they remain distinct from robot actions and are displayed separately.

The learning job boundary is separate from the interactive environment port.
An injected `TrainingService` owns a headless subprocess for mjlab's vectorized
Go2/Go1 velocity tasks and RSL-RL PPO. Discovery/validation expose supported tasks
and batch configuration before start/status/list/cancel and immutable job evidence.
The job stores its selected robot, generated terrain, static geometry and explicit
exclusions. It cannot submit shell commands,
custom reward code, checkpoint paths, tensors, or physics handles. Each worker
owns its training clock; the viewport continues to observe its existing session.
Job UUIDs, agent/world/robot identity, seeds, full library configuration, metrics,
checkpoints and evaluation results live outside the saved project scene.
The worker releases the training world before evaluating the initial and learned
policies. mjlab's recorder hooks also publish a bounded latest physical pose of
training environment zero through the typed `TrainingPreview` contract. Atomic
file publication happens off the physics thread. The native training view and
evaluation replay use the existing MuJoCo renderer without stepping a world.
Freeze/close affects only the view; job cancellation stays explicit. See
[the learning workflow](training.md).

`agents/tools.py` describes the implemented tools and derives request/result JSON
schemas from the existing Pydantic execution models. The native **Inspect tools**
dialog reads this catalog and live backend capabilities. It shows availability,
contracts, semantics, and source joint limits without submitting operations or
preparing physics. Support and current availability are distinct: a movement can
be supported but waiting for preparation or an occupied action channel. Registering
a description alone never adds support. New tools must have a real validated
implementation and physical verification before their adapter advertises them.

The reference `go2_joint_check` profile runs with LangGraph 1.2.14 (MIT, Python
3.10+) on a separate worker. It performs inspect → settle → reach → return →
verify. It captures the held starting target, starts physics, waits two simulation
seconds, invokes two `MoveJoints` tools, verifies measured positions and velocities,
and pauses the same session. Tool acceptance is distinct from completion.
The movement executor still owns Ruckig references and mjlab PD, on the original
physics thread. LangGraph owns graph scheduling; Workshop adds lifecycle adapters.

One task runs at a time. UI playback/reset/editing/manual controls are gated
while the run owns the workflow. Each tool and observation validates scene and
episode identity. Physical failures, action failure, missing capabilities,
changed episodes, and stalled physics become visible failed runs. Stop cancels
only the owned action ID, holds its last reference, and pauses without reset.
Project closure stops the task before releasing the session. A bounded latest
record stores stages, sampled observations, action results, run ID and request;
exporting it writes JSON. It is not a demonstration dataset or complete physics log.

Language mode sends a bounded prompt to the selected provider: Ollama through
`langchain-ollama` 1.1.0 and SDK 0.6.3, or OpenRouter through
`langchain-openrouter` 0.2.8 and OpenRouter SDK 0.10.8. LangChain 1.4.4 `create_agent` supplies the
model/tool loop, using the existing LangGraph runtime. Workshop does not implement
sampling or a language parser. A model factory is injectable for verification;
model/provider types never cross the environment port. The LangChain integrations
are MIT licensed; the OpenRouter SDK is Apache-2.0. They support the project's
Python range and are pinned alongside LangGraph.

A language request may carry `budget_usd`: the model spend the task may use, metered from
the cost OpenRouter reports on each reply (`AgentRuntime.charge`) and shown to the model
in its instructions and every tool result. Generation tools measure what a draft cycle
cost and turn the last affordable generation into the final baked build; when the budget
is used up the gate binds no tools and asks for the account in text, so the run ends
completed with the scene already loaded. The run record carries `spent_usd`.

The same contracts are also an MCP server for outside agents (`python -m
workshop.agents.mcp_server --project DIR`), on the official `mcp` SDK 2.3.0 (MIT, Python
≥3.10) over stdio. It lists every contract except `discover_tools` (the client sees the
whole list) and `ask_user` (the client has its own user) with its schema, rules and
read-only/destructive hints, and runs each call through `LanguageTools` on a hosted run of
the runtime (`AgentRuntime.host`/`release`): the same validation, the same typed commands
into the one simulation session, and the same record of stages, with no model of its own.
Calls run one at a time; photos, previews and captures return as image content; the
project's scene is saved when the client disconnects. The transport points fd 1 at stderr
while serving, so physics and Blender output never reach the protocol stream.

The running editor hosts the same server over loopback HTTP (`LoopbackServer`: the SDK's
Streamable HTTP transport, served by uvicorn in a background thread) while the switch in
Model setup is on; `McpHosting` in the desktop package owns the switch, remembers it and the
port in the model preferences, and stops the server when the project closes. The socket
binds 127.0.0.1 only, and the SDK's transport security answers any other Host or Origin
with 421 or 403. The HTTP transport enters the server lifespan once, so the hosted run opens
per client instead (`ToolHost.attach`): a handshake client's session holds it until the
session ends, a 2026-07-28 client (no handshake, no session) holds it by its declared
identity while it calls, and either hands the scene back after `IDLE_SECONDS` without a call;
one client at a time. `AgentRuntime.hosted` lets the Agent panel show the client's stages
live, say who is connected and keep the user's prompt and the playback controls waiting; the
project's dirty state follows the scene as for any edit. On a hosted run,
`critique_environment` returns a note instead of failing when no model connection has a key,
since the connected agent sees the photos itself.

`backend/workshop/agents/mcp_clients.py` knows the user's own command-line agents, Claude
Code and Codex: where their executables are, the line that registers Workshop for good, the
command that opens one in a terminal with the server registered for that run only
(`--mcp-config` for Claude Code, a `-c mcp_servers.workshop.url=` override for Codex), and
the notes it reads from the folder it starts in (the project's `.workshop/agent/`). The
notes and the server's `instructions` are one guide: the built-in prompt in `language.py` is
split into the loop's own rules and a shared `DOMAIN_GUIDE`, so an outside agent is told the
scene-building rounds, the training attempts and the robot rules in the loop's words, under
Codex's 32 KiB limit for project notes. `ModelConnection` treats these agents as providers
that host themselves (`hosts_agent`): nothing to build, and the Agent panel's Send opens the
agent with the message instead of starting a run of its own.

The model initially receives only `discover_tools`. It returns a typed catalog,
source joint limits, units, world identity and the available discovery groups.
Core discovery exposes robot actions and learning lifecycle. Focused world,
robots, cameras and training groups bind their own contracts with observe/discovery.
A middleware adapter then filters
bindings to the selected backend's actual advertised tools, plus the harness's
bounded `simulate` utility. Advertisements do not grant unimplemented operations.
Every invocation revalidates the run identity; movements additionally validate
selected-robot ownership and the existing `MoveJoints` model. Parallel tool calls
are rejected before execution. Model/tool-call limits belong to LangChain middleware.

A call refused before any effect (invalid arguments, a stale scene version, a
duplicate ID or an undiscovered tool) is recorded as `rejected` and returned to the
model as an error result, so it can correct the call. Five rejections without
progress end the run: any other successful call, apart from rediscovering tools or
observing, starts the count again, so a long task can recover from its mistakes.
A changed world, cancellation and execution failures still end it immediately.

The language movement adapter captures acceptance and its action ID, coordinates
Play, waits for the executor's terminal state, records completion measurements,
and pauses. The model receives actual physical success or failure, including timeout
reasons. This waiting adapter does not alter the environment's acceptance contract.
`simulate` coordinates the same owner for a bounded 0.1–5 second interval. Physics
pauses between calls while inference runs off the GUI and physics threads.
Physical movements use the existing engine, clock and controller. Explicit scene
transactions reset saved poses through the owner; they do not count as executed
robot movements. The run adopts a successful owned transaction's version/episode
and selection in `current_identity`, retaining its original request. During its
rebuild it retains the previous observation; external changes still invalidate it.

One policy run has at most 48 model calls and 64 tool calls, plus 24 of each for
every training attempt, and an hour of wall time. Waiting for the person's answers
or for training does not count against that hour; a request's training budget
bounds the GPU time of its attempts. Individual model requests have a 10 minute timeout and a 32,000 output-token
limit (8,192 for Ollama). Stop interrupts asynchronous inference and terminates the owned action,
then pauses through shared cleanup. Graph results are always retrieved, including
when cancellation races completion. The owner still enforces joint/motor limits,
finite arguments, episode identities, convergence and action deadlines.

Language execution steps are created from actual tool calls. Export includes
arguments, results, completion observations and a separately labeled model response.
`completed` means the policy ended, distinct from the reference profile's verified
`succeeded` and from each movement's physical status. A model statement never
certifies arbitrary task success. Invalid tools/arguments, stale worlds, inference
errors and exhausted limits remain explicit. Physical failure feedback can inform
a subsequent model decision; failed movements remain visible in the report.

Accepting a learning job hands execution to the persistent training owner. The
current model turn can inspect its status once, then ends. It cannot poll the
editor's observations to wait for learning. Later prompts can discover, list,
inspect or cancel existing jobs. Explicit Stop cancels a job started by that turn;
an inference failure does not implicitly cancel an already accepted independent
job. Project close still cancels its active learning worker. The worker is spawned
and reaped by the training-owner thread, never the short-lived agent thread.

Ollama installation, model downloads and server lifetime are external setup. The
native Model dialog remembers non-secret provider/model choices in QSettings.
OpenRouter is the default. An entered key is saved with `keyring` 25.7.0
(MIT; Python ≥3.9) in the OS credential store, separately from QSettings and projects.
An unavailable/locked store is reported as session-only persistence. Saved choices
take precedence over `.env`, which also accepts `OPENROUTER_API_KEY`. Ollama remains
available with no API key. Keys are excluded from project/run records and connection repr. Hosted tasks and tool observations are sent to OpenRouter
and the selected model provider. SDK retries are explicitly disabled. Requests to Claude models carry
OpenRouter's top-level `cache_control` with an hour-long entry, so each turn reads the
transcript so far from the prompt cache instead of paying for it again. Remote
tracing remains disabled. Provider selection never changes the tool contracts. Model
memory is additional to the physics process. Tests execute the real agent framework,
SDK serialization and native GPU workflow against explicit model/HTTP fixtures.
The Go2 training prompt also ran through a live local Ollama `qwen3:1.7b` model,
which discovered tools and started the real learning worker. This verifies that
handoff; it does not certify arbitrary model task claims. No checkpoint or retry automatically replays physical actions;
a resumed task must start a new run after state validation.

This port creates an architectural seam, not demonstrated cross-engine support.
The renderer, asset loader, and current controllers remain mjlab/MuJoCo-specific.
A Genesis adapter must advertise its actual capabilities and pass a concrete
workflow with matching units and lifecycle before portability is claimed.

## Keep simulator controls separate from robot actions

`play`, `pause`, `step`, and `reset` control the simulation lifecycle. They are
not an action space for a robot.

Go2's first action is `MoveJoints`: an entity ID, scene UUID/version, episode,
named absolute joint targets in radians, minimum duration, timeout, and position
tolerance. Source joint limits validate goals. Ruckig generates a local
point-to-point reference with bounds of 0.5 rad/s, 2 rad/s², and 10 rad/s³;
trajectory extrema are also checked against source joint limits. Unspecified
joints preserve their held targets. Names map explicitly to the engine's joint
ordering. This is reference generation, not a collision-aware motion planner.

mjlab's `IdealPdActuator` computes and clips torques. The adapter binds its spec
hook to existing Menagerie motors rather than replacing XML actuators. Home
gains are 45 N·m/rad and 3 N·m·s/rad. Requested joints switch through mjlab's
gain API to 150 and 5 for position control; other joints retain their gains.
These gains persist when holding a completed/cancelled target and reset to home
gains with the saved pose. Original motor parameters and force limits remain
unchanged. Controllers and reference targets update every 1/240 s physics tick.

One movement is active per session, with one bounded latest execution record.
An accepted goal is `queued` while paused and becomes `running` on the next
physics step. Completion checks measured target error and joint velocity
(at most 0.1 rad/s) at 30 Hz of simulation time, including at the deadline.
Finishing the reference alone never reports success. Pause freezes its clock;
Step advances it once. Cancel holds the last reference with zero target velocity.
Timeout reports failure without faulting physics. Reset, closure, or a physical
fault terminates an active action explicitly. Scene edits require cancellation
first. Physical faults preserve the last published observation and require Reset.
Action state and commanded targets are runtime data, never saved scene edits.

`POST /api/actions/joints` accepts the same request used by the native panel;
its response acknowledges acceptance. `snapshot.action` and the state stream
report execution evidence and start/finish steps. `POST /api/actions/cancel`
addresses the active operation by ID. RGB-D camera capture now uses a separate
typed owner operation and calibrated frame receipt; task-specific streaming
observations remain additions for a concrete task.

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

## Scene configuration, live state, and rendering

- **Scene definition:** a stable session scene ID, monotonic version, asset
  references, entity IDs, saved initial root/joint poses, and controller choice.
- **Simulation state:** root/joint/link poses, velocities, detected contact count,
  step/time, episode counter, and errors. Snapshots are immutable; the scene ID
  plus episode counter identifies an episode.
- **Render description:** shared MJCF specs and a compiled mapping of root and
  joint addresses, body names, and geometry ownership. The viewport computes
  kinematics only; integration tests compare every Go2 link against physics.

The catalog bundles pinned Go2 and Go1 assets, preserving source MJCF, meshes,
masses, inertias, collision shapes, friction, joint limits, motors, and license.
Go1 uses mjlab's XML position-actuator adapter and source gains/force limits;
Go2 uses the existing source-motor PD adapter. Controller profiles are validated
against their assets. Spawn prepares and checks the replacement physical world
before publishing it.
Additional models use a thin `robot_library.py` adapter to the pinned
`robot_descriptions` catalog and downloader. Discovery reads metadata without
network access. A native human selection gates each SDK download; an isolated,
cancellable worker validates source position-actuator compatibility before
atomically publishing a revision-specific, hashed package with its license.
Downloads never mutate the interactive scene. The same installed-source resolver
feeds physics, rendering, cameras and project validation; Spawn still crosses the
single owner's transactional boundary. Downloaded models add no training tasks.
See [robot discovery](harness-tools.md#robot-discovery-and-downloads) for cache,
portability, compatibility and verification limits.
No arbitrary file paths are accepted by Spawn. Source home angles become saved
joint targets; they are not interpreted as raw motor torques. mjlab's PD control
runs inside the physics adapter on every timestep, with torques clamped to the
original motor limits. Go1's source XML position actuators receive held/reference
positions directly through mjlab. Both bases are floating.
Menagerie's cone/impratio options apply to the combined world. Unsupported
MJWarp CCD modes are disabled so the original collision margins can remain.

Typed `SpawnRobot` and `RemoveRobot` operations carry the current scene version
and are accepted only while paused. The owner builds and checks a replacement
engine before swapping. Failed rebuilds preserve the old engine, scene, clock,
and observations. Cancelled queued edits are skipped like lifecycle controls.

Successful edits increment scene version and episode, reset time, and restore
**all objects to their saved initial poses**. Four separated bays bound capacity.
Removed IDs are not reused. A future state-preserving editing mode needs its own
explicit state transfer contract. Snapshot revisions count publications; they
are distinct from scene versions. Future plans/actions must validate scene and
robot identity before execution.

`CreateEnvironment`, `AddObject`, `UpdateObject`, `RemoveObject`, `AddCamera` and
`RemoveCamera` use this same transaction path. Definitions store terrain generator
settings/seed and camera mounts. Static primitives join terrain geometry; dynamic
primitives remain independent rigid bodies. The shared generator adapter keeps
physics/rendering/training geometry consistent. A saved pose edit is explicitly
an edit, rather than evidence of a robot executing a physical motion.

`CaptureCamera` calls mjlab's actual sensor on the paused owner and returns a
finite `CameraFrame` with world pose, intrinsic calibration, version/episode and
step/time. No clock is advanced. The harness saves PNG/NPY/JSON files and gives
the language policy metadata through `CameraArtifact`; tensors stay inside the
engine. Capture storage is bounded and agent paths are not accepted. The native
Cameras panel shows the last frame. Vision-model input, synchronized continuous
sensor recording and demo datasets are separate future adapters.

The optional headless API exposes `GET /api/robots`, `POST /api/scene/spawn`, and
`POST /api/scene/remove` through these same operation types. It still requires
injection of the existing editor session before it can control that editor.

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

The current feed includes articulated joint/link state and a world contact
count. It is a viewport observation, not a complete robot or VLA interface.
Define task observations deliberately: joint state, proprioception, task state,
contacts, camera data, and their timestamps/frame conventions. The native viewport camera is an editor
camera; robot sensor observations must come from a calibrated simulation sensor
pipeline.

An agent adapter translates those observations and exposes bounded capabilities.
It does not embed planning, controller, or physics implementations in an LLM
prompt. It reads results and decides the next operation. This lets the same
capability be verified with a human or scripted client before a model uses it.

## Training execution mode

Headless training uses mjlab task environments with explicit observations,
actions, rewards, resets, and termination conditions. It must not depend on an
open editor or the interactive session's wall-clock pacing.

Reuse scene assets, action conventions, controllers, and task definitions where
appropriate. An interactive session and a vectorized training environment have
different stepping and batching requirements; do not force the studio's latest
snapshot stream to become a training interface. Keep GPU allocation and training
job ownership explicit. The Go2 learning service implements this separation;
its sampled training view and evaluated pose replay are distinct from interactive
continuous policy control.

## Development rule

Implement and verify one capability at a time. Preserve the command/physics
boundary in every commit. Extend contracts when a real robot, sensor, planner,
or recorder needs them; do not create empty plugin systems or pretend agent
features ahead of working physics.

Delegate algorithms and infrastructure to established libraries, following
[the library-first policy](../.cursor/rules/library-first.mdc). Workshop supplies
domain contracts, validation, lifetime coordination, native UI, and thin adapters.
Use mjlab's PD implementation and Ruckig's motion generation; choose IK/planning,
recording, training, and agent libraries against concrete later requirements.
Pin and verify compatibility and licensing rather than writing replacement
controllers, solvers, trajectory math, or dataset formats.

See [the roadmap](roadmap.md) for commit-sized increments and completion gates.

## External authoring boundary

The optional `assets` group uses a persistent `EnvironmentService` and registered
Blender SDK adapter. Authoring Python executes only in isolated external Blender;
the editor and physics owner receive portable typed mesh definitions. Generated
scenes (a model's script, run once per seed) and imported files (`.blend`, `.glb`)
share one path: the sandbox only describes the evaluated scene, and the host worker
re-checks it, builds convex shapes with Trimesh and CoACD, splits it into a few
multi-material static entities and finds a spawn with the validation world's own
MuJoCo check.
Baked lightmaps are stored once; each renderer (classic OpenGL for the editor,
mujoco_warp for robot cameras) derives its own material calibration when it compiles.
Photos are views, not simulation: the viewport's posed MuJoCo geoms (and an import's
packed scene) render through Cycles in the same sandbox and never touch the owner. Physical spawn probes
run in an independent validation world; imports use `LoadEnvironment` on the
existing owner and retain transactional warmup/rollback. The native Environments
tab and language client inspect the same managed jobs and validation records.

Seed/split, generator/geometry hashes, library versions, exported source and
immutable training/evaluation scenes retain provenance. If present, a validated
held-out variant is used for baseline and learned-policy evaluation/replay;
training preview remains bound to the training layout. Mesh arrays stay in
portable snapshots/project files and are omitted from text-model responses.
See [contracts, setup and limits](blender-environments.md).
