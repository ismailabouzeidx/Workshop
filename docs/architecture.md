# Workshop architecture

## Contents

1. [Status](#status)
2. [The central decision: one owner of the world](#the-central-decision-one-owner-of-the-world)
3. [Components](#components)
4. [Simulation lifecycle](#simulation-lifecycle)
5. [Desktop application](#desktop-application)
6. [Agents](#agents)
7. [Robot actions](#robot-actions)
8. [Scenes, robots and cameras](#scenes-robots-and-cameras)
9. [Arm planning](#arm-planning)
10. [Demonstration recording](#demonstration-recording)
11. [Observations for agents](#observations-for-agents)
12. [Training](#training)
13. [External authoring (Blender)](#external-authoring-blender)
14. [Development rules](#development-rules)

## Status

**Implemented:**

- Native scene workspace.
- Go2 and Go1 spawning.
- Typed world and terrain editing.
- RGB-D camera captures.
- Library-backed joint actions.
- Language and reference clients.
- Configurable library-backed learning jobs.

**Verified:**

- Live local Ollama discovery.
- Training-job selection.
- A physically evaluated Go2 forward-walking policy.
- A fixed-base Panda picks and places objects with collision-checked planning.
- Synchronized demonstration recording through the simulation owner and its camera sensors.

**Partly verified:** Go1 and terrain learning paths have smoke checks only. Learned stair and
rough-terrain skills are not established. See [tools](harness-tools.md).

## The central decision: one owner of the world

Workshop is the **harness** around the robotics environment. It provides observations, tool
contracts, validated execution, cancellation and physical feedback.

- **The simulation owns the world.** One session, one thread, one clock.
- **Everything else is a client:** the viewport, the person, the planner, a policy and the agent.
- **Clients submit validated operations and read observations.** They never mutate physics
  objects or advance a second clock.
- **The local scripted workflow is a reference client.** It verifies the harness end to end.
- The language client and the arm planner submit movements through the same boundary.
- The recorder samples at the same execution boundary.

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
    P[Arm pose IK and OMPL] -->|planned joint movements| G
    S -->|observations and applied actions| R[Dataset episode writer]
```

## Components

| Boundary | Owner | Responsibility |
|---|---|---|
| Contracts | `backend/workshop/contracts.py` | Shared command vocabulary and structural physics interface |
| Scene/state | `backend/workshop/scene.py` | Saved definitions, scene/episode identity, live joint and body state |
| Project files | `backend/workshop/projects.py` | Versioned documents, supported scene validation, atomic writes |
| Project lifecycle | `backend/workshop/desktop/workspace.py` | New chat, saved conversations, one editor/session at a time |
| Physics | `backend/workshop/engine.py` | mjlab construction, stepping, reset, physical transforms |
| Session | `backend/workshop/session.py` | One owner thread, serialized commands, fixed timestep, publication |
| Arm planning | `backend/workshop/arm_planning.py` | Snapshot-based gripper IK, OMPL path checks and physically verified transfers |
| Transport | `backend/workshop/app.py` | HTTP validation and WebSocket delivery |
| Native client | `backend/workshop/desktop/bridge.py` | Nonblocking commands, latest snapshot, session activity |
| Editor view | `backend/workshop/desktop/scene_view.py` | The scene in a plain Qt widget: camera, selection, decorations; also training and replays |
| Rendering | `backend/workshop/filament.py` | MuJoCo's Filament renderer, offscreen; every view's and video's frames |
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
| Data collection | `backend/workshop/collection/` | Control-rate episodes, bounded image writer, LeRobot v3 and COCO exports |
| Cameras | `backend/workshop/cameras.py` | mjlab sensor setup and bounded, calibrated RGB-D capture artifacts |
| Controller | `backend/workshop/controller.py` | mjlab PD bound to preserved source motors |
| Robot actions | `backend/workshop/actions.py`, `execution.py` | Typed goals, execution IDs, convergence, cancellation, timeouts |
| Reference trajectory | `backend/workshop/motion.py` | Bounded joint trajectories delegated to Ruckig |
| Render model | `backend/workshop/desktop/render_model.py` | Model compilation with the scene's look, and stable body/joint/geometry mappings |
| Worlds | `backend/workshop/worlds/` | Catalog models, structures and PBR surfaces as physical scene entities; lights, HDRI sky and atmosphere for Filament; the agent's looks and physics checks |
| Render assets | `backend/workshop/assets.py` | Content-addressed project textures and render meshes, verified on read |

**Rules that hold across components:**

- Only the owner thread calls the engine.
- The editor contains no physics logic.
- API validation and direct Python clients share the same command types.
- Unknown commands, unknown assets and extra HTTP arguments are rejected.

## Simulation lifecycle

### Controls

| Control | Effect |
|---|---|
| Pause | Keeps the state. |
| Step | Advances one physics timestep while paused. |
| Reset | Restores the initial scene and starts a new episode. |

- A request cancelled **before** the owner accepts it is skipped.
- An accepted command completes.
- Cancelling a request is different from cancelling a robot movement.

### Faults

- **Runtime physics fault:** the last published state and clock stay visible. Reset is required.
- **Initialization failure:** it can be retried.

### Prepare

Prepare builds and warms the physical world on the owner thread.

- Snapshots publish `ready=false`, `status=initializing`, and a `preparation` stage of `building`
  or `warming`.
- Warmup runs a real controller/physics step, validates it, then resets to the saved state.
- Warmup never changes the step, time or episode counters, or the saved scene.
- A world is ready only after its restored state passes validation.
- Prepare is idempotent. It keeps both running and paused state of an existing world.
- Play and Step still prepare lazily for headless callers.
- A scene rebuild prepares and validates its replacement before the swap. If that fails, the
  replacement is closed and the old world stays.

### Conventions

- Meters, Z-up world.
- Quaternions are `(w, x, y, z)`.
- Joint positions in radians, velocities in radians per second.
- The viewport uses the same conventions, with no conversion.

## Desktop application

### Process model

- A native Qt process. No browser, embedded web engine, Node.js or required HTTP server.
- **Qt owns** the graphics context and the GUI thread.
- **The session owns** its physics thread and clock.
- `SessionBridge` submits commands without waiting on the GUI thread:
  - Completion returns through a queued Qt signal.
  - A 30 Hz timer reads the latest immutable snapshot.
  - Engine start-up and stepping cannot block the editor event loop.
- Closing the window stops the bridge, closes the session, and frees the renderer on the thread
  that made it.

### Projects

- **Start:** the app opens at a chat composer. A draft stays local. The first send creates an
  empty project and adds it to the sidebar. Explicit project creation is also available.
- **File:** each project is a versioned `project.workshop` document in its own directory.
- **Open:** the file is validated before the current project closes. Its saved scene goes into a
  new session.
- **Saved:** scene definitions and the next robot ID. Removed IDs are never reused.
- **Not saved:** runtime joint/body state, GPU buffers, clocks and editor layout. Each opening
  starts a fresh session at the saved poses. Episode counters are local to that session.
- **Writes:** a temporary file, then an atomic replace.
- **Preferences** (outside the project): recent-project paths, chat titles, splitter widths.
- **Assets:** the file references bundled robot catalog assets and embeds portable static mesh
  geometry for generated worlds. Format migration is a later extension.
- Each recorded take has its own UUID and stores the scene identity it came from.

**Format version 2:**

- Generated meshes can carry a render appearance: a UV-mapped OBJ and an albedo texture.
- Files are in the project's `assets/` folder, referenced by SHA-256 (`backend/workshop/assets.py`).
- Version 1 files open unchanged and save as version 2.
- Reads verify each file's hash once per on-disk state.
- The viewport, robot cameras and replays load appearance through `geometry.add_mesh_geometry`.
- Training and validation compile only the physics geometry. Textures never use training GPU memory.
- A missing or changed file falls back to the physics proxy, with a viewport notice. Camera
  captures record `appearance_complete`.
- Limit: 16 textures and 8 M texels per scene.

**Switching and closing:**

- The first project prepares after the editor appears. Later switches prepare while Qt builds
  the next editor.
- The viewport compiles furnished scenes on its render-model worker. Progress messages explain
  the wait. Play stays disabled until the world is ready.
- Warp's kernel cache persists across projects and launches. Compiled runtime objects are never
  saved in project documents.
- The editor asks about unsaved scene edits before it closes. A failed save or Cancel keeps the
  open world. Pending scene edits finish first.
- Closing during preparation requests shutdown without blocking the GUI thread. The next world
  opens only after that owner stops. GPU compilation in progress cannot be interrupted safely.
- Other shutdowns use a bounded join, and retire the owner in the workspace if necessary.

### Sidebar and layout

- **Rename** updates the registry. **Delete** removes the transcript and registry entry, but
  keeps the project and its simulation assets.
- **Switch** with one click, through the same save/cancel/close lifecycle. A second session starts
  only after the first closes. Clicking the current project keeps its owner and active task.
- **Chat + scene** (default): conversation and live viewport side by side.
- **Scene mode:** hides the chat and shows entities. Widgets, bridge, session and agent runtime
  stay the same. Each mode keeps its splitter widths.
- **Inspector:** maps clicks to entities, static copies and the authored object that owns each
  face of an imported surface. For older packed worlds without source names, the render worker
  finds connected mesh parts with trimesh.
- Properties and task artifacts open on demand. The floor grid is off by default.

### Viewport

- The viewport has its **own CPU MuJoCo model and data**, used only for display.
- Shared primitive/Menagerie construction keeps shapes, body hierarchy and joint identity aligned.
- Published root and joint poses update the render data. `mj_kinematics` refreshes transforms;
  `mj_camlight` places the lights.
- The viewport **never** calls `mj_step`, reads GPU buffers or changes the engine's data.
- Render models compile on a worker and install on the GUI thread. Results for old scene
  versions are discarded.
- Collision group 3 is hidden in rendering and kept in physics.
- Picking (`mjv_select`) maps mesh geometry to its owning entity.
- Grid, selection outlines, camera and layout are local presentation state.

### Rendering (MuJoCo's Filament renderer)

**What:** Filament draws every view: the editor, live training, replays and evaluation videos
(`training/video.py`).

- `workshop/filament.py` renders offscreen through MuJoCo Studio's scene object
  (`mujoco.studio.native_viewer_cc.ModelScene`). It reads the model's lights, materials and
  `filament.*` settings, and draws MuJoCo's decorations. A frame looks as MuJoCo Studio draws it.
- The view (`desktop/scene_view.py`) is a plain `QWidget`. It draws a frame only when something
  changed, at most every 16 ms. Qt playback buttons float over the scene.
- Filament objects belong to the thread that made them (the GUI thread) and are freed there.
- A selected robot gets MuJoCo's highlight; other entities get a box outline. Scene cameras show
  their frustums. The grid is drawn as decoration lines.
- **Sun Shadows** in the viewport header turns shadows off.
- Viewport errors are separate from physics faults. Reset View (Home) retries the renderer
  without changing the physical world.
- The editor camera is not a robot sensor. The robot RGB-D camera (mujoco_warp) is a separate
  renderer and part of the simulation.

**Why:**

- The person, the agent and the videos see **one** renderer.
- Earlier, three renderers (Cycles photos, a three.js view in Qt WebEngine and MuJoCo's classic
  OpenGL view) drifted apart, and the agent judged pictures the person never saw.
- Filament ships with MuJoCo 4.0.1 (`mujoco-studio`, Apache-2.0). Moving to it upgraded MuJoCo,
  mujoco-warp and mjlab together.
- A Studio window docked into Qt kept its own frame and panels. In 4.0.1 only Studio's headless
  OpenGL mode works, so Workshop renders offscreen itself and paints the frames.

### Optional HTTP/WebSocket adapter

- For headless clients only. Its standalone launcher creates a **separate** session.
- To let an external client control the open editor, inject the editor's session, with explicit
  lifetime and access control.
- Never start a second world and present its state as the editor's world.

## Agents

### Workspace

- Project navigation follows [Codex](https://openai.com/codex/); conversation beside an artifact
  follows [Claude](https://claude.com/product/overview).
- An empty project shows a rotating greeting, a compact composer and starter prompts. Starter
  buttons fill the composer and never submit actions.
- The composer grows with text and stays at the bottom.
- Robot selection stays in the scene, independent of the model choice.
- Questions appear inline. Answers and failures stay in the transcript.
- **Activity** (project header) opens execution, traces, evidence, training, cameras and
  environments in a separate window. **Tools** opens the contract inspector.

### Conversation and run records

| Item | Where | What it holds |
|---|---|---|
| Conversation (`Conversation`) | `.workshop/conversation.json` | At most 40 prose turns and the draft. Pydantic-validated, atomic replace. |
| Context for a new request | the last 10 turns | Each turn's request, the opening sentence of its answer and its measured outcome. Not the full answer: a claim is not evidence (Failure Matrix F9). |
| Run record (`RunRecord`, `agents/models.py`) | `.workshop/runs/<run id>.json`, written by `AgentRuntime` when a run ends | The `AgentRun` with timed stages, one `ModelCall` per reply (LangChain `usage_metadata` tokens, provider cost, tools, retries, errors), and the final environment snapshot. |
| Export | a file the person chooses | The latest `AgentRun`, without the snapshot. |

- Past tool calls, callbacks and scene transactions are **never** submitted again or restored.
- Each run discovers capabilities and validates the current scene and episode identity.
- Saving a record never changes the run's status. A save failure shows in the Agent panel.
- Records stay local. Nothing goes to LangSmith or any tracing service.
- Switching project never continues or replays a completed physical action.

### Environment port

`Environment` is a Python protocol with three methods: `observe`, `capabilities` and `submit`.

- Immutable domain snapshots, advertised named-joint limits, and the same typed operations as
  the human controls.
- Scene UUID, version and episode bind a run to its world.
- The port exposes **no** Qt, tensors, MuJoCo, Genesis or rendering objects.
- `SessionEnvironment` injects the editor's `SimulationSession`. Asset metadata stays inside it.
- **Interactive tools:** `observe`, `move_joints` and `cancel_action`. Capability discovery says
  which ones the selected robot and backend support.
- **Lifecycle controls** (Prepare, Play, Pause, Step, Reset) are separate from robot actions and
  shown separately.
- **Portability:** the port is a seam, not proof of cross-engine support. The renderer, asset
  loader and controllers are mjlab/MuJoCo-specific. A Genesis adapter must advertise its real
  capabilities and pass a concrete workflow before portability is claimed.

### Tool catalog

- `agents/tools.py` describes the implemented tools. Request and result JSON schemas come from
  the Pydantic execution models.
- The **Inspect tools** dialog reads this catalog and live capabilities. It shows availability,
  contracts and joint limits, without submitting operations or preparing physics.
- **Supported** is different from **available now**: a movement can be supported but wait for
  preparation or a busy action channel.
- A description alone never adds support. A new tool needs a validated implementation and
  physical verification before it is advertised.

### Tool discovery and limits

- The model starts with only `discover_tools`. It returns a typed catalog, joint limits, units,
  world identity and the discovery groups.
- **Groups:** core (robot actions and the learning lifecycle), objects, world, robots, cameras
  and training. Each group binds its own contracts, with `observe` and discovery.
- Middleware filters bindings to the tools the backend actually advertises, plus the bounded
  `simulate` utility. An advertisement never grants an unimplemented operation.
- Every call revalidates the run identity. Movements also validate robot ownership and the
  `MoveJoints` model.
- Parallel tool calls are rejected before execution.

**Run limits** (`agents/language.py`):

| Limit | Value |
|---|---|
| Model calls per run | 48, plus 24 per training attempt |
| Tool calls per run | 64, plus 24 per training attempt |
| Working time | 1 hour. Waiting for the person or for training does not count. |
| One model request | 10-minute timeout; 32,000 output tokens (8,192 for Ollama) |
| Rejections without progress | 5, then the run ends |

- **Rejected call:** invalid arguments, a stale scene version, a duplicate ID or an undiscovered
  tool. It has no effect, is recorded as `rejected`, and goes back to the model as an error.
- Any other successful call (not rediscovery or `observe`) resets the rejection count, so a long
  task can recover.
- A changed world, cancellation or an execution failure ends the run at once.
- A request's training budget bounds the GPU time of its attempts.
- The owner still enforces joint/motor limits, finite arguments, episode identity, convergence
  and action deadlines.

### Reference profile (`go2_joint_check`)

- Runs with LangGraph 1.2.14 (MIT, Python 3.10+) on a separate worker.
- Steps: inspect → settle → reach → return → verify.
- It records the held starting target, starts physics, waits two simulation seconds, calls
  `MoveJoints` twice, checks measured positions and velocities, and pauses the session.
- Tool acceptance is different from completion.
- The movement executor still owns Ruckig references and mjlab PD on the physics thread.
  LangGraph only schedules the graph.

### Language agent

**Providers:**

- Ollama through `langchain-ollama` 1.1.0 and SDK 0.6.3.
- OpenRouter through `langchain-openrouter` 0.2.8 and SDK 0.10.8 (the default).
- LangChain 1.4.4 `create_agent` runs the model/tool loop on LangGraph. Workshop writes no
  sampling or parsing code.
- A model factory can be injected for tests. Model and provider types never cross the port.
- Licenses: the LangChain integrations are MIT; the OpenRouter SDK is Apache-2.0.

**One task at a time:**

- While a run owns the workflow, playback, reset, editing and manual controls are locked.
- Physical failures, missing capabilities, changed episodes and stalled physics become visible
  failed runs.
- **Stop** interrupts inference, cancels only the run's own action, holds its last reference and
  pauses without reset. Graph results are always collected, also when Stop races completion.
- Closing the project stops the task before it releases the session.

**Movement feedback:**

- The adapter records acceptance and the action ID, runs Play, waits for the executor's final
  state, records measurements and pauses.
- The model gets the real physical result. Each final message names every requested joint's
  measured position, target and error.
- A movement ends when its joints settle, so the reported position is where they stay:
  - Settled within tolerance: success.
  - Settled outside tolerance and unable to get there before the timeout: early failure,
    "settled outside" (`execution.py`, `SETTLE_*`).
  - Never settles: ends at its timeout.
- `simulate` runs the same owner for 0.1–5 seconds. Physics pauses between calls while inference
  runs off the GUI and physics threads.
- Scene transactions reset saved poses through the owner. They do not count as robot movements.
  After a successful transaction, the run adopts its version, episode and selection in
  `current_identity`.

**What a run's status means:**

- `completed` means the policy ended. It is different from the reference profile's verified
  `succeeded`, and from each movement's physical status.
- A model's statement never certifies task success.
- Invalid tools, stale worlds, inference errors and exhausted limits stay explicit.

**Budget:**

- A request can carry `budget_usd`. Spend is metered from the cost OpenRouter reports for each
  reply (`AgentRuntime.charge`) and shown to the model with every tool result.
- Generation tools measure the cost of a draft cycle and turn the last affordable one into the
  final build.
- When the budget is used up, no tools are bound and the model is asked to answer in text. The
  run ends `completed`, with the scene already loaded. The record carries `spent_usd`.

**Training handoff:**

- An accepted learning job goes to the persistent training owner. The model turn can check its
  status once, then ends. It cannot poll the editor to wait for learning.
- Later prompts can discover, list, inspect or cancel jobs.
- Stop cancels a job that this turn started. An inference failure does not cancel an accepted job.
- Closing the project cancels its active learning worker.
- The training-owner thread spawns and reaps the worker, never the short-lived agent thread.

**Model setup and keys:**

- Ollama installation, model downloads and its server are external setup.
- The Model dialog remembers provider and model in QSettings. The OpenRouter model list is
  fetched with Qt Network and shows text and tool support.
- An API key is saved with `keyring` 25.7.0 (MIT, Python ≥3.9) in the OS credential store, separately from
  QSettings and projects. A locked store is reported as session-only.
- Saved choices take precedence over `.env`, which also accepts `OPENROUTER_API_KEY`.
- Keys never appear in project files, run records or the connection's repr.
- Tasks and tool observations are sent to OpenRouter and the selected model provider.
- SDK retries are disabled. Requests to Claude models carry OpenRouter's `cache_control` with a
  one-hour entry, so each turn reads the transcript from the prompt cache.
- Provider choice never changes the tool contracts.

**Verification:** tests run the real agent framework, SDK serialization and native GPU workflow
against model and HTTP fixtures. The Go2 training prompt also ran through a live local Ollama
`qwen3:1.7b`, which discovered tools and started the real learning worker. This verifies the
handoff, not arbitrary task claims. No checkpoint or retry replays physical actions; a resumed
task starts a new run.

### MCP server

**Over stdio:** `python -m workshop.agents.mcp_server --project DIR`, on the official `mcp` SDK
2.3.0 (MIT).

- Lists every contract except `discover_tools` (the client sees the full list) and `ask_user`
  (the client has its own user), with schema, rules and read-only/destructive hints.
- Runs each call through `LanguageTools` on a hosted run (`AgentRuntime.host`/`release`): the same
  validation, the same typed commands into the one session and the same stage record. No model
  of its own.
- Calls run one at a time. Pictures and camera captures return as image content.
- The scene is saved when the client disconnects.
- Physics and Blender output go to stderr, never into the protocol stream.

**Over loopback HTTP, from the running editor:**

- `LoopbackServer` uses the SDK's Streamable HTTP transport, served by uvicorn on a background
  thread, while the switch in Model setup is on.
- `McpHosting` owns the switch, remembers it and the port, and stops the server when the project
  closes.
- Binds `127.0.0.1` only. Another Host gets 421; another Origin gets 403.
- One client at a time (`ToolHost.attach`):
  - A handshake client holds the run until its session ends.
  - A 2026-07-28 client (no handshake) holds it by its declared identity while it calls.
  - Either gives the scene back after `IDLE_SECONDS` without a call.
- `AgentRuntime.hosted` lets the Agent panel show the client's stages live, say who is connected,
  and keep the person's prompt and playback controls waiting.

**Command-line agents** (`agents/mcp_clients.py`, for Claude Code and Codex):

- Finds their executables, and knows the line that registers Workshop permanently.
- Opens one in a terminal with the server registered for that run only (`--mcp-config` for
  Claude Code; a `-c mcp_servers.workshop.url=` override for Codex).
- Writes their notes to the project's `.workshop/agent/` folder.
- The notes and the server's `instructions` are one guide: the prompt in `language.py` is split
  into the loop's own rules and a shared `DOMAIN_GUIDE`, under Codex's 32 KiB limit.
- `ModelConnection` treats these agents as self-hosting providers (`hosts_agent`). Send opens the
  agent with the message instead of starting a run.

### Scene authoring by the agent

- **Composition:** a catalog group in a local frame, or a starter set through `furnish` (reading
  pair, reference bookcase, radio bench). Both submit one versioned `ComposeWorld` operation.
- Repeated volumes share a mesh and keep their own poses and selection IDs.
- Numbered shelves use the support's convex collision geometry.
- For worktops and overhangs, SciPy's linear solver finds the first vertical contact between the
  convex pieces. MuJoCo measures the contacts in `check_world`.
- Composition notes flag facing, reach and sightlines around coffee tables. Room panels follow
  door and window cuts. Sign text is a textured face, visible in the viewport and robot cameras.
- **Reference images:** a photo or sketch is stored as a resized JPEG in the project's asset store.
  The request carries its hash. The author and critic can see it; an MCP client can request it.
  Focus views fit the named objects' render geometry to the requested perspective and aspect.
- **Custom fixtures:** the structure pipeline publishes convex pieces as one rigid entity.
  Separate entities keep their own mass, selection ID and support geometry.
- **Arm reach check** (optional): fits the fingertip site to named points with MuJoCo's site
  Jacobian and SciPy bounded least squares. It measures reach under joint limits only. Grasp
  success and collision-free motion need a rollout.

## Robot actions

**Simulator controls are not robot actions.** `play`, `pause`, `step` and `reset` control the
simulation lifecycle. They are not an action space.

### `MoveJoints`

- **Request:** entity ID, scene UUID and version, episode, named absolute joint targets (radians),
  minimum duration, timeout and position tolerance.
- **Validation:** source joint limits check the goals and the trajectory extremes.
- **Reference:** Ruckig makes a point-to-point path with limits of 0.5 rad/s, 2 rad/s² and
  10 rad/s³. This is reference generation, not collision-aware planning.
- Unspecified joints keep their held targets. Names map explicitly to the engine's joint order.

### Controller

- mjlab's `IdealPdActuator` computes and clips torques. It binds to the existing Menagerie
  motors; it does not replace the XML actuators.
- **Gains:** home 45 N·m/rad and 3 N·m·s/rad. Requested joints switch to 150 and 5 for position
  control; other joints keep theirs.
- Gains stay while a completed or cancelled target is held. They reset to home with the saved pose.
- Motor parameters and force limits are not changed.
- Controllers and reference targets update every physics tick (1/240 s).

### Execution lifecycle

`queued → running → succeeded / failed / cancelled`

- One movement at a time per session, with one bounded latest execution record.
- An accepted goal is `queued` while paused and `running` from the next physics step.
- **Completion** checks the measured target error and a joint speed of at most 0.1 rad/s, at 30 Hz
  of simulation time, also at the deadline. A finished reference alone never counts as success.
- **Pause** freezes its clock. **Step** advances it once.
- **Cancel** holds the last reference with zero target velocity.
- **Timeout** reports failure without a physics fault.
- **Reset, closure or a physics fault** ends an active action explicitly.
- Scene edits require cancellation first.
- Action state and commanded targets are runtime data, never saved scene edits.

### HTTP

- `POST /api/actions/joints` takes the same request as the native panel and acknowledges it.
- `snapshot.action` and the state stream report execution evidence and start/finish steps.
- `POST /api/actions/cancel` cancels the active operation by ID.

### Future actions

- A high-level agent may request a grasp, a planned end-effector move or a bounded policy
  rollout. A VLA policy may produce continuous action chunks.
- All of them use the same validated executor and controller. The executor applies the next
  action at the control tick; mjlab steps physics at its own timestep, with explicit decimation.
- Before an agent gets a long operation, define its ID, lifecycle states, cancellation, timeouts,
  ownership and resource limits. Its response reports execution evidence, not only receipt.

## Scenes, robots and cameras

### Three kinds of state

| State | Contents |
|---|---|
| Scene definition | Stable scene ID, monotonic version, asset references, entity IDs, saved root/joint poses, controller choice |
| Simulation state | Root/joint/link poses, velocities, contact count, step/time, episode counter, errors. Immutable snapshots; scene ID + episode identifies an episode. |
| Render description | Shared MJCF specs and a compiled mapping of root/joint addresses, body names and geometry ownership. The viewport computes kinematics only; integration tests compare every Go2 link against physics. |

### Robots

- **Bundled:** pinned Go2 and Go1, with their source MJCF, meshes, masses, inertias, collision
  shapes, friction, joint limits, motors and license.
  - Go1 uses mjlab's XML position-actuator adapter and the source gains and force limits.
  - Go2 uses the source-motor PD adapter.
  - Both bases are floating. Controller profiles are validated against their assets.
- **Downloaded:** other models through a thin `robot_library.py` adapter to the pinned
  `robot_descriptions` catalog.
  - Discovery reads metadata without network access.
  - The person selects each download.
  - An isolated, cancellable worker compiles the source and checks its actuator interface, then
    publishes a revision-specific, hashed package with its license.
  - Downloads never change the interactive scene.
  - Physics, rendering, cameras and project validation use the same installed source.
  - Training uses the same actuator interface. Source mechanisms keep their control channels,
    including tendon and site transmissions.
  - Details: [robot discovery](harness-tools.md#robot-discovery-and-downloads).
- **Spawn:** no arbitrary file paths. Source home angles become saved joint targets, not torques.
  The replacement world is prepared and checked before it is published.
- **Control:** mjlab PD runs inside the physics adapter on every timestep, with torques clamped to
  the original motor limits. Go1's position actuators receive held/reference positions directly.
- Menagerie's cone/impratio options apply to the combined world. Unsupported MJWarp CCD modes are
  disabled so the original collision margins can stay.

### Scene edits

**Operations:** `SpawnRobot`, `RemoveRobot`, `CreateEnvironment`, `AddObject`, `UpdateObject`,
`RemoveObject`, `AddCamera`, `RemoveCamera`.

- Each carries the current scene version and is accepted only while paused.
- The owner builds and checks a replacement engine before the swap. A failed rebuild keeps the
  old engine, scene, clock and observations.
- Cancelled queued edits are skipped.
- A successful edit increments the scene version and episode, resets time and restores **all
  objects to their saved initial poses**.
- Four separated bays bound capacity. Removed IDs are not reused.
- Snapshot revisions count publications; they are different from scene versions.
- A saved pose edit is an edit, not evidence of a physical robot motion.
- Definitions store terrain generator settings and seed, and camera mounts.
- Static primitives join the terrain geometry. Dynamic primitives stay independent rigid bodies.
- One generator adapter keeps physics, rendering and training geometry the same.
- A future state-preserving edit mode needs its own state-transfer contract.

### Cameras

- `CaptureCamera` runs mjlab's sensor on the paused owner. It does not advance the clock.
- It returns a finite `CameraFrame`: world pose, intrinsic calibration, version/episode and
  step/time.
- The harness saves PNG, NPY and JSON files. The language policy gets metadata through
  `CameraArtifact`; tensors stay in the engine.
- Capture storage is bounded. Agent-supplied paths are not accepted.
- The Cameras panel shows the last frame.
- The dataset recorder copies the same calibrated sensor arrays on scheduled physics steps.

### Headless API

`GET /api/robots`, `POST /api/scene/spawn` and `POST /api/scene/remove` use the same operation
types. They still need the editor's session injected before they can control the editor.

## Arm planning

- The planner reads live joint and object poses into a MuJoCo kinematic model.
- SciPy solves a bounded fingertip pose. OMPL checks the joint path against the observed scene.
- The planner runs outside the simulation thread.
- The owner validates the expected step and scene/episode identity before it accepts each movement.
- Ruckig supplies synchronized references along each planned segment.
- The transfer result includes measured finger contact, object lift and final placement.
- Human controls, scripted tests, trajectory replay and model actions all use this execution path.
  None may teleport a robot to show a successful movement.
- Details: [tool requests and physical acceptance criteria](arm-planning.md).

## Demonstration recording

**The 30 Hz viewport feed is for viewing only.** It can skip steps and is not a dataset.

The recorder samples the **applied** actions and their observations at control time:
`observation_t, applied_action_t, next_observation, termination/result`. An intended trajectory
or a tool call alone is not an executed demonstration.

**Each episode records:**

- Episode ID, simulation step/time, seed and scene version.
- Scene, model, controller and action-space versions.
- Ordered robot state, applied actions, and relevant contact/task state.
- Camera observations when required, with timestamps and calibration.
- Termination reason, execution failures and missing samples.

**Rules:**

- Pause creates no extra samples. Reset starts a new episode.
- An asynchronous writer keeps disk and video work off the physics thread. Its queue is bounded.
- Recording failures are explicit. A dataset with missing frames must never look complete.
- RGB, depth and instance maps are encoded on the writer thread.
- The editor, the language agent and the MCP server send the same recording commands.
- A separate process exports saved episodes with the LeRobot or COCO SDK.
- Details: [data collection](data-collection.md).

## Observations for agents

- The current feed has articulated joint/link state and a world contact count. It is a viewport
  observation, not a complete robot or VLA interface.
- Define task observations on purpose: joint state, proprioception, task state, contacts, camera
  data, timestamps and frame conventions.
- Robot sensor observations come from a calibrated simulation sensor, never from the editor camera.
- The agent adapter translates observations and exposes bounded capabilities. It does not put
  planning, control or physics into a prompt. It reads results and chooses the next operation.
- So the same capability can be verified with a person or a script before a model uses it.

## Training

- **Headless.** Training uses mjlab task environments with explicit observations, actions,
  rewards, resets and terminations. It never depends on an open editor or the interactive clock.
- **Separate from the interactive port.** An injected `TrainingService` owns a headless
  subprocess for mjlab's vectorized Go2/Go1 velocity tasks and RSL-RL PPO.
- **Lifecycle:** discovery and validation show the tasks and batch settings before
  start/status/list/cancel and immutable job evidence.
- **What a job stores:** selected robot, generated terrain, static geometry and explicit
  exclusions. Job UUIDs, agent/world/robot identity, seeds, library configuration, metrics,
  checkpoints and evaluation results live outside the saved scene.
- **What a job cannot take:** shell commands, custom reward code, checkpoint paths, tensors or
  physics handles.
- Each worker owns its training clock. The viewport keeps observing its own session.
- The worker releases the training world before it evaluates the initial and learned policies.
- **Preview:** mjlab's recorder hooks publish a bounded latest pose of training environment zero
  through the typed `TrainingPreview` contract. Files are published atomically, off the physics
  thread. The training view and evaluation replay use the renderer without stepping a world.
  Freezing or closing the view does not cancel the job.
- Reuse scene assets, action conventions, controllers and task definitions where it fits, but do
  not turn the studio's snapshot stream into a training interface. Keep GPU allocation and job
  ownership explicit.
- Details: [the learning workflow](training.md).

## External authoring (Blender)

- The optional `assets` group uses a persistent `EnvironmentService` and a registered Blender SDK
  adapter.
- **Authoring Python runs only in isolated external Blender.** The editor and physics owner
  receive only portable typed mesh definitions.
- **One path for generated and imported scenes** (a model's script run once per seed, or a
  `.blend`/`.glb` file):
  1. The sandbox describes the evaluated scene.
  2. The host worker checks it again.
  3. Trimesh and CoACD build convex shapes.
  4. The scene is split into a few multi-material static entities.
  5. MuJoCo's check in the validation world finds a spawn point.
- **Lighting:** baked lightmaps are stored once. Each renderer (Filament for the editor and
  videos, mujoco_warp for robot cameras) derives its own material calibration when it compiles.
- **Photos are views, not simulation.** The viewport's posed geometry (and an import's packed
  scene) render through Cycles in the same sandbox and never touch the owner.
- **Physical spawn probes** run in an independent validation world.
- **Imports** use `LoadEnvironment` on the existing owner, with transactional warmup and rollback.
- The Environments tab and the language client inspect the same jobs and validation records.
- **Provenance:** seed/split, generator and geometry hashes, library versions, exported source and
  immutable training/evaluation scenes. A validated held-out variant, if present, is used for
  baseline and learned-policy evaluation and replay. The training preview stays bound to the
  training layout.
- Mesh arrays stay in snapshots and project files, never in text-model responses.
- Details: [contracts, setup and limits](blender-environments.md).

## Development rules

- **One capability at a time.** Implement it, verify it, then add the next.
- **Keep the command/physics boundary in every commit.**
- **Extend contracts only for a real need:** a robot, sensor, planner or recorder. No empty
  plugin systems. No agent features ahead of working physics.
- **Library first** ([policy](../.cursor/rules/library-first.mdc)). Workshop writes domain
  contracts, validation, lifetime coordination, native UI and thin adapters.
  - mjlab for control, Ruckig for trajectories, SciPy for bounded pose IK, OMPL for arm paths.
  - Choose recording libraries for the dataset needs.
  - Pin and verify compatibility and licenses. Do not write replacement controllers, solvers,
    trajectory math or dataset formats.
- Increments and completion gates: [roadmap](roadmap.md).
