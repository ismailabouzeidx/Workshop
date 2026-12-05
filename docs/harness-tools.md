# Environment and learning tools

**Inspect tools** exposes the implemented contracts. A language run initially sees
only `discover_tools` and `ask_user`; it can load `core`, `objects`, `world`, `robots`,
`cameras`, `datasets`, `training` or `assets`. Focused discovery keeps the current model context
small. Groups share `observe` and `discover_tools`; switching groups changes the available
bindings. A tool can be in two groups: `objects` is a small part of `world`.
Availability also depends on the selected entity, backend, and device.

| Group | Tools | Behavior |
|---|---|---|
| Assets | `list_external_tools`, `list_materials`, `browse_assets`, `search_assets`, `fetch_asset`, `generate_environment`, `environment_status`, `list_environments`, `cancel_environment`, `validate_environment`, `load_environment` | Isolated Blender authorship of whole scenes built in rounds: a catalog to browse, Poly Haven models, textures and skies downloaded on demand, unbaked drafts with layout reports, then a baked finish with managed seed variants, Trimesh/CoACD collision shapes, automatic spawns, physical spawn validation and same-owner loading. |
| Core | `observe`, `move_joints`, `cancel_action`, `simulate`, `discover_tools` | Read physical state, execute bounded named joint goals, stop an owned movement, advance a bounded physics interval, discover schemas. |
| Objects | `add_object`, `update_object`, `remove_object`, `list_objects`, `simulate` | Simple object edits: add a box or sphere, move, list or remove objects, then let the robot settle. The same tools as in World, without the scenery tools: with `observe`, `discover_tools` and `ask_user` its 8 tool definitions are about 1,500 tokens, against about 17,700 for World's 22 (JSON as sent, 4 characters a token). Removing an object the scene held before the request still asks the person. |
| World | `create_environment`, `add_object`, `update_object`, `remove_object`, `place_model`, `arrange_model`, `add_structure`, `set_surface`, `add_light`, `set_sky`, `set_atmosphere`, `add_hills`, `look`, `critique`, `check_world`, `list_objects` | Configure flat, stairs, rough or hurdles terrain; add boxes and spheres; compose worlds from catalog models, structures (rooms, stairs, ramps, spiral ramps), PBR surfaces, lights, an HDRI sky and atmosphere, and rolling hills (one exact heightfield) beyond a flat middle; look at them with the person's renderer; check their physics; list every object with its label, source, pose, size, mass and material (also saved as JSON). Every object carries a label, the class camera segmentation names. See [worlds](#worlds-composed-in-mujoco). |
| Robots | `list_robots`, `search_robots`, `download_robot`, `spawn_robot`, `select_robot`, `walk_go2` | Inspect installed models; search Menagerie metadata; wait for a person's selection and install the chosen compatible model; spawn through the existing owner; select an instance or `world`. |
| Cameras | `add_camera`, `list_cameras`, `capture_camera`, `remove_camera` | Define world/body cameras and save calibrated RGB-D captures from mjlab. A camera placed inside its robot's own body is refused, with that body's extents; image-capable models are shown each capture; the editor draws every scene camera where it looks. |
| Training | `list_training_tasks`, `describe_training_task`, `list_training_terms`, `validate_training`, `preflight_training`, `start_training`, `training_status`, `list_training_runs`, `cancel_training` | Discover tasks and mjlab terms; write, validate and preflight custom task specs; run and inspect independent learning jobs. |

A selected Unitree Go2 can walk under the bundled flat-ground policy in the live scene.
For example, call `walk_go2` with `{"motion":{"kind":"velocity","forward_m_s":0.5,"yaw_rad_s":0.3,"seconds":2}}`.
Forward and left speeds are in the robot's frame. Positive yaw turns left in radians per second.
For a clear segment, use `{"motion":{"kind":"waypoint","x":2.8,"y":-1.65,"speed_m_s":0.65}}`.
The controller updates its velocity command from measured position and heading, then pauses
within 0.18 m of the point. Supply waypoints around furniture. The result includes the final
pose and any fall or stalled approach. Start the robot-camera recording before walking to
sample the same simulation steps. [Policy source and license](../assets/policies/go2-flat/README.md)

Every group also has `ask_user`. When a request leaves out something that changes
the result, such as where a camera goes, which robot, how big a room is or how long to
train, the model asks one short question with up to four suggested answers instead of
guessing. The run waits while the Agent panel shows the question, its options and an
answer box; waiting does not count against the run's time limit, and **Stop** ends it.
When the model goes ahead without asking, its final reply ends with an `Assumptions:`
section listing each choice it made.

The four training lifecycle tools are also available in the core group when a
supported robot, CUDA backend and training service are present. Schema inspection
does not run physics or allocate a learning world.

## Robot discovery and downloads

`search_robots({"query":"humanoid","limit":12,"offset":0})` searches metadata
shipped with the pinned `robot_descriptions` library. It reports names, makers,
tags, licenses, installation state and description IDs, without importing robot
modules, fetching meshes or changing the scene. Results are paginated, at most 20.
This is the library's Menagerie catalog, not a live listing of every upstream
commit; updating it requires a deliberate dependency upgrade.

`download_robot({"candidates":["g1_mj_description","h1_mj_description"]})`
opens one native question with robot buttons and Cancel. The harness waits for
the person's answer and invokes the SDK only for that offered selection.
Model arguments, previous chat text and timeouts cannot authorize a download.
Stop terminates and reaps the download worker; partial installs are never
published. Downloads have a 30-minute limit and do not advance physics. Network
errors or compatibility failures leave the current scene and installed models
unchanged. The SDK's shared download cache may retain fetched files for retry.

The worker uses the library's pinned Menagerie revision, serializes shared SDK
cache access with `filelock`, copies the chosen robot package and source license,
and compiles the unmodified source with MuJoCo. Compatible packages publish
atomically with a manifest containing the description ID, full Git revision,
entry point, license and SHA-256 for every package file. Asset IDs include the
revision, so future downloads cannot silently replace a saved model. File hashes
are verified before compiling physics or rendering, cached by file state.
No model-supplied URLs, shell commands or filesystem paths are accepted.

`list_robots` then returns the installed asset ID, source bodies, joint limits,
home pose, spawn height, controller and training availability. `spawn_robot`
remains a separate versioned scene edit, with transactional preparation by the
existing simulation owner. New robots use stable `robot_N` entity IDs; existing
Go1/Go2 project IDs remain valid. Explicit positions describe the root frame in
meters. Default bays mount fixed assemblies at the surface, give ground vehicles
clearance and preserve the home altitude of thrust vehicles.

The pinned catalog supports all 49 descriptions. `list_training_tasks` reports
the selected robot's body plan and built-ins for its current world. Direct position
servos support joint targets. A coupled position gripper such as the Panda's uses
the equivalent servo on its leader finger. The remaining mechanisms use
`source_actuator`, with one policy output per original actuator in MJCF order.
Whole assemblies, passive joints and multiple transmissions stay in the same
physical model. Zero action applies the source home command. Bounded actions
span the source control limits and unbounded controls use unit offsets. For
direct torque motors, Workshop uses MuJoCo’s mass matrix and gear ratios to
choose physics substeps that resolve acceleration of light links while keeping
the requested policy control period.

`stabilize` gives these robots a baseline that rewards low link velocity.
It scales direct motor torques to each link's inertia during exploration.
A custom task can request the full source torque range, name a robot's links
and define its own goals.
Shadow DEX-EE uses MuJoCo's CPU PID plugin to compute actuator forces at each
physics substep because Warp cannot evaluate that plugin. The room, robot contacts
and integration run on the GPU. Manual joint-position commands and manipulation
planning retain their existing controller requirements.

`robot_descriptions` 3.3.0 (Apache-2.0, Python ≥3.10) supplies the metadata and
GitPython-backed downloads. `filelock` 3.25.2 (MIT, Python ≥3.10) coordinates
concurrent projects. Both work with Workshop's Python 3.11–3.13/MuJoCo 3.8.1
stack. The adapter isolates the library's internal metadata API behind this
version pin. Robot licenses are separate and are included in each installation.
The first SDK download fetches a complete Menagerie snapshot, not only one mesh
folder; it can be large. Git and network access are needed for that initial fetch.

Fast tests exercise metadata-only search, real framework tool discovery, human
choice/Cancel/Stop/timeout, worker reaping, tamper rejection, offline source
compilation and saved-project reopening. For a downloaded G1 native/GPU check:

```bash
WORKSHOP_TEST_ROBOT_LIBRARY=1 \
WORKSHOP_ROBOT_TEST_CACHE=/absolute/path/to/verification-cache \
WORKSHOP_DEVICE=cuda:0 .venv/bin/python -m pytest \
  backend/tests/test_robot_library.py backend/tests/test_robot_tools.py -q
```

This opt-in check downloads into the specified cache, uses actual mjlab dynamics,
compares source mass/inertia/actuator parameters, checks gravity, contact and
reset, and compares physical link transforms with the native viewport. It is
not a learned humanoid walking or balance evaluation.

## Scene transactions

World, spawn and camera-definition edits use the shared typed simulation command
boundary. They require the current `scene_version`, a paused world and no active
joint action. The owner builds, warms and validates a replacement before installing
it. Failed edits preserve the previous world. Successful edits increment scene
version and episode and reset **all objects to their saved starting poses**.
`update_object` is a scene editing operation, not a physically executed movement.
An edit answers with a receipt: the new `scene_version`, every object or camera it added
or changed in full, what it removed, and each object in a line; `observe` and
`list_objects` read the rest of the scene.
An accepted GPU build finishes even if the model is stopped; its completed edit
receipt remains in the trace. Stop prevents further model actions. It does not
undo an accepted world transaction or interrupt an in-progress GPU compile.

The run retains its original request and adopts only its own successful edits in
`current_identity`. An unrelated reset or edit still invalidates it. Spawn selects
the new robot. Select `world` or another robot before removing the bound robot.
Removing a robot also removes its attached cameras. Limits are four robots,
four cameras and 64 entities. Save the project to persist definitions.

Terrain uses mjlab's `BoxOpenStairsTerrainCfg` and `HfRandomUniformTerrainCfg` with
a saved seed and bounded parameters. Hurdles are Workshop's `HurdlesTerrainCfg`, a
patch for mjlab's terrain generator: square rings of bars, `hurdle_height` tall,
around the patch center. Physics, viewport and learning workers use the same
geometry adapter. Stairs place robots beside the approach; explicit
spawn positions remain the caller's placement choice. Primitive box sizes are
full dimensions in meters; a sphere uses `size[0]` as its radius. Mass zero creates
a static obstacle; positive mass creates a dynamic prop.

## Camera observations

Camera definitions specify a world frame or an existing robot/body pair. Local
axes are +X right, +Y up and viewing along −Z; quaternions are `(w, x, y, z)`.
The default body mount points forward along the robot's +X axis. Resolution is
64–512 pixels per dimension. RGB-D rendering currently requires CUDA.

`capture_camera` requires a prepared, paused world without a joint movement.
mjlab's `CameraSensor` captures the existing physical state without stepping it.
The receipt includes scene/version/episode, exact physics step and time, world
camera pose, resolution and a 3×3 intrinsic matrix. Files are RGB PNG, optional
float32 metric depth NPY, a 16-bit segmentation PNG (each pixel the scene object it
shows, numbered as the receipt's `objects` list them with their ids and labels; 0 is
the sky) with a colored preview, and JSON metadata under
`<project>/.workshop/captures/<capture UUID>/`. The RGB picture is redrawn with the
editor's renderer; depth and segmentation come from the camera's own (mujoco_warp)
render of the same shapes. Past that render's texture budget (8 M texels) its own picture
is untextured, but every model keeps its real mesh, so depth and segmentation still match
the picture; the receipt's `appearance_complete` is then false. The native **Cameras**
tab displays the most recent RGB capture. The project permits 128 saved captures;
agents do not choose output paths.

For continuous acquisition, discover the datasets group. Use `start_recording`,
`stop_recording`, `dataset_status` and `export_dataset` from the built-in agent or MCP.
[Dataset formats, action conventions and examples](data-collection.md)
The current text-only Ollama connection receives metadata, not image pixels.
Pillow 12.2.0 supplies PNG encoding (MIT-CMU, Python ≥3.10); mjlab/MuJoCo own
rendering. This version is pinned alongside the verified Python 3.11–3.13 stack.

## Learning configuration

Both original Menagerie Go2 and Go1 train the built-in task specs in
`resources/training/tasks`:

- `walk` on flat or rough terrain and in generated worlds;
- `stairs` on stairs;
- `turn`, `stand-up`, `jump` and `push-ball` on flat ground;
- `hurdles` on hurdles terrain, with mjlab's terrain curriculum.

Each spec declares the worlds it suits, and others are refused.
`wait_for_training` waits for a job and returns its report, and `training_report`
reads one; the agent uses them to diagnose each attempt and train the next, within
the request's training budget (see [training in attempts](training.md#training-in-attempts)).
`list_training_tasks` lists each task's title, worlds, rewards and pass
requirements, each in its measure's unit ("Ascent ≥ 2 steps"), the trainable
robots and the configuration schema. `algorithm` currently accepts only `ppo`;
other algorithms fail validation. A built-in task fits only when its requirements
test what was asked. Otherwise the agent extends it with a measure of the request
itself: asked to score in a goal 4 m ahead, it requires
`object.ball.pos.x > 4 and abs(object.ball.pos.y) < 0.6`, not `push-ball`'s
distance alone.

A task no built-in spec covers is passed as `spec`, a spec document that usually
extends the closest built-in task, for example:

```json
{"extends": "walk", "id": "walk-tall", "title": "Walk tall",
 "rewards": {"tall": {"expression": "clamp(base.height / 0.3, 0, 1)", "weight": 0.5}}}
```

The model has three tools for writing one:

- `describe_training_task` shows a built-in spec with its exact names.
- `list_training_terms` searches mjlab's reward, observation, termination, event,
  metric and curriculum functions, and returns the expression language for anything
  they don't cover.
- `validate_training` checks term names, parameters and expressions without the
  GPU. It also returns the task, derived batch sizes, terrain, normalized start
  and excluded entities, without starting a job.

`preflight_training` then builds the task on four real environments and reports
problems before any GPU-hours are spent. Specs are data, never code (see
[training](training.md)).

The worker copies the selected robot, saved terrain and static obstacles.
Other robots, dynamic props and cameras are excluded and listed in the receipt.
It starts from the catalog home pose and rest, with root height 0.3 m. Stair tasks
start beside the approach; rough tasks start near the patch's negative-X edge.
Flat tasks retain the selected saved X/Y. An explicit `environment` overrides
the terrain definition. The job records its actual `training_scene`; it never
reuses the editor's runtime state or clock.

`num_envs × rollout_steps` is the rollout batch. `minibatch_size` must divide that
batch exactly; the adapter configures RSL-RL's mini-batch count from it. For
example, 128 environments × 24 steps = 3,072 samples, so a mini-batch size of
1,024 creates three mini-batches. Defaults are 256 × 24, four mini-batches,
learning rate 0.001, 1,500 iterations, seed 42. Accepted bounds are 32–4,096
environments, 8–64 rollout steps, 10–10,000 iterations, and a finite learning rate
greater than zero and at most 0.01. These are configuration limits, not guarantees
that every combination learns or fits a particular GPU.

Go2 retains its source torque motors with mjlab's PD adapter. Go1 retains its
source position actuators, gains and force limits through mjlab's `XmlActuator`.
mjlab owns sensors, velocity rewards, action managers, resets and physical
integration; RSL-RL owns PPO. Nonflat tasks use the library's terrain observations.
There is no custom locomotion controller, reward generator or learning algorithm.

Training completion is separate from task success. Flat walking uses the existing
held-out gait/velocity/survival gate. Rough walking additionally measures body
clearance from actual terrain rays and requires at least half of the measured
samples inside the rough patch. Stair evaluation requires at least 7/8 episodes
to survive and reach the generated top platform with foot support and 0.23–0.5 m
body clearance, mean ascent of at least two steps, and more than two meters of
forward travel. Stairs and rough terrain are single finite patches. Hurdle training
uses ten patches of rising bars with mjlab's terrain curriculum, and its evaluation
uses one patch at the terrain's full height.

The existing Go2 flat policy passed its documented walking gate. New Go1 and
terrain combinations have real CUDA smoke-training/checkpoint/evaluation checks;
the short runs **did not** pass locomotion gates. See [training](training.md) and
[expansion verification](tool-verification.json). Fixed-base arm pose planning
and physical pick-and-place are available in the robots tool group. The datasets group can record these executions. [Arm tool calls and examples](arm-planning.md)

The final native/CUDA regression suite passed all 94 tests. Verification includes
source Go1 settling/motion, transactional edit rollback and cancellation receipts,
calibrated RGB-D without clock advancement, native project saving/reopening, and
training/replay lifecycle. Live Ollama correctly discovered and read the robot
catalog; longer scene-building flows use explicit model fixtures with real physics.

## Worlds composed in MuJoCo

The world tools build a world directly in the simulation, as ordinary scene entities, so
physics, training, selection and every view treat it like anything else
(`backend/workshop/worlds/`):

- `place_model` converts a fetched catalog model once (trimesh reads glTF, GLB and OBJ;
  Objaverse's front turn and real size and Google's Z-up scans as the Blender importer
  read them) into a mesh entity at its real size: one render surface per material with a
  base color (sRGB) and an occlusion-roughness-metal image at up to 1024 pixels, and
  convex collision pieces cut by CoACD down to 5 cm parts, so a bowl holds fruit. A
  movable model weighs its convex volume times its matter's density (fabric, wood, metal,
  ceramic, produce...), which also sets its friction. `on=` stands a model on another's
  top; without a height it stands on whatever is under it. A model holding more than
  250,000 triangles (Poly Haven's trees hold one to seven million) is lightened to that,
  or to the placement's `triangles` (up to 1.5 million), as the Blender importer lightens
  one: solid surfaces by quadric edge collapse (fast-simplification), each leaf as two
  triangles between four of its own outline's vertices at its own size and texture, and
  twigs, and leaves past their share, thinned whole with the survivors enlarged. Those
  leaves and twigs draw without colliding, so the trunk collides and a robot passes under
  the branches. Poly Haven lays a set's variants side by side in one file (eight gazania
  flowers, three firs, six moss rocks); `fetch_asset` lists the members with their sizes
  and `member=` places one, at the size it has in the set.
- `place_model`'s `relative_to` places a model from another object's point of view (the
  coffee table 1.1 m ahead of the sofa, facing it). `arrange_model` places many copies in
  one call (`worlds/arrange.py`): rows, rings around a point or an object, grids, scatter
  over an area or an object's top with scipy's Poisson disk, and rows along both edges of a
  path. Copies stand on what is under them, keep clear of collision shapes below 2 m and of
  robots' starts, and form groups: one entity per model (and set member) whose copies are
  each an object (`group#n`) with its own segmentation value and `list_objects` row, sharing
  one mesh in memory. Arranged models keep four collision shapes at most; ground cover
  under 40 cm keeps none, and robots walk through it.
- `add_structure` builds floors, walls with openings, rooms, platforms, stairs, ramps,
  spiral ramps and spiral stairs, columns, paved plazas and planting beds (tops at least
  3 cm up and solid into the ground, so a sinking foot never meets the ground plane under
  them) from a few numbers, as convex solids (boxes
  become MuJoCo's exact box contacts) with UV-mapped surfaces that tile textures at their
  real size, upright on walls. `set_surface` covers the ground, a structure's part or a
  box.
- `add_light`, `set_sky` and `set_atmosphere` set the scene's look: the sun in lux, lamps
  in lumens (MuJoCo passes Filament candela; lamps are raised by `look.LAMP_GAIN` so the
  daylight exposure suits lit rooms), an HDRI sky as image light and background whose sun
  becomes a shadow-casting light, exposure, fog, bloom and a vignette, with PBR Neutral
  tone mapping. A scene without its own look gets the studio: a sun over a soft dome.
- `look` draws the robot's eye, a close view, a corner (kept inside walls by MuJoCo rays)
  and an overview in a child process with the editor's render model and Filament settings;
  `critique` asks a blind critic for a score and fixes, as `critique_environment` did with
  Cycles photos; `check_world` settles the scene on the CPU and reports overlaps (static
  pairs measured with `mj_geomDistance`, since MuJoCo computes no contacts between them),
  falls, floating and sunk models (a group's copies counted together), blocked or uneven
  robot starts, the texture and triangle budgets (3 million in distinct models, copies
  counted once; a note past 20 million drawn, where the editor's view falls below about 30
  frames a second) and the largest open patches with nothing on them, so an agent can fill
  what is not a deliberate clearing.

Textures: a scene may hold 96 million texels (MuJoCo keeps them decoded and Filament on the
GPU with mipmaps); robot cameras (mujoco_warp, float RGBA) see textures only up to 8
million and flat colors past that, and `capture_camera` redraws its color with Filament
from the same camera, keeping the sensor's own frame as `rgb_sensor.png`.

## Indoor activity rooms

In an empty flat project, call `observe`, then `stage_interior` with the returned
`scene_version`. Choose `cycle_service`, `morning_bakery`, `reading_room`,
`plant_nursery` or `biscuit_dispatch` as the `setting`. For another activity supply
a `design` with its room envelope, doorway, named workstations, standing positions,
fixtures, catalog models, lights and two or three views. The shortwave repair drawing
is a complete example. [Shortwave repair design](../resources/interiors/shortwave-repair.json)

The tool fits props to the actual supports and checks 1.5 simulated seconds of settling.
It tests whether a 65 cm wide body can travel from outside the doorway to every specified
work position. This floor-clearance check approximates a standing body between ankle and
head height. A particular robot needs its own reach or locomotion test.

The tool commits the room in one scene edit. Its receipt lists the station members,
working positions, camera views and settling results. Send its `views` to `look` to see
the room. The first view also opens in the editor and is restored by Home.
The stationary inspection belt in `biscuit_dispatch` has individually movable packets.
Its `arm_setup` gives the Panda mounting position and object-local offsets for two
`pick_place` trials. Install and spawn the arm through the robot tools.

## Example language tasks

- “Which robots can I spawn? Read the installed catalog.”
- “Spawn a Go1, create stairs with 5 cm steps, add a front camera to its trunk,
  and capture RGB-D. Do not start training.”
- “Create rough terrain with seed 42 and roughness 0.03, then validate Go1 walking
  with 128 environments, 24 rollout steps and mini-batches of 1024.”
- “Train the selected Go2 to climb stairs with 5 cm steps for 1500 iterations.”

Model choices and wording depend on the connected model. The trace contains the
actual arguments, receipts and failures; a model's final prose never certifies
physical task success.

Blender tools and generated-world evaluation are documented in [generated environments](blender-environments.md).
