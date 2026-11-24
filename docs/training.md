# Locomotion learning workflow

The harness supports Menagerie Go2 and Go1 with PPO: walking on flat/rough terrain,
and a stair task on stairs. Scene terrain/static geometry and explicit batch
configuration are recorded in each job. See [the tool guide](harness-tools.md)
for schemas, example prompts, camera observations and current limits. The fully
learned result documented below is Go2 flat forward walking. New robot/terrain
paths have CUDA smoke checks; these short runs did not establish learned skills.

Create a **Go2 agent workflow** project, connect a local tool-capable Ollama model,
wait for the scene to prepare, and enter:

> train a policy to teach the go2 to walk

The language policy discovers the selected robot's tools and calls `start_training`.
It can read `training_status` once before handing off. The model chooses these
actions through LangChain; there is no phrase matcher or scripted substitution.
The **Training** tab monitors the independent learning job after the model's turn
finishes. Use **Cancel training** to stop it and **View evaluation** to inspect
the measured physical rollout. Closing the project cancels an unfinished worker;
reopening retains its completed evidence and checkpoints.
The agent judges motion by eye as well as by numbers. A report on a finished job comes
with twelve frames of its evaluation video. A report on a running job, such as a
`wait_for_training` call with `minutes`, comes with frames of training environment 0 over
its last 12 s of simulated time. A headless process draws them in the editor's look, as the
worker draws the video. At one frame a second those show what the robot does, not how it
moves, so each report adds a close-up: twelve frames of one second at about 12 a second.
For a finished job that's the test's middle second; for a running one, the worker's latest
burst of every control step over one simulated second, which it records every 10 s. Both go to image-capable models, through the built-in loop or over
MCP. The guide tells the agent to cancel or change an attempt whose robot is reaching the
numbers another way, such as a G1 spinning in place, which scores body-frame speed while
going nowhere.
The spawning/monitoring thread belongs to the training service, so the worker
survives the agent turn ending. Linux parent-lifetime handling also stops it if
the application disappears unexpectedly.

## Training actions

| Tool | Input | Result |
|---|---|---|
| `list_training_tasks` | None | Supported robot/task/terrain/algorithm matrix and configuration schema. |
| `validate_training` | Training configuration | Actual terrain/start, exclusions, rollout batch and mini-batch count; no job or GPU allocation. |
| `start_training` | Optional task, environment, algorithm, rollout steps, mini-batch size, learning rate, iterations, environments, seed, `continue_from` | Accepted job with a UUID and saved training scene; learning runs asynchronously. |
| `wait_for_training` | `job_id` UUID, optional minutes | The job's report once it finishes, or after the minutes. |
| `training_report` | `job_id` UUID | The job's report now. |
| `training_status` | `job_id` UUID | Actual phase, iteration, local TensorBoard metrics, checkpoint and evaluation. |
| `list_training_runs` | None | This selected robot/world's saved jobs. |
| `cancel_training` | `job_id` UUID | Cancelled job; existing files retained. |

**Inspect tools** displays these schemas and their current availability. They
The lifecycle actions are advertised only for a Menagerie Go2/Go1 on mjlab with
a CUDA device and an injected
training service. Starting requires a prepared, paused world without an active
joint movement. Defaults are 1,500 PPO iterations, 256 environments and seed 42.
The bounded interface allows 10–10,000 iterations and 32–4,096 environments. Legged
robots fit 512–1,024 environments on a 6 GB GPU; a Panda used 3.7 GB at 4,096, and
grasping needs that many samples. An explicit small budget is useful for a smoke check;
it does not establish walking.
While a run's job trains, starting again returns it; once it has finished, the
run may train another attempt. A project has one training slot; the language client
cannot supply executable code or file paths.

## Training in attempts

Asked to teach a skill, the agent works until the skill's evaluation passes or the
request's training budget is spent. The budget is set in Model setup: three hours of
GPU time across all attempts unless changed. Each attempt goes:

1. The agent makes the requirements test exactly what was asked.
2. It starts training and calls `wait_for_training`. Waiting is not counted against
   the run's hour, and Stop cancels the job.
3. It reads the report ([report.py](../backend/workshop/training/report.py)):
   - each requirement as measured, and as the policy it started from measured it;
   - how failed test episodes ended: when, which terminations ended them, and what
     the robots touched besides their feet, such as "FL_calf touched pitch";
   - learning curves at five points: total and per-term reward, episode length,
     the share of ended episodes each termination ended, curriculum levels and
     metrics.
4. It changes what the evidence points to and trains again. After changing only
   rewards, terminations, events or curricula, or when curves were still rising,
   `continue_from` starts the next attempt from the last job's policy instead of
   from scratch. The networks, optimizer and normalization carry over, so the
   observations and actions must be the same. The job records the checkpoint it
   began from, and its baseline is that policy. When the start policy almost never
   succeeds, a [success curriculum](#curricula) makes the task easier at first.

Terminations end training episodes and also decide survival in the evaluation, so
the agent loosens one only when what the robots touched shows it misjudges a fall,
and says so in its answer. Eight test episodes judge in steps of 1/8, so 6/8
against 7/8 can be chance; a spec may test with up to 64.

A job that would not fit in the remaining budget, judged by the last attempt's
pace, is refused with the number of iterations that would fit. If the budget runs
out while a job trains, the job is cancelled. Each attempt allows 24 more model and
tool calls, for reading its report and preparing the next.

Physics problems are caught before they waste an attempt
([floors.py](../backend/workshop/training/floors.py)):

- **A slab too thin to stand on.** Feet sink up to about 2 cm into what they stand
  on; a Go2's sink 13 mm. A box less than 3 cm thick lying on the ground, or on a
  floor, gives every foot two floors at once, and mujoco_warp then returns NaN. The
  agent's 4 mm football pitch made 0.3% of training steps blow up, and the policy
  learned nothing. Training refuses such a slab, painted lines on a pitch included,
  and says how to fix it.
- **Starting inside a floor.** Robots and task objects start on the flat box lying
  under them, up to 30 cm high, not at ground height inside it.
- **NaN physics.** Every task resets a robot whose physics returns NaN, by mjlab's
  `nan_detection` termination (`unstable_physics`), so it is counted in the report
  instead of feeding training zeroed observations.

### A verified agent run

Asked "Make the Go2 push a ball and score on a football field", DeepSeek V4.1 Flash
built an 18 × 10 m pitch with lines and a goal 4 m ahead, refused at first for a
2 cm pitch, which it rebuilt 4 cm thick. It then trained eight attempts in 2 h 34 min
of its three-hour budget, with no help:

| Attempt | Started from | Iterations | Survived | Scored |
|---|---|---|---|---|
| 1 | scratch | 1,500 | 8/8 | 0/8 |
| 2 | 1 | 1,500 | 7/8 | 6/8 |
| 3 | 2 | 1,500 | 1/8 | 1/8 |
| 4 | 2 | 1,200 | 3/8 | 5/8 |
| 5 | 2 | 1,000 | 2/8 | 1/8 |
| 6 | 2 | 1,000 | 8/8 | 3/8 |
| 7 | 6 | 1,000 | 8/8 | 4/8 |
| 8 | 7 | 1,000 | 8/8 | 8/8 |

It rolled back to its best policy after each regression, then added rewards for a
straight ball path and heading, and passed: eight goals in eight test episodes, the ball
pushed 8.7 m at 0.46 m/s with the body 0.35 m up in an even trot. It disclosed two
relaxations: it removed the non-foot contact termination, judging shin scrapes while
dribbling no fall, and widened its own goal from 1.2 m to 2 m. The rule above, that a
termination is loosened only on contact evidence, came from this run.

Asked "Train the Go2 to jump over obstacles", with the diagnostics above, it chose
the hurdles task at 25 cm. Every test robot's base hit the first bar at about 1.1 s,
and the curriculum stalled near 14 cm. The agent found the walking rewards penalize
feet lifted above 5 cm. It added a flight reward (all four feet off the ground with
the body high) and a push-off reward, raised the foot-clearance targets to 15 cm,
lowered its bars to 20 cm, and continued from the first policy for 2,000 iterations.
That passed: 7 of 8 test robots cleared every bar and walked 8.5 m. The agent then
tested the policy on 32 episodes, by continuing it ten iterations at a near-zero
learning rate, and all 32 cleared. It reported that tests of the same policy ranged
from 78% to 100%. The robot bounds over each bar with the body 0.45 m up and brief
moments with all four feet in the air. The whole run took 48 min, in four jobs.

Asked "Teach the G1 to walk forward", the agent learned from the refusals that
`walk` is for quadrupeds and extended it with `"robots": ["biped"]`. Its first
attempt dove forward for the velocity reward and toppled within a second; the
untrained pose had stood the whole 20 s. It added a reward for keeping the body
up and weighted staying upright over speed, then lengthened steps and tightened
speed tracking. The third attempt passed in 2 h 38 min of training: all eight test
robots walked 20 s, 9.6 m at 0.52 m/s for a 0.5 m/s command, the body 0.81 m up,
steps of 0.17 s shared evenly between the feet. No termination was loosened. The
G1 holds its arms up in front of it: the walking task judges no arm posture.

## Contracts and data

The tool catalog derives JSON schemas from shared Pydantic request/result models.
Both the inspector and language client see those schemas. `TrainingRequest` is
validated again by `TrainingService.start`; it binds the job to the selected
asset, scene, episode and agent run. Accepted means queued, not trained.

```mermaid
flowchart LR
    A[Language model] -->|typed tool arguments| S[TrainingService]
    S -->|job.json · fixed worker command| W[mjlab / RSL-RL worker]
    W -->|TensorBoard · checkpoints · evaluation| S
    S -->|immutable TrainingJob| U[Native UI / agent status tool]
```

The service returns the job immediately and starts a dedicated owner thread.
That thread launches the fixed Python worker with its validated manifest, monitors
its files, validates results, and publishes immutable job snapshots. The worker
does not share mutable physics tensors or Qt objects with the editor. UI progress
and agent status read the same record; checkpoint/configuration files remain on
disk under that record's UUID. `contracts.py` and `agents/environment.py` separately
define the shared interactive command/observation boundary.

## Task specs

A training task is a JSON spec ([spec.py](../backend/workshop/training/spec.py)).
It declares:

- what the policy controls;
- its sensors and commands;
- its observation groups, rewards, terminations, events and metrics;
- curricula that change training as it runs;
- episode length and physics settings;
- how evaluation episodes differ from training ones.

The built-in tasks live in `resources/training/tasks/`:

- `walk` is for flat ground.
- `walk-terrain` adds a height scan, for rough terrain, stairs and generated worlds.

Each job records its spec and SHA-256 in `job.json`. The worker repeats the digest
in `result.json`, and the service rejects results whose digest differs.

Terms are mjlab's own functions. [The catalog](../backend/workshop/training/catalog.py)
reads mjlab's MDP modules and names each function after its family, for example
`mdp.time_out`, `velocity.track_linear_velocity` or `dr.geom_friction`. Parameters
are checked against the function's real signature, and entity selections become
mjlab `SceneEntityCfg`s. Strings such as `{base}` and `{feet}` stand for the robot's
own parts ([bodies.py](../backend/workshop/training/bodies.py)). That lets one spec
fit both the Go2, whose base body is `base`, and the Go1, whose is `trunk`. A role
can be empty on a robot that lacks the part, such as `{foot_cores}` on a robot whose
feet have none. A contact sensor watching an empty role is then left out, together
with every term, measure and requirement that reads it, so one spec still fits both.

### Link-mounted sensors

Ask the agent, for example, “Mount a 360° LiDAR 15 cm above the Go1 trunk and use
the ranges in the walking policy.” The task patch for that request is

```json
{
  "extends": "walk",
  "sensors": {
    "trunk_lidar": {
      "type": "lidar",
      "mount": {"link": "trunk", "position": [0, 0, 0.15]},
      "beams": 360,
      "max_distance": 10
    }
  },
  "observations": {
    "actor": {"terms": {"ranges": {"expression": "distance.trunk_lidar"}}},
    "critic": {"terms": {"ranges": {"expression": "distance.trunk_lidar"}}}
  }
}
```

The beams start at the mount's +X axis and sweep toward +Y through one revolution.
Each observation contains one distance in meters per beam, with `-1` for a miss
or a return beyond `max_distance`. The scan follows the link's roll, pitch and yaw.
It sees Workshop's terrain, primitives and mesh collision geometry. The mount's
optional position and wxyz quaternion are relative to the named link. Use
`"link": "{base}"` to mount the same sensor on each robot's base.

For a native gyroscope, declare `{"type":"mujoco","sensor_type":"gyro","mount":{"link":"trunk"}}`
under a sensor name such as `trunk_gyro`, then use `{"expression":"sensor.trunk_gyro"}`
in each observation group that needs it. A touch sensor uses the mount's spherical
site and its `radius` in meters. A joint encoder uses its joint name, for example
`{"type":"mujoco","sensor_type":"jointpos","attributes":{"joint":"FL_hip_joint"}}`.
Other native sensors use their MJCF attributes and robot-local reference names.
The agent can discover the available types with `list_training_tasks` and the
robot's links with `list_robots`. GPU preflight reports the size and measured range
of each observation. The job saves its sensor configuration for evaluation and replay.
[MuJoCo sensor reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#sensor)

Where no library term fits, a reward, observation, termination or metric can be a
math expression over named quantities
([expressions.py](../backend/workshop/training/expressions.py)):

```json
{"expression": "exp(-square(base.height - 0.3) / 0.01)", "weight": 1.0}
```

Python's parser reads the expression, and only a short list of node kinds,
quantities and math functions compiles, into PyTorch operations on the simulator's
tensors. Nothing in a spec runs as code. Anything else is refused with the reason
and column: other calls, other attribute access, comprehensions, lambdas, and
strings outside part-name patterns. An expression may read only the sensors and
commands its task declares. Positions are measured from where the robot starts,
the point a task's objects are placed from, so `x = 4` is 4 m ahead of a robot that
starts facing +x, as tasks start it; heights are above the ground there, or above the
table or counter an arm is bolted to, where its task objects stand. The world
descriptions, such as `world.goal` and the bounds `world.inside` tests, are given in
the same frame. Events change the simulation, so they must be catalog
terms. No library covers this: sympy's parser evaluates its input, and numexpr
computes on NumPy arrays rather than the simulator's GPU tensors.

[compile.py](../backend/workshop/training/compile.py) turns a spec into mjlab's
`ManagerBasedRlEnvCfg` for one robot and scene. The built-in specs reproduced the
hand-written walking recipe they replaced exactly, and have since added two rewards,
`gait_balance` and `planted_foot` (see [robots](#robots)).
`backend/tests/golden/training/` holds that recipe's complete configuration for:

- Go2 and Go1 on flat ground and stairs;
- Go2 on rough terrain and in generated worlds;
- each in training and evaluation mode.

`test_task_contract.py` compares the compiled specs against them field by field.

A spec document may name a built-in spec in `"extends"`. The rest of the document
is then an RFC 7396 merge patch onto it:

- objects merge key by key;
- `null` removes an entry;
- anything else replaces.

`stairs` is `walk-terrain` with its own evaluation. A custom task can change one
reward weight without restating the other five hundred lines. The schema never
uses `null` as a value distinct from leaving a field out, so patches stay
unambiguous.

A task may add movable objects to every environment, placed relative to the
robot's starting point. An object's shape and size are its physics, and a
[Poly Haven](https://polyhaven.com) model (`"model": "dirty_football"`) gives it a
real look:

- **Box or sphere.** A box or sphere stays exactly that primitive for physics, so
  a ball rolls as a true sphere. The model is fitted inside it and drawn instead,
  and training never loads it.
- **Mesh.** Shape `mesh` collides as the model's convex parts, split the way
  imported scenes are, with CoACD, and its mass is spread over them by volume.
- **Rolling.** `rolling` is the object's rolling resistance: the share of its
  weight that holds back rolling, about 0.01 on a hard floor and 0.1 or more on
  grass. MuJoCo's rolling friction is a torque per unit of normal force, so it is set
  to the resistance times the rolling radius, and the object's contacts become
  six-dimensional to apply it. Without it a pushed ball rolls on for ever.

trimesh reads a model's glTF once. The converted geometry and textured surfaces
are kept beside the download, and a job copies the surface files into the
project's assets, so the editor, replays and evaluation videos draw the real
model. The objects are mjlab entities like the robot:

- expressions read `object.<name>.pos` and the object's velocities;
- mjlab terms take objects by entity name, for example
  `manipulation.ee_to_object_distance`, which observes the ball from the Go2's IMU
  site in `push-ball`;
- reset events place them each episode;
- a contact sensor counts touches with an object when its `against` names it.

Training previews and evaluation replays show the same objects the policy saw.
To train with an existing room prop, bind a task name to its saved entity ID in
`scene_objects`. Its geometry, mass, friction, position and orientation carry
into the training world. A binding also replaces an inherited template object
of the same name. Other movable props appear in `excluded_entities`.

For example, this patch uses the biscuit and tray already in the packing room.
The target is 6.5 cm along the tray's local Z axis. It rewards releasing the
biscuit near the target and scores the final placement with both fingers clear.

```json
{
  "extends": "place",
  "scene_objects": {"item": "packet_3"},
  "commands": {"target": {"scene_target": {"entity": "shortbread_tray", "offset": [0, 0, 0.065]}}},
  "rewards": {
    "released": {"expression": "(norm(object.item.pos - command.target) < 0.055) and (count(contact.fingers_item.found) == 0)", "weight": 8}
  },
  "evaluation": {
    "measures": {
      "released": {"title": "Biscuit released at the tray", "expression": "(norm(object.item.pos - command.target) < 0.055) and (count(contact.fingers_item.found) == 0)", "over": "final"}
    },
    "requirements": [{"measure": "released", "at_least": 0.75}, {"measure": "survival", "at_least": 1}]
  }
}
```

Bound props start at their saved pose. To apply a place command's inherited
start ranges to the prop, set `randomize_scene_start` on that command. Explicit
reset events can still perturb its pose. A `scene_target` must identify a static
fixture in each layout used for the task. For held-out layouts, a bound prop
from the generator must exist under the same ID and starts at that seed's pose.
Props staged separately in the editor keep their saved placement.

### Curricula

A spec's `curriculum` names mjlab curriculum terms, which change training as it runs.
mjlab's curriculum manager applies them whenever environments reset:

- `velocity.terrain_levels_vel` moves each robot between patches of rising
  difficulty. A robot that got more than half a patch from its start goes to a
  harder one; one that covered less than half the distance its command asked for
  goes to an easier one.
- `velocity.commands_vel` widens the commanded velocities in stages.
- `mdp.reward_curriculum` and `mdp.termination_curriculum` change a reward's weight
  or parameters, or a termination's parameters, at given training steps.

Those change settings at training steps chosen before training. A success
curriculum ([stages.py](../backend/workshop/training/stages.py)) moves on when the
policy has earned it instead:

```json
"curriculum": {"farther": {
  "success": "object.ball.pos.x > 4 and abs(object.ball.pos.y) < 0.6",
  "stages": [
    {"events": {"reset_ball": {"params": {"pose_range": {"x": [3.0, 3.0]}}}}},
    {"events": {"reset_ball": {"params": {"pose_range": {"x": [1.5, 1.5]}}}}}
  ]}}
```

Stages run from easiest to hardest. Each sets rewards (weight or parameters),
terminations and events (parameters) by name, here starting the ball nearer the
goal. An episode's success is an expression read on its final state: mjlab runs
curricula as episodes end, before resetting them. Once 80% (`advance`) of the last
episodes, about one per robot, succeeded, the next stage trains. After the last
stage the task's own settings hold. Stage and success rate are logged as curriculum
curves, which training reports show.

Evaluation runs without curricula, at the task's own difficulty.

A terrain curriculum needs terrain with levels. A stairs, rough or hurdles terrain
gets ten for training: a row of patches along x. Hurdles rise from 3 cm bars to their
own `hurdle_height`; stairs and rough patches rise through the range the request
gives (`step_height_range`, `roughness_range`), and without one every row is alike.
mjlab's terrain entity then owns the terrain and starts every robot on the easiest
patch. Evaluation and its replay use one patch at the full height. Training previews
draw the whole row, so each robot shows where it trains.

### Preflight

`TrainingService.preflight` runs a spec before any training. It builds the task
for real on four environments in a separate process, and holds the robot's default
pose for one simulated second. It then reports:

- each reward, termination, observation and evaluation measure, with its range;
- the observation and action sizes;
- any problems.

It flags two kinds of problem:

- **Non-finite values.** mjlab's reward manager would silently turn NaN rewards
  into zero, so preflight calls each term directly.
- **Terminations that end every episode at rest.**

A spec that cannot even be built or stepped fails with the error itself. A
preflight takes about 20 seconds. Most of that is importing mjlab and Warp, which
every training worker also pays. Nothing is trained or saved.

### Training variety

Training can vary three things, and only as the person asks: the agent's guide says
to randomize only what the user asked for, with their ranges, to ask when they want
variety without saying how much, and never to add or widen it to fix an attempt
without their agreement. Every job's report and record carry `variety`, which lists
all of it, including what its task's template randomizes (the walking tasks' start
pose and heading).

- **Each episode: events.** A custom spec's `events` take any of mjlab's
  randomization terms, for example `dr.geom_friction`, `dr.body_mass`,
  `dr.body_com_offset` or `dr.pd_gains` at startup or reset, and
  `mdp.push_by_setting_velocity` at an interval. Their ranges are their parameters,
  so they are exactly what the request says.
- **Each terrain patch: `patches` and ranges.** A stairs, rough or hurdles
  terrain may ask for up to 32 `patches` side by side, with robots spread evenly
  across them. Each patch draws its settings from `step_height_range`,
  `step_width_range`, `roughness_range` or `hurdle_height_range`; with `levels`, a
  row of patches rises from low to high instead. A setting without a range keeps
  the terrain's own value on every patch, so nothing varies that was not asked for.
  Stairs and rough patches put a 1.2 m flat strip before their terrain, so every
  robot starts at the foot of its own patch. An `mdp.randomize_terrain` reset event
  moves robots to another patch each episode. Evaluation tests one patch at the
  terrain's own settings, so `world.goal` and `world.step_height` mean what they did.
  Training terms cannot read those, since they differ between patches.
- **Each world: `world_variants`.** A generated world's training request may ask for
  up to 8 of its validated train variants at once. Each variant's static parts lie
  in a column of one training grid, centred in a square patch as wide as the largest,
  and each column's robots start at that variant's spawn point. Only collision shapes
  are built, since nothing in training is drawn. Evaluation stays on the held-out
  variant. Task objects train in one world, since they are placed on the floor under
  a single start, and training terms cannot read `world.bounds`.

All three use mjlab's own machinery: its event terms, and its terrain generator and
terrain entity, which lay out the grid, start each robot at its patch's origin and
move robots between rows for the terrain curriculum.

Verified on an RTX 3060 laptop, holding the default pose for a second on real
environments:

| Layer | Request | Result |
|---|---|---|
| Episode | Foot friction 0.4–1.2, base mass −1 to +2 kg, pushes | 16 distinct frictions, all in range; a 2.7 kg mass spread; pushed bases stayed finite |
| Patch | 8 stairs patches, rise 6–16 cm | 8 patch origins for 16 robots, each standing at 0.247 m on its own strip |
| World | The castle hall twice | 4 robots per column, all standing at 0.245 m above their spawn |

A 10-iteration job on four stair patches of 6–12 cm with randomized friction trained,
was evaluated on one patch, and reported that variety.

## Robots

All 49 descriptions at Menagerie revision `feadf76d42f8` support spawning in an
indoor room and starting PPO. After spawning a robot, use `select_robot` and
`list_training_tasks`. The selected robot's `tasks_here` field lists tasks
that fit both the robot and the current world.

| Robots | Default task in a room | Policy outputs |
| --- | --- | --- |
| ANYmal C, Go1, Go2, Spot | `walk` | Leg joint targets |
| Booster T1, G1 | `biped-walk` | Joint targets for two-legged walking |
| 15 fixed-base arms and hands, including Panda, UR5e and Allegro Hand | `joint-pose` | Joint position targets. Five arms with supported grippers can also use `place`. |
| Remaining 28 models, including ALOHA, RSK, Cassie, both drones and Shadow DEX-EE | `stabilize` | One output per source actuator, including wheel, tendon and thrust channels |

Omitting both `task` and `spec` selects the default. On source-actuated models
the neutral action sends the home control. Bounded inputs map to their source
limits and unbounded inputs use a unit offset in source control units.
For direct torque motors, `stabilize` uses `control.torque_scale: "inertia"`.
It scales exploration per motor using the model's mass matrix. At the home
pose its estimated contribution to joint velocity over one policy step is
bounded to 1 rad/s or 0.1 m/s per motor. A custom task can select `"full"` to use the
entire torque range. The baseline measures link motion and can run on a
mechanism with passive joints or a flying body with no hinge joints.
For a different skill, extend the task and supply success criteria. For example,
a UR5e wrist target of 0.35 radians can reward
`exp(-40 * mean(square(joint.pos["wrist_3_joint"] - 0.35)))` and evaluate
`mean(abs(joint.pos["wrist_3_joint"] - 0.35))`.

The catalog check installs each selected description into a disposable cache,
spawns and selects it in a four-walled room through MCP, steps four GPU worlds
in preflight, then starts PPO with 32 environments and eight steps per rollout.
It requires a completed update with finite policy and value losses and checks
the reported unstable-physics resets. All 49 robots passed this check on an
RTX 3060 Laptop GPU. Additional 10-update runs on ADAM Lite, Cassie, H1 and
N1 recorded no unstable-physics resets. RSK also completed an update with the
default 256 environments and 24-step rollout. Learned performance needs a
separate evaluation against the requested skill's criteria.
With the pinned download cache populated, run the whole catalog or pass individual
description names after the output directory.

```sh
PYTHONPATH=backend python scripts/verify_menagerie_training.py artifacts/menagerie-check
```

A task spec names robot parts through roles such as `{base}`, `{feet}`, `{imu}`,
`{upper_leg_joints}` and `{lower_leg_joints}`, and lists the kinds of body it fits.
A robot's [body plan](../backend/workshop/training/bodies.py) fills those roles and
says how its motors are driven. The Go2 and Go1 keep the plans their walking recipe
was tuned with.

For a downloaded legged robot with supported position actuators, Workshop reads
the locomotion body plan from its own model at the home pose.

- **Base.** The root body.
- **Feet.** The end bodies whose collision shapes reach the ground, judged from
  each shape's exact lowest point. Four feet, one at each corner of the body, make
  a quadruped. Two, one on each side, make a biped.
- **Leg joints.** Each leg's joints from the body outward: the knee is the lower
  leg and the joints before it are the upper leg.
- **Other joints.** Actuated joints in no leg, such as a humanoid's waist and arms,
  are `{other_joints}`. The walking tasks hold them near their pose; a setting keyed
  by a role a robot lacks, such as a quadruped's arms, is left out.
- **Soles.** A foot can stand on several shapes at once: a G1's sole has a small
  sphere at each corner. Shapes level with the foot's lowest one are its sole. A
  foot that is a body of its own and stands only on its sole is sensed as that
  body, so touching down on any corner is the foot, not the body falling.
- **Motors.** The robot's own position actuators. One unit of action asks for a
  quarter of each motor's force limit over its gain, or a quarter radian when the
  model sets no force limit.
- **Start.** Training starts just above the ground at the robot's standing height,
  facing +x, where the stairs and rough patches lie and where tasks measure forward
  progress. A model's own yaw is dropped: Menagerie's ANYmal C faces −x.
- **Crouch height.** `{crouch_height}` is 80% of the standing height, or 0.23 m for
  the Go2 and Go1. The walking tasks end episodes below it and require the body to
  stay above it. Requirement bounds may name a role like this, so each robot is
  judged by its own size.
- **Foot cores.** A compliant foot pad can sink until a harder shape of the same
  body touches down. A foot's core is that body's lowest other collision shape lying
  above the pad by less than the pad's give, its MuJoCo `solimp` width. The walking
  tasks let a core touch the ground only while its own pad does: a pad bottoming out
  is no fall, but resting on the shins with the feet lifted is.
- **Physics steps.** MuJoCo softens any contact whose time constant is under two
  timesteps. A robot whose contacts need finer steps gets them, with more substeps
  per policy step, so it still acts at 50 Hz.

The training model then names those parts the way the Go2's are:

- feet `FL`, `FR`, `RL` and `RR`, each with a site, or a biped's `left_foot` and
  `right_foot`, the `{feet}` role, with the rest of each sole `left_foot_sole2` on;
- foot cores `FL_core`, `FR_core`, `RL_core` and `RR_core`, the `{foot_cores}` role;
- every other collision shape `collision_*`;
- an `imu` site with gyro and velocimeter sensors.

Quadruped tasks fit robots with a quadruped body plan. The biped walking task
uses the same foot roles with two feet. The robot's joints keep their own names, so previews,
replays and videos draw it as the editor does.

Menagerie's ANYmal C and Spot download as compatible robots, and get quadruped plans.
`walk`, `turn`, `stand-up`, `jump` and `push-ball` pass preflight on both. G1 and
Booster T1 have biped plans and use `biped-walk`. A source-actuated humanoid
such as H1 starts on `stabilize` and needs a locomotion task designed for its
motor controls to learn walking. The `jump` and `stand-up` thresholds are still
absolute heights set for Go-sized robots.

Spot's first three runs "passed" the walking gate without walking properly:

1. **A crouch.** The first moved in a deep sprawled crouch, its body at 0.24 m
   against a 0.46 m standing height. The gate still used the Go2's absolute 0.23 m.
   Its video showed the problem, which led to the crouch-height role.
2. **Sliding on its shins.** Spot's feet are soft pads that give 3.6 cm, and its
   shin meshes reach to 1.7 cm above their lowest point. Standing still, the pads sink
   1.5 cm. Preflight caught the shins touching down, and for a while every shape of
   a foot body counted as the foot. The second run then slid forward on its shins
   while its feet tapped at 25 Hz. Its video, sampled at 25 fps, caught the vibration
   at the same point in every frame, so Spot seemed not to move. Workshop also
   stepped Spot at 5 ms, which made MuJoCo soften its 4 ms contacts: the pads sank
   2–3 cm.
3. **A limp.** With 2 ms steps and its shins as foot cores, Spot walked 9.4 m on its
   feet, knees at least 17 cm up, but mostly on one diagonal: FR and RL were in the
   air 88% and 85% of the time, FL and RR 10% and 8%. The gate averaged the feet to
   49% and passed it. mjlab's air-time reward pays for each foot that has been up
   between 0.05 and 0.5 s, and holding one diagonal up for 0.47 s collects as much as
   a trot does.

The fixes:

- Spot steps at 2 ms, and its shins are foot cores.
- The walking gates require swings of at least 0.1 s. Tapping at 25 Hz leaves a foot
  up for under 0.04 s, while real gaits measured 0.19–0.44 s.
- They judge each foot's share of time in the air, not the average.
- The recipe's `gait_balance` reward, weight −2, is the squared spread of the feet's
  duty factors. A foot's duty factor is its stance over its stance and swing, each
  the longer of the last completed phase and the current one. An even gait, whether
  trot, walk or bound, costs nothing; the limp about 1.1 a step. A first version
  penalized the spread of swing lengths, which cost the limp only 0.23 a step, so
  Spot took the penalty and limped on the other diagonal. Counting only completed
  phases missed a foot that stopped stepping: its last values stay frozen.
- `planted_foot`, weight −1, grows once a foot has been down for over a second while
  the robot is told to move. Judged per foot, a Go2 trained on the original recipe
  failed the gate: one foot never left the ground for 20 s, and another was in the
  air 86% of the time. The averaged gate had passed that gait at 45%.
- Evaluation videos are filmed at 50 fps over a floor grid.

ANYmal C's shank shapes sit 3.5 cm above pads that give 3 cm, so it has no cores.

The Go2, ANYmal C and Spot then trained the final `walk` spec from scratch on
2026-10-21. ANYmal C and Spot were spawned from the catalog like any robot. Each went
through `TrainingService` for 1,500 PPO iterations with seed 42, and each passed,
judged foot by foot. A separate check of the recorded poses at 50 fps found every
foot stepping in each:

<!-- robot results -->
| Robot (`walk`) | Environments | Minutes | Learned policy | Untrained policy |
|---|---:|---:|---|---|
| Go2 | 256 | 14.3 | 0.488 m/s (error 0.036 m/s), 9.73 m forward, body 0.24 m, each foot in the air 42–55% of the time, 8/8 survived | 0.000 m/s, −0.03 m |
| ANYmal C | 512 | 18.3 | 0.484 m/s (error 0.040 m/s), 9.57 m forward, body 0.57 m, each foot in the air 41–45% of the time, 8/8 survived | 0.000 m/s, 0.00 m |
| Spot | 512 | 27.5 | 0.518 m/s (error 0.052 m/s), 9.99 m forward, body 0.38 m, each foot in the air 64–73% of the time, 8/8 survived | 0.000 m/s, −0.01 m |

Spot steps at 2 ms, so its run took 27.5 minutes against ANYmal C's 18.3. Its final
gait is a quick trot, 4.5 steps a second per foot, with its right hind knee carried
low, around 9 cm up. Its run before the planted-foot term trotted at 1.5 steps a
second. The gates judge timing, not style.

### Arms

A fixed-base robot with a gripper (the Franka Panda, Universal Robots with a gripper, the
YAM) gets the plan `arm`: `{hand}` is the body its fingers hang from, `{fingers}` the finger
bodies, `{gripper_joints}` and `{arm_joints}` its joints, and `{grasp}` a site the training
model adds between the fingertips at the home pose, which mjlab's manipulation terms
measure to (`manipulation.ee_to_object_distance`, `manipulation.staged_position_reward`).
A `place` command (`{"type": "place", "object": ..., "target": {...}, "start": {...}}`) is
mjlab's lifting command: each resample draws a target and puts the object down somewhere in
`start`; `command.<name>` reads the target measured from the robot's start, like
`object.<name>.pos`. Task objects may be any catalog model: a mesh object keeps its own
materials and CoACD pieces down to 5 cm, so a bowl holds what is put in it.

## Built-in tasks

| Task | Worlds | Passes when |
|---|---|---|
| `walk` | flat | See [task evaluation](#task-evaluation). |
| `walk-terrain` | rough, generated | Walking, with clearance above the scanned ground and time on the terrain. |
| `stairs` | stairs | Reaching the top platform; see [task evaluation](#task-evaluation). |
| `turn` | flat | At a 1 rad/s turn command: 7/8 survive, turn-rate error below 0.25 rad/s, drift below 0.2 m/s, each foot in swing for 10–80% of samples, swings of at least 0.1 s, body above the robot's crouch height. |
| `stand-up` | flat | From lying between the side and the back: at least 7/8 stand after 5 s (base above 0.22 m, upright), with a final height of at least 0.22 m. |
| `jump` | flat | 7/8 survive 20 s; at least 7/8 jump with all four feet off the ground and the base above 0.35 m; highest rise at least 0.1 m; drift below 0.3 m/s. |
| `push-ball` | flat | 7/8 survive; the ball, which resists rolling, goes more than 4 m forward, stays within 1 m of the body, and sits at least 0.35 m ahead of it on average; swings of at least 0.1 s. |
| `hurdles` | hurdles | 7/8 survive; 7/8 get past every bar with the whole body (`world.last_hurdle` + 0.6 m); more than 6 m forward; each foot in swing for 10–80% of samples; swings of at least 0.1 s; body above the robot's crouch height over the scanned ground. |
| `place` (arms) | flat | 6/8 hold the object within 5 cm of a target drawn 0.2–0.4 m up in front of the arm, wherever on the floor the object started. |

`turn` extends `walk` with a turn command. `stand-up` replaces `walk`'s rewards
with getting upright and returning to the home pose. mjlab's `upright` term reads
only the sideways part of gravity, which is zero upside down as well, so
`stand-up` writes its own: `square(0.5 - 0.5 * base.gravity.z)`. `jump` rewards
height gained with all four feet off the ground, upward speed and staying in place.
`hurdles` extends `walk-terrain` and trains with mjlab's terrain curriculum:

- **The course.** Square rings of bars around the start, 1.2 m apart, so a robot
  walking off in any direction meets a bar. The bars are 0.1 m deep, as fine as the
  height scan, so the scan always sees them.
- **The ground.** The bars stand on the scene's ground plane, which training widens to
  cover the whole row and 12 m around it. MuJoCo's rays see a plane only as far as
  its drawn size, though it collides everywhere. A floor of the course's own would
  lie in the same plane and give every foot two contacts.
- **Falls.** As in mjlab's rough-terrain recipe, only the body or an upper leg (hip or
  thigh, the `{upper_leg_bodies}` role) touching down ends an episode. A shin
  brushing a bar is no fall. Under the walking tasks' stricter rule, the first run
  had climbed to a mean level of only 0.26 after 825 of 3,000 iterations.
- **Unstable physics.** The Go2's calves are cylinders, and against the bars' boxes
  mujoco_warp uses general convex collision. With the collision margin the Go2
  model sets, mujoco_warp offers only its fallback for that pair. That returned NaN
  for one robot about once in a few million steps. mjlab's `nan_detection`
  termination, which every task now has, resets that robot, and Workshop's
  progress monitor skips that step's non-finite diagnostics. Observations use
  mjlab's `nan_policy="warn"`: a non-finite value is logged with its term and
  robot, then read as 0. Before that, one NaN reached the critic and ended a run
  at iteration 1,966.

`push-ball` adds a ball object with a rolling resistance of 0.05, so it stops
within a second unless pushed again. The ball's position, from the Go2's IMU site,
becomes an observation; rewards keep it rolling at walking speed just ahead of the
chest; an episode fails if the ball gets more than 1.5 m away. A contact sensor
measures how often the robot touches the ball.

Each task was trained from scratch through `TrainingService`, as the app does: Go2,
1,500 PPO iterations, seed 42. `stand-up` and `jump` trained on 2026-10-18 or 19;
they leave out the walking gait terms, and their current specs compile to the same
training and evaluation configuration and the same requirements. `turn` and
`push-ball` trained again on 2026-10-21, on the current walking recipe and gates.
Each evaluated the learned and untrained policies on held-out episodes:

| Task | Environments | Minutes | Learned policy | Untrained policy |
|---|---:|---:|---|---|
| `turn` | 256 | 14.3 | turn rate 0.987 rad/s (error 0.017 rad/s), drift 0.027 m/s, each foot in the air 40–52% of the time, 8/8 survived | turn rate 0.000 rad/s |
| `stand-up` | 512 | 14.1 | 8/8 standing, final height 0.282 m | 0/8 standing, 0.119 m |
| `jump` | 512 | 13.9 | 8/8 jumped, highest rise 0.372 m, drift 0.216 m/s, 8/8 survived | 0/8 jumped, rise 0.000 m |
| `push-ball` | 512 | 22.8 | ball pushed 9.46 m against rolling resistance, 0.43 m ahead of the body, touched in 10% of samples, 8/8 survived | ball pushed 0.00 m |

Renders of every recorded rollout confirmed the behaviour:

- `turn`: a stepping turn on the spot.
- `stand-up`: a roll from the back onto the feet within 0.6 s, then standing still.
- `jump`: repeated jumps with the base cycling between 0.24 and 0.65 m, pitch
  within 12°.
- `push-ball`: dribbling Poly Haven's football for 20 s, pushing it 2.4 times a
  second with the head and front legs. Between pushes it slows at 0.35 m/s².

The requirements also caught policies that were not doing the task:

- A first `jump` spec passed with legs splaying in flight and drift just under its
  limit. Stronger pose and drift terms fixed both.
- A first `push-ball` policy kicked the ball away and chased it: an 18.6 m ball run
  with an average gap of 5.2 m failed the 1 m requirement.
- The second `push-ball` policy passed every requirement then in place, but by
  trapping the ball under its chest. The spec now measures the ball's offset in the
  robot's own frame and requires it ahead.

A person watching the recorded `push-ball` video caught what the requirements missed:
the ball rolled on by itself. Without rolling resistance a kicked ball kept a steady
0.506 m/s, and the policy followed 0.49 m behind it without touching it again. The
ball now resists rolling, and `ball_touch` reports how often the robot touches it.

[The record](task-verification.json) has job IDs, spec and checkpoint SHA-256s,
library versions, and both evaluations in full.

## Walking task

The walking specs derive from mjlab 1.3.0's Go1 velocity configuration, adapted
to Workshop's bundled Go2 model, plus two gait rewards written as expressions:
judged foot by foot, that configuration let a Go2 drag a foot and Spot limp. mjlab
owns:

- the physics and the action/observation managers;
- the PD actuator and contact sensors;
- rewards, resets and terminations.

RSL-RL 5.0.1 owns PPO, the networks, rollout collection and checkpoint
serialization. Workshop supplies the task specs, lifecycle and typed evidence. No
learning algorithm or locomotion controller is implemented from scratch.

The same spec trains the original Go1 model, and nonflat terrain selects
`walk-terrain`. Job task IDs include robot and walk/stairs identity. Go1 preserves its original kp=100 XML position actuators and force
limits; it does not inherit Go2's software PD gains. Nonflat observations include
the library terrain and foot-height sensors. Static geometry is constructed with
the same deterministic mjlab generator configuration used by the native editor.

- Original Go2 masses, inertias, collision geometry, joint ranges, motor gears
  and torque limits remain in the model. Foot sites and IMU velocity sensors are
  added for the library task without modifying its physical parameters.
- The 12 continuous actions are mjlab joint-position offsets: `home + scale × action`
  radians. Scale follows mjlab's Go1 recipe, `0.25 × source torque limit / stiffness`:
  approximately 0.132 rad for hip/thigh and 0.252 rad for calf joints per unit action.
  The source motors execute mjlab PD with stiffness 45 and damping 1;
  original passive damping remains. These control-rate actions differ from the
  harness's slow, completion-tracked `move_joints` goal.
- Physics runs at 200 Hz and the policy at 50 Hz. Actor observations are base
  linear/angular velocity, projected gravity, relative joint positions/velocities,
  previous action and commanded velocity. The critic also sees foot information.
- The library rewards velocity tracking, upright posture and appropriate pose;
  it penalizes limits, abrupt actions, foot clearance error, slip and harsh landings.
  The library terminates episodes when a non-foot collider supports weight on
  the ground, preventing a low-body dragging solution from counting as walking.
  Flat body height below 0.23 m also terminates an episode. On nonflat terrain,
  absolute world Z is not clearance; contact termination remains active, and
  evaluation uses actual terrain rays or supported platform clearance. Go2 uses linear tracking
  weight 4, angular tracking 2, posture 0.5, air time 0.5, action-rate penalty
  −0.02, and 5 cm foot-clearance targets. Reward functions remain mjlab's.
- The first task commands 0.5 m/s forward, zero lateral/yaw motion. It uses source
  friction, no pushes or observation noise; broader commands and disturbances
  belong to a later curriculum. Training samples starting position/yaw, and
  evaluation samples held-out pose offsets. Initial velocity is zero: command
  injection cannot supply artificial forward motion. Episodes last 20 seconds
  and reset on falls.
- Training copies saved terrain and static obstacles alongside the selected robot.
  The receipt lists other robots, unbound movable props and cameras as excluded.
  It starts from home and rest at root Z=0.3 m, preserving flat X/Y and normalizing
  nonflat starts to the patch approach. `training_scene` records this actual world.
  This is one fixed terrain patch; no terrain curriculum is claimed.

Only `algorithm="ppo"` is accepted. The batch is `num_envs × rollout_steps`;
`minibatch_size` must divide it exactly and maps to RSL-RL's mini-batch count.
Defaults are 24 rollout steps, four mini-batches and learning rate 0.001. For
128 environments, a 1,024-sample mini-batch gives three mini-batches from 3,072
samples. There is no silent algorithm substitution or batch rounding.

Each vectorized training world has one owner: its worker process. The interactive
session stays under its existing owner and is not stepped by training. The worker
releases its large training world before constructing the evaluation world. Local
Ollama inference and training share machine resources; smaller models leave more
memory available. The implementation currently requires Linux and NVIDIA CUDA.

## Watch training

**Training → Watch training** opens a native 3D view of environment zero in the
actual learning batch. It shows the collecting iteration, reset/episode count,
simulation time and measured forward speed. When the task declares a contact
sensor on the robot's `{feet}`, it also shows the feet touching the ground. The
view fits any robot of up to 64 joints and 128 bodies. The camera
can follow the robot. Freezing or closing the view leaves PPO running; cancellation
remains an explicit job action. Startup and evaluation phases show their status;
the last training sample remains available after completion or cancellation.
Older runs without preview data still offer their recorded evaluation.

The adapter uses mjlab's official [recorder lifecycle hooks](https://mujocolab.github.io/mjlab/main/source/recorders.html).
After a physical step, it samples one robot's root, joints, link poses, velocity
and contacts at most ten times per wall-clock second. Reset hooks track this
robot's episodes. A bounded, replaceable pending sample and an atomic writer keep
disk work off the physics thread. `TrainingService.preview` validates the shared
`TrainingPreview` contract, job UUID, finite poses and a 64 KiB size limit. The
existing MuJoCo viewport renders those poses without advancing physics. No new
simulation, policy inference loop, renderer or dependency is needed.

This is a latest-state view of stochastic training exploration. Training is not
paced to the display, so motion can jump between samples and resets. The view
labels stale samples while PPO is busy updating. It is neither a demonstration
dataset nor the held-out walking evaluation; passing still requires the measured
gate below.

Views now construct the recorded robot and static terrain from the job's saved
`training_scene`. Old Go2 jobs without that field remain readable.

Verified with real CUDA PPO and the native Qt application: all 13 rendered links
matched mjlab's measured positions. Freeze/resume, closing during
learning, reopening a saved preview, switching jobs and cancellation passed;
the editor's step and episode counters stayed unchanged. Eleven training/native
checks and a further native lifecycle run passed. All 63 non-desktop regression
checks also passed. The README image comes from this real 30-iteration smoke run.

## Task evaluation

Training completion and task success are separate results. After training, the
worker evaluates the initial policy and the learned policy the same way, with the
same held-out seed. Each task spec defines its own evaluation:

- how many environments, and how many seconds from rest;
- the events and commands that differ from training;
- the **measures** it reads;
- the **requirements** a pass needs.

Each failed test episode is kept with the time it ended and the termination terms
that ended it, so a failed evaluation says how it failed, for example "all eight
ended at 1.4 s: body_too_low".

A measure is an expression in the same language as rewards. It is read in every
environment after reset and after each policy step, and aggregated per environment
in one of these ways:

- `mean`: average after the warm-up;
- `final`: the last value;
- `change`: last minus first;
- `rise`: highest minus first;
- `ever`: whether it held before any failure.

An expression with a value per part, such as `not contact.feet_ground_contact.found`
for each foot, needs `across`: each part is aggregated on its own, and `min` or
`max` keeps the lowest or highest part. The result is then averaged over the
environments. Workshop measures `survival` itself: the share of environments with no
failure termination. Falls stay failures even when mjlab automatically resets an
environment. A requirement bounds one measure (`above`, `at_least`, `below` or
`at_most`), and every requirement must hold. Each spec needs at least one.

The built-in walking tasks use eight independently perturbed starting poses and no
pushes or observation noise. They command a constant 0.5 m/s forward for
20 seconds from rest. The `walk` gate needs:

| Requirement | Measure |
|---|---|
| At least 7/8 episodes survive | `survival` |
| Velocity error below 0.2 m/s | `abs(base.lin_vel.x - command.twist.x)`, mean |
| Forward distance above 6 m | `base.pos.x`, change |
| Each foot in swing for 10–80% of samples | `not contact.feet_ground_contact.found`, mean, across feet: the highest below 0.8, the lowest above 0.1 |
| Swings of at least 0.1 s | `mean(contact.feet_ground_contact.last_air_time)`, mean |
| Body height at least the robot's crouch height | `base.height`, mean, against `{crouch_height}` |

Means exclude the first two seconds. Ground contact by any part but the feet
terminates an episode, except a foot's core while its pad is down. `last_air_time`
is how long each foot's last completed swing lasted, so feet tapping fast enough to
look still fail the swing requirement. Each foot is judged on its own, because an
average over the feet would pass a limp: one foot in the air 88% of the time and
another 8% average to a gait-like 48%. This is a reproducible flat-ground simulation
benchmark; it does not establish rough-terrain capability or hardware deployment
readiness. The UI shows each measure beside the untrained policy's, separately from
the model's final response.

`walk-terrain` covers rough patches and generated worlds. World height is not
clearance there, so it replaces body height with clearance above the scanned
ground, `base.pos.z - ground.terrain_scan`, of at least 0.23 m. It also requires at
least 50% of samples on the terrain (`world.inside`). `stairs` extends
`walk-terrain` with its own gate:

- at least 7/8 episodes survive;
- at least 7/8 reach the top platform (`world.goal`) with two feet in contact and
  root clearance of 0.23–0.5 m;
- mean ascent is at least two step heights;
- mean forward travel exceeds two meters.

Static obstacle contact participates in foot/nonfoot sensing. These gates are
initial simulation benchmarks; a finished new-profile job is not proof it learned.

The task evaluation reproduces the hand-written gate it replaced. Both versions
measured the same checkpoints with the same seeds:

- the verified flat walking policy below, which passes;
- a generated-world walking policy;
- that policy again on stairs.

Untrained policies measured identically to four decimals, including the scanned
clearance. Learned policies differed only within the earlier code's own run-to-run
variation, because GPU contact simulation does not repeat bit for bit.

When training finishes, the worker also films the recorded evaluation of the learned
policy as `evaluation.mp4`: 20 s at 720p and 50 fps, drawn like the editor. It uses
the same render model, lighting, shadows and project textures, follows the robot,
and shows the task's objects. Each control step is a frame, so a policy that
vibrates at half the control rate cannot hide between frames. The camera follows the
robot, so on flat ground the video draws floor lines every half meter, fixed to the
world; on a plain floor a walking robot would look as if it stood still. **Training
→ Export video…** saves a copy anywhere. MuJoCo renders the frames offscreen, and
mediapy streams them into the MP4 with the ffmpeg that imageio-ffmpeg bundles (both
are mjlab dependencies). A job whose training and evaluation succeeded still
succeeds if the video cannot be rendered.

The native evaluation viewer replays measured link and joint poses sampled at 50 Hz,
in real time over the editor's floor grid. It is explicitly labeled a recorded
evaluation, uses the existing MuJoCo renderer, and advances no live physics clock.
It is not a control-rate demonstration dataset or a new interactive policy
controller.

Run files live under `<project>/.workshop/training/<job UUID>/`:

- `job.json`: task spec and its SHA-256, robot/world/run identity, budget, seed,
  lifecycle and evidence.
- `params/env.yaml`, `params/agent.yaml`: complete library configuration.
- `worker.log` and TensorBoard event files: diagnostics and learning metrics.
- `initial.pt`, periodic `model_*.pt`, `policy.pt`: library checkpoints.
- `result.json`: baseline and learned evaluation, library versions, and the policy
  and spec SHA-256s.
- `rollout.json`: measured evaluation poses for native inspection.
- `evaluation.mp4`: the learned policy's evaluation, 720p at 50 fps.
- `preview.json`: latest sampled physical training pose, replaced atomically.
- `recent.json`: environment 0's last 12 s of sampled poses, rewritten every 10 s.
- `burst.json`: every control step of one simulated second of environment 0, every 10 s.
- `progress.jpg`, `progress-closeup.jpg`: the latest pictures of training in progress,
  drawn on request.

Project scene files remain independent of these artifacts. Checkpoint loading is
restricted to files created by the worker; agents cannot request arbitrary Python
pickle files. Interrupted jobs are marked failed on reopening, rather than being
mistaken for active or successful experiments. Automatic resume is not implemented.

RSL-RL 5.0.1 is BSD-3-Clause licensed and pinned to mjlab 1.3.0's required version.
TensorBoard 2.20.0 is Apache-2.0 licensed and supplies local metric storage/reading;
there is no required cloud experiment service. See the official
[mjlab training integration](https://mujocolab.github.io/mjlab/main/source/training/rsl_rl.html)
and [RSL-RL](https://github.com/leggedrobotics/rsl_rl).

## Verified local run

On 2026-10-11, live Ollama `qwen3:1.7b` selected `discover_tools` and
`start_training` for the exact walking prompt. The job trained from scratch for
1,500 iterations with 256 environments and seed 42 using the official pinned
mjlab/RSL-RL packages. The held-out evaluation used seed 1042. Its native replay
was visually inspected; the torso remained elevated while the feet stepped.

| Measurement | Initial policy | Learned policy |
|---|---:|---:|
| Forward velocity | ≈0 m/s | 0.479 m/s |
| Velocity error | 0.500 m/s | 0.041 m/s |
| Forward distance | -0.034 m | 9.508 m |
| Body height | 0.243 m | 0.276 m |
| Survived 20 seconds | 8 / 8 | 8 / 8 |
| Feet in swing | 0.0% | 48.9% |
| Walking gate | Failed | Passed |

The [validation record](training-verification.json) contains exact measurements,
tool arguments, library versions, run IDs and the checkpoint hash. All 86 native/
GPU regression tests passed against the official packages, followed by 25 targeted
language/training/native checks after motor normalization. Requirement resolution
also succeeded. Model/HTTP fixtures cover failure paths; the recorded prompt used
the actual local Ollama model. This establishes the documented forward-walking task.
Its gate averaged the feet, though. On 2026-10-21 the same recipe, budget and seed,
judged foot by foot, produced a Go2 that never lifted one foot, so this run's gait
may not have used all four either. Its checkpoint was not re-evaluated.

A later live Ollama prompt inspected the saved run through `discover_tools`,
`list_training_runs` and `training_status`, using its returned UUID. It read the
same passed evaluation displayed by the native UI without starting another job.
UUID validation rejected an earlier invented ID; discovery guidance now explicitly
requires listing saved jobs before inspection. The validation record includes
this successful read trace. General model reliability still depends on measured
and validated tool outcomes.
