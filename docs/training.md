# Go2 walking workflow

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
The spawning/monitoring thread belongs to the training service, so the worker
survives the agent turn ending. Linux parent-lifetime handling also stops it if
the application disappears unexpectedly.

## Training actions

| Tool | Input | Result |
|---|---|---|
| `start_training` | Optional `iterations`, `num_envs`, `seed` | Accepted job with a UUID; learning runs asynchronously. |
| `training_status` | `job_id` UUID | Actual phase, iteration, local TensorBoard metrics, checkpoint and evaluation. |
| `list_training_runs` | None | This selected robot/world's saved jobs. |
| `cancel_training` | `job_id` UUID | Cancelled job; existing files retained. |

**Inspect tools** displays these schemas and their current availability. They
are advertised only for a Menagerie Go2 on mjlab with a CUDA device and an injected
training service. Starting requires a prepared, paused world without an active
joint movement. Defaults are 1,500 PPO iterations, 256 environments and seed 42.
The bounded interface allows 10–3,000 iterations and 32–512 environments. An
explicit small budget is useful for a smoke check; it does not establish walking.
Repeated starts within one agent run return the same job ID. A project has one
training slot; the language client cannot supply executable code or file paths.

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

## Library task

`Workshop-Go2-Walk-v1` adapts mjlab 1.3.0's flat Go1 velocity configuration to
Workshop's bundled Go2 model. mjlab owns the physics, action/observation managers,
PD actuator, contact sensors, rewards, resets and terminations. RSL-RL 5.0.1 owns
PPO, networks, rollout collection and checkpoint serialization. Workshop supplies
the robot/task configuration, lifecycle and typed evidence. No learning algorithm
or locomotion controller is implemented from scratch.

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
  Body height below 0.23 m also terminates an episode. Go2 uses linear tracking
  weight 4, angular tracking 2, posture 0.5, air time 0.5, action-rate penalty
  −0.02, and 5 cm foot-clearance targets. Reward functions remain mjlab's.
- The first task commands 0.5 m/s forward, zero lateral/yaw motion. It uses source
  friction, no pushes or observation noise; broader commands and disturbances
  belong to a later curriculum. Training samples starting position/yaw, and
  evaluation samples held-out pose offsets. Initial velocity is zero: command
  injection cannot supply artificial forward motion. Episodes last 20 seconds
  and reset on falls.
- Training uses its own flat plane and copies the selected robot's asset identity.
  Editor obstacles, poses and other robot instances are not a learning curriculum.

Each vectorized training world has one owner: its worker process. The interactive
session stays under its existing owner and is not stepped by training. The worker
releases its large training world before constructing the evaluation world. Local
Ollama inference and training share machine resources; smaller models leave more
memory available. The implementation currently requires Linux and NVIDIA CUDA.

## Watch training

**Training → Watch training** opens a native 3D view of environment zero in the
actual learning batch. It shows the collecting iteration, reset/episode count,
simulation time, measured forward speed and feet touching the ground. The camera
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

Verified with real CUDA PPO and the native Qt application: all 13 rendered links
matched mjlab's measured positions. Freeze/resume, closing during
learning, reopening a saved preview, switching jobs and cancellation passed;
the editor's step and episode counters stayed unchanged. Eleven training/native
checks and a further native lifecycle run passed. All 63 non-desktop regression
checks also passed. The README image comes from this real 30-iteration smoke run.

## Walking evidence

Training completion and walking success are separate results. After training, the
worker evaluates the initial policy and the learned policy with the same held-out
seed, eight independently perturbed starting poses, no pushes/observation noise,
and a constant 0.5 m/s
forward command for 20 seconds from rest. Falls stay failures even when mjlab
automatically resets an environment.

The initial gate requires at least 7/8 episodes to remain upright, mean absolute
forward-velocity error below 0.2 m/s, mean forward distance above six meters, and
feet off the ground for 10–80% of measured samples, and mean body height at least
0.23 m. Non-foot ground support terminates an episode. Velocity statistics exclude
the first two seconds. This is a reproducible flat-ground simulation benchmark;
it does not establish rough-terrain capability or hardware deployment readiness.
The UI shows the gate and the baseline separately from the model's final response.

The native evaluation viewer replays measured link and joint poses sampled at
25 Hz. It is explicitly labeled a recorded evaluation, uses the existing MuJoCo
renderer, and advances no live physics clock. It is not a control-rate demonstration
dataset or a new interactive policy controller.

Run files live under `<project>/.workshop/training/<job UUID>/`:

- `job.json`: task/robot/world/run identity, budget, seed, lifecycle and evidence.
- `params/env.yaml`, `params/agent.yaml`: complete library configuration.
- `worker.log` and TensorBoard event files: diagnostics and learning metrics.
- `initial.pt`, periodic `model_*.pt`, `policy.pt`: library checkpoints.
- `result.json`: baseline and learned evaluation, library versions and policy SHA-256.
- `rollout.json`: measured evaluation poses for native inspection.
- `preview.json`: latest sampled physical training pose, replaced atomically.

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

A later live Ollama prompt inspected the saved run through `discover_tools`,
`list_training_runs` and `training_status`, using its returned UUID. It read the
same passed evaluation displayed by the native UI without starting another job.
UUID validation rejected an earlier invented ID; discovery guidance now explicitly
requires listing saved jobs before inspection. The validation record includes
this successful read trace. General model reliability still depends on measured
and validated tool outcomes.
