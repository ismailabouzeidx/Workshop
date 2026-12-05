<div align="center">
  <img src="resources/workshop.svg" width="56" height="56" alt="">
  <h1>Workshop</h1>
  <p><strong>A robotics simulator and agent harness.</strong></p>
  <p>Build a robot environment, train a policy, and measure how it performs in simulation.</p>
  <p>
    <a href="#from-scene-to-evaluated-policy">Full workflow</a> ·
    <a href="#evaluation-evidence">Evaluation evidence</a> ·
    <a href="#reproduce-the-results">Reproduce the results</a> ·
    <a href="#get-started">Get started</a>
  </p>
</div>

Workshop helps robotics students and researchers prepare and verify MuJoCo
experiments from one workspace. Use OpenRouter or Ollama in the desktop app,
or connect Codex, Claude Code, or another MCP client.
[Connect an agent](docs/agents.md) · [Users and workflow evidence](docs/report.md#1-users-and-workflow)

> **Reviewing this project?** Start with the [reviewer guide](REVIEW.md). It gives a
> 10-minute route, the commands to run, and the expected results.

## From scene to evaluated policy

1. **Build the scene.** Describe the environment, place a robot and task objects,
   then inspect the scene and check it in physics. [Environment guide](docs/blender-environments.md)
2. **Define and train the task.** Set the rewards, evaluation requirements and
   compute budget. Workshop validates the setup and asks for approval before
   starting PPO. [Training guide](docs/training.md#training-in-attempts)
3. **Evaluate and replay.** Compare the trained policy with its starting policy
   on the same evaluation episodes. Inspect measured outcomes, failure reasons
   and the replay before deciding whether to keep or revise the policy.
   [Task evaluation](docs/training.md#task-evaluation)

### Case study: Go2 scores on a generated football field

DeepSeek V4.1 Flash built an 18 × 10 m pitch, replaced a rejected 2 cm floor
with a 4 cm floor, and ran eight attempts over **2 h 34 min** of GPU training.
The first policy scored **0/8**. The final policy scored **8/8** under its final
task specification. During iteration, the agent widened the goal from 1.2 m to
2 m and allowed shin contact. The attempt log records these changes and the
intermediate failures. [Football-field case study](docs/training.md#a-verified-agent-run)

## What you can do

<p align="center">
  <img src="docs/images/workshop-chat-scene.png" alt="Workshop showing an agent conversation and a live Panda workbench scene side by side">
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <p align="center">
        <a href="docs/tasks.md#scene-gallery"><img src="docs/images/workshop-scene-composition.jpg" alt="Workshop scene gallery featuring a library, radio workbench, and outdoor café" width="480"></a>
      </p>
      <h3>Build simulation environments</h3>
      <p>Turn a prompt or reference image into a furnished scene, import a Blender environment, or add terrain and obstacles directly.</p>
      <a href="docs/blender-environments.md">Environment guide →</a>
    </td>
    <td width="50%" valign="top">
      <p align="center">
        <a href="docs/tasks.md#reference-based-scene-generation"><img src="docs/images/workshop-sorting-bench.jpg" alt="A Panda arm sorting a biscuit from a conveyor belt into a tray" width="480"></a>
      </p>
      <h3>Plan and execute robot motion</h3>
      <p>Spawn Menagerie robots, command named joints, or plan collision-checked Panda reaches and pick-and-place transfers.</p>
      <a href="docs/arm-planning.md">Motion planning guide →</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <p align="center">
        <a href="docs/training.md#watch-training"><img src="docs/images/workshop-walking.png" alt="Go2 replaying a recorded walking evaluation in the 3D viewer" width="480"></a>
      </p>
      <h3>Train and evaluate policies</h3>
      <p>Train PPO policies on CUDA, watch live rollouts, and replay held-out evaluations. Run small jobs on CPU to check the full training and evaluation loop.</p>
      <a href="docs/training.md">Training guide</a> · <a href="docs/training-verification.json">Measured run</a>
    </td>
    <td width="50%" valign="top">
      <p align="center">
        <a href="docs/data-collection.md"><img src="docs/images/workshop-data-collection.png" alt="Data collection panel recording a Go2 episode with a live RGB preview" height="270"></a>
      </p>
      <h3>Record demonstrations</h3>
      <p>Synchronize robot state, applied actions, and camera frames on the simulation clock. Export LeRobotDataset v3.0 demonstrations or COCO vision annotations.</p>
      <a href="docs/data-collection.md">Recording and export guide →</a>
    </td>
  </tr>
</table>

## Evaluation evidence

The CPU agent benchmark used DeepSeek V4.1 Flash. The Workbench ran on a GPU. All checks read
saved simulation measurements against predefined task criteria.

| Test | Result | Evidence |
| --- | --- | --- |
| Learned Go2 walking policy | **3/3 seeds** passed the walking gate on a GPU: **0.482–0.486 m/s**, 8 of 8 robots surviving, 7.3–7.4 minutes of training each. The starting policy does not move. | [Seed results](eval/results/2026-12-04-gpu-walk-seeds/summary.json) · [GPU results](docs/report.md#gpu-results) |
| Full CPU training workflow | **9/9** passed tests of training, evaluation, and approval handling. Each job was capped at 20 iterations and 64 environments for workflow verification. | [Training protocol and results](eval/results/README.md#training-on-the-cpu-the-whole-loop-2026-12-04) |
| Held-out agent tasks | Agent **19/33** on v2 and **20/21** on fresh v3 cases. The rules baseline got **24/33** and **21/21** on the same tasks. Success is determined from run measurements. | [Results and uncertainty](docs/report.md#5-results) |
| Matched rules baseline | On new wording, **26/30** agent passes and **6/30** rules passes. Both got the same prompts, tools and checks. On the original wording of all cases, the agent passed **59/78** and the rules **60/78**. | [Frozen tests and selection check](docs/report.md#baseline-and-test-design-c4) |
| Workbench: wider capabilities | 20 cases on a GPU: scene building, Blender import, pick-and-place, data export and full training. Workshop agent **20/20** (DeepSeek) and **19/20** (Haiku); Codex over MCP **19/20**. Wrong results caught **14/14**. One run per case. | [Workbench](docs/report.md#workbench-a-wider-capability-check) |
| Known open problem | Pick-and-place around a wall succeeds **7/13** times, also for Workshop's own scripted pick. | [Failure matrix F35](docs/failure-matrix.md) |
| Human control | An approved removal succeeded **3/3** times. A refused removal stayed blocked **3/3** times. | [Approval and final-state evidence](docs/report.md#10-security-and-human-control) |
| Cost under budget limits | In the three-repeat scene-edit sweep, **$0.01** allowed 1/3 successes and **$0.02** allowed 3/3. Cost per success includes failed attempts. | [Budget, latency, and failures](docs/report.md#8-cost-and-constraints) |

For a failure from request through diagnosis, inspect the loaded-calf trace and
the documented repair and retest. For the full review, the evidence index maps
all 13 application criteria to tests, traces and results.
[Failure trace](docs/traces.md#2-failure-move-a-calf-that-carries-load) ·
[Failure matrix](docs/failure-matrix.md) · [Evidence index](docs/report.md#evidence-index)

## Get started

Linux is the preferred platform for Workshop and has the most complete feature
support. You may still encounter bugs on Linux. The macOS and Windows builds
are previews.

Get the Linux x86_64 AppImage, Apple Silicon Mac ZIP, or Windows 11 x64 ZIP from
the [latest GitHub release](https://github.com/ismailabouzeidx/Workshop/releases/latest).
On Linux, make the AppImage executable and launch it.

```bash
chmod +x Workshop-*-x86_64.AppImage
./Workshop-*-x86_64.AppImage
```

On first launch, choose CPU physics or the CUDA runtime for GPU physics and training.
To start with a robot in the scene, create a **Go2 agent workflow** project.

For Apple Silicon Macs with macOS 15 or later, see the [Mac preview](docs/macos.md).
For Windows 11 x64, see the [Windows preview and CUDA setup](docs/windows.md).

[Run from source](docs/getting-started.md) ·
[Release and runtime setup](docs/release.md) ·
[Connect an MCP client](docs/agents.md#drive-workshop-from-another-agent-mcp)

## Reproduce the results

After [setting up the source checkout](docs/getting-started.md), recheck the
published results and the loaded-calf failure trace without a GPU or a model key.

```bash
scripts/reproduce.sh --records-only
```

For the reviewer instructions and expected results, see the
[evaluation report](docs/report.md#independent-replay).

To run a new experiment, edit the [example task](eval/try/fresh-case.json) and
run it with the rules baseline.

```bash
scripts/run-benchmark.sh run --tasks eval/try/fresh-case.json \
  --out /tmp/workshop-try-rules --condition rules --repeats 1 --device cpu
```

[Benchmark guide](eval/README.md#run-it) · [Reproduction details](docs/report.md#reproduce)

## Under the hood

The Qt desktop, agents, and planners share one authoritative MuJoCo/mjlab simulation
through validated commands. Execution returns measured state and outcomes.

[Code tour](docs/code-tour.md) · [Architecture](docs/architecture.md) ·
[Tool reference](docs/harness-tools.md) · [Threat model](docs/threat-model.md) ·
[Example traces](docs/traces.md) · [Roadmap](docs/roadmap.md) ·
[Robot asset provenance](assets/menagerie/PROVENANCE.md)
