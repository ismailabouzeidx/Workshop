<div align="center">
  <img src="resources/workshop.svg" width="56" height="56" alt="">
  <h1>Workshop</h1>
  <p><strong>A robotics simulator and agent harness.</strong></p>
  <p>Build, run, and verify MuJoCo experiments in plain language.</p>
  <p>
    <a href="https://github.com/ismailabouzeidx/Workshop/releases/latest">Download for Linux</a> ·
    <a href="#what-you-can-do">Capabilities</a> ·
    <a href="#get-started">Get started</a> ·
    <a href="#benchmark-results">Benchmark results</a>
  </p>
</div>

<p align="center">
  <img src="docs/images/workshop-chat-scene.png" alt="Workshop showing an agent conversation and a live Panda workbench scene side by side">
</p>

Use OpenRouter or Ollama in the desktop app, or connect an MCP client such as
Codex or Claude Code. Workshop validates tool calls against a single simulation,
asks for approval before training, replacing a scene, or removing user objects,
and saves measured outcomes and traces for follow-up experiments. [Connect an agent](docs/agents.md)

## What you can do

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

## Benchmark results

The benchmark checks measured simulation state against predefined criteria.
The agent results below use DeepSeek V4.1 Flash on CPU physics. The rules baseline
uses the same tools and checks.

| Test | Result |
| --- | --- |
| Held-out tasks | **19/33** passed on v2 and **20/21** on v3 |
| New wording | **26/30** agent passes and **6/30** rules passes |
| Original wording | **59/78** agent passes and **60/78** rules passes |
| Tasks requiring prior results | **17/18** passed with run memory and **0/18** with memory disabled |
| CPU training workflow | **9/9** benchmark runs passed. These checked training, evaluation, and approval handling. |

CPU training is limited to 20 iterations and 64 environments for workflow checks.
Learned-policy results come from GPU case studies with one seed each. The report
also documents failed movements, approval behavior, and model costs.
[Evaluation report](docs/report.md) · [Recorded runs](eval/results/README.md) ·
[Failure matrix](docs/failure-matrix.md)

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
