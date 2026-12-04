<div align="center">
  <img src="resources/workshop.svg" width="56" height="56" alt="">
  <h1>Workshop</h1>
  <p><strong>A robotics simulator and agent harness.</strong></p>
  <p>Build a scene, give a robot a task, and measure what happens in physics.</p>
  <p>
    <a href="https://github.com/ismailabouzeidx/Workshop/releases/latest">Download for Linux</a> ·
    <a href="#what-you-can-do">Capabilities</a> ·
    <a href="#get-started">Get started</a> ·
    <a href="docs/architecture.md">Architecture</a>
  </p>
</div>

![Workshop showing an agent conversation and a live Panda workbench scene side by side](docs/images/workshop-chat-scene.png)

Use OpenRouter or a local Ollama model in the desktop workspace, or connect Codex,
Claude Code, or another MCP client. Inspect tool calls, camera captures, and measured
results alongside the scene. [Connect an agent](docs/agents.md)

## What you can do

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/tasks.md#scene-gallery"><img src="docs/images/workshop-scene-composition.jpg" alt="Workshop scene gallery featuring a library, radio workbench, and outdoor café" width="480"></a>
      <h3>Build simulation environments</h3>
      <p>Turn a prompt or reference image into a furnished scene, import a Blender environment, or add terrain and obstacles directly.</p>
      <a href="docs/blender-environments.md">Environment guide →</a>
    </td>
    <td width="50%" valign="top">
      <a href="docs/tasks.md#reference-based-scene-generation"><img src="docs/images/workshop-sorting-bench.jpg" alt="A Panda arm sorting a biscuit from a conveyor belt into a tray" width="480"></a>
      <h3>Plan and execute robot motion</h3>
      <p>Spawn Menagerie robots, command named joints, or plan collision-checked Panda reaches and pick-and-place transfers.</p>
      <a href="docs/arm-planning.md">Motion planning guide →</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/training.md#watch-training"><img src="docs/images/workshop-walking.png" alt="Go2 replaying a recorded walking evaluation in the 3D viewer" width="480"></a>
      <h3>Train and evaluate policies</h3>
      <p>Run PPO training on an NVIDIA GPU, watch a robot in the live batch, and replay held-out evaluations. A verified Go2 walking policy averaged 0.479 m/s across eight episodes.</p>
      <a href="docs/training.md">Training guide</a> · <a href="docs/training-verification.json">Measured run</a>
    </td>
    <td width="50%" valign="top">
      <a href="docs/data-collection.md"><img src="docs/images/workshop-data-collection.png" alt="Data collection panel recording a Go2 episode with a live RGB preview" height="270"></a>
      <h3>Record demonstrations</h3>
      <p>Synchronize robot state, applied actions, and camera frames on the simulation clock. Export LeRobotDataset v3.0 demonstrations or COCO vision annotations.</p>
      <a href="docs/data-collection.md">Recording and export guide →</a>
    </td>
  </tr>
</table>

## Get started

Download the [Linux x86_64 AppImage](https://github.com/ismailabouzeidx/Workshop/releases/latest),
make it executable, and launch it.

```bash
chmod +x Workshop-*-x86_64.AppImage
./Workshop-*-x86_64.AppImage
```

On first launch, choose CPU physics or the CUDA runtime for GPU physics and training.
To start with a robot in the scene, create a **Go2 agent workflow** project.

[Run from source](docs/getting-started.md) ·
[Release and runtime setup](docs/release.md) ·
[Connect an MCP client](docs/agents.md#drive-workshop-from-another-agent-mcp)

## Under the hood

The Qt desktop, agents, and planners share one authoritative MuJoCo/mjlab simulation
through validated commands. Execution returns measured state and outcomes.

[Architecture](docs/architecture.md) ·
[Tool reference](docs/harness-tools.md) ·
[Roadmap](docs/roadmap.md) ·
[Robot asset provenance](assets/menagerie/PROVENANCE.md)
