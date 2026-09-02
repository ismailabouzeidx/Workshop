<p align="center">
  <img
    src="docs/assets/workshop-brand.png"
    alt="Workshop — a robot repairing itself with a screwdriver, representing agents that learn by doing"
    width="100%"
  />
</p>

<p align="center">
  <strong>Describe a world. Let the agent build it. Watch it work.</strong>
  <br />
  An LLM-controlled MuJoCo workshop for embodied agents and the Unitree G1.
</p>

<p align="center">
  <img alt="MVP 0.3" src="https://img.shields.io/badge/MVP-0.3-4F6CFF?style=flat-square" />
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11+-1A1A1A?style=flat-square&logo=python&logoColor=F7F7F5" />
  <img alt="Node.js 22.13+" src="https://img.shields.io/badge/Node.js-22.13+-1A1A1A?style=flat-square&logo=nodedotjs&logoColor=F7F7F5" />
  <img alt="MuJoCo" src="https://img.shields.io/badge/Physics-MuJoCo-1A1A1A?style=flat-square" />
  <img alt="Unitree G1" src="https://img.shields.io/badge/Robot-Unitree_G1-1A1A1A?style=flat-square" />
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#the-agentic-loop">Agentic loop</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#current-boundary">MVP boundary</a>
</p>

---

## A robot that learns by doing

Workshop turns a natural-language goal into visible action inside a MuJoCo world. Ask for a G1, obstacles, or a staircase; the language model inspects the scene, selects tools, observes their results, and decides what to do next.

The brand captures that idea directly: **a robot repairing itself with a screwdriver**. It is a symbol of hands-on intelligence—an agent that does not only answer, but acts, checks its work, and improves.

> **There is no scripted production planner.** The LLM chooses the tools, their arguments, their order, and when to stop. Workshop supplies the safe tool boundary, execution budgets, and evidence.

## What the MVP can do

| | Capability | What it looks like |
|---|---|---|
| **Build** | Author a persistent MuJoCo scene | Spawn the real 29-DoF Unitree G1, primitives, obstacles, and parameterized stairs |
| **Arrange** | Edit the world through stable object IDs | Move, rotate, recolor, or remove scene objects across chat turns |
| **Simulate** | Control physics safely | Play, pause, step, reset, and apply bounded forces |
| **See** | Mirror the live world in the browser | Orbit, pan, zoom, select objects, use camera presets, and inspect simulation state |
| **Reason** | Expose the model's actions | Follow every selected tool, status, duration, and result in the activity panel |
| **Evaluate** | Run bounded G1 policy rollouts | Load allowlisted environments and checkpoints, collect metrics, and render MP4 evidence |

Try goals such as:

```text
Spawn a G1 at the origin and surround it with eight large cubes.

Build a staircase two meters in front of the robot, then inspect the scene.

Move the blue cube out of the robot's path and start physics.
```

## The agentic loop

```mermaid
flowchart LR
    U["Your goal"] --> L["LLM agent"]
    L -->|chooses| T["Typed tools"]
    T --> M["MuJoCo world"]
    M -->|state + evidence| L
    L -->|done| R["Result + action trace"]

    G["Runtime guardrails"] -. budgets + validation .-> T
```

The split is intentional:

- **The model owns the plan.** It decides which action is useful next from the conversation, tool schemas, and accumulated results.
- **The runtime owns the fence.** It validates typed arguments, limits model turns and tool calls, isolates MuJoCo workers, and restricts checkpoint access.
- **The UI owns observability.** The world and the complete tool trace remain visible instead of hiding autonomy behind a chat response.

Deterministic model doubles exist only in tests. If the selected model provider is unavailable, the application returns a clear configuration error rather than quietly switching to scripted behavior.

## Interface

Workshop combines a Codex-like assistant with a Unity-inspired simulation workspace:

- a browser-native 3D viewport backed by React Three Fiber
- persistent scene objects synchronized from the MuJoCo scene service
- assistant and activity views for natural-language goals and tool evidence
- direct playback controls for inspection and debugging
- an optional native MuJoCo viewer for diagnostics

The browser viewport is a live representation of scene state; MuJoCo remains the physics source of truth.

## Quick start

### Prerequisites

- Python 3.11+
- Node.js 22.13+
- a WebGL-capable browser
- an mjlab source install and environment for real G1 rollouts
- an NVIDIA GPU for the current Linux mjlab rollout setup

### Install

```bash
git clone git@github.com:ismailabouzeidx/Workshop.git
cd Workshop

python3 -m venv .venv
.venv/bin/pip install -e '.[dev,demo-video,local-model]'
npm install
```

### Run

```bash
WORKSHOP_API_PYTHON=.venv/bin/python ./scripts/dev.sh
```

Open [http://localhost:3000](http://localhost:3000). The API runs at `http://127.0.0.1:8010`.

For UI development without mjlab, use the explicitly labeled demo adapter:

```bash
WORKSHOP_BACKEND=demo ./scripts/dev.sh
```

Demo results identify themselves as fixtures. Workshop never substitutes demo metrics for a failed real rollout.

## Model configuration

### Free local model

Workshop defaults to Qwen3-1.7B running locally through Transformers, so the core loop can be tested without an API key or per-token cost:

```bash
export WORKSHOP_AGENT_PROVIDER=local
export WORKSHOP_LOCAL_MODEL=unsloth/Qwen3-1.7B-bnb-4bit
export WORKSHOP_LOCAL_DEVICE=auto
export WORKSHOP_LOCAL_MAX_NEW_TOKENS=384
export WORKSHOP_AGENT_MAX_MODEL_TURNS=20
export WORKSHOP_AGENT_MAX_TOOL_CALLS=24
export WORKSHOP_AGENT_MAX_ROLLOUTS=3
```

The model unloads before a rollout to release VRAM and reloads from the local cache for the next decision. The small model is useful for free smoke tests; longer, multi-tool goals are more reliable with the OpenAI provider.

### OpenAI

```bash
export WORKSHOP_AGENT_PROVIDER=openai
export OPENAI_API_KEY=your_key_here
export WORKSHOP_OPENAI_MODEL=gpt-5.6-luna
export WORKSHOP_OPENAI_REASONING_EFFORT=medium
```

Both providers use the same model-directed tool loop. Never commit a real API key; `.env*` files are ignored except for `.env.example`.

## MuJoCo configuration

Workshop auto-detects the local development layout used for this project. Override it for another machine:

```bash
export WORKSHOP_MJLAB_ROOT=/path/to/mjlab
export WORKSHOP_MJLAB_PYTHON=/path/to/mjlab/.venv/bin/python
export WORKSHOP_CHECKPOINT_ROOTS=/path/to/allowed/logs
export WORKSHOP_G1_XML=/path/to/unitree_g1/xmls/g1.xml
```

`WORKSHOP_CHECKPOINT_ROOTS` uses the platform path separator (`:` on Linux and macOS). Checkpoints outside those roots cannot be loaded through the tool API.

## Architecture

```mermaid
flowchart TB
    subgraph Client["Browser · vinext / React / Three.js"]
        V["Interactive 3D viewport"]
        C["Assistant + activity trace"]
        P["Selection + playback controls"]
    end

    subgraph API["FastAPI control plane"]
        A["Workshop LLM agent"]
        TR["Typed, bounded tool registry"]
    end

    subgraph Workers["Isolated workers"]
        S["Persistent MuJoCo scene"]
        E["G1 policy evaluation"]
    end

    C -->|goal| A
    A -->|tool calls| TR
    TR --> S
    TR --> E
    S -->|scene state| V
    TR -->|evidence| A
    A -->|answer + trace| C
```

The API process stays lightweight: MuJoCo, CUDA, and MuJoCo Warp are imported only inside the workers that need them.

<details>
<summary><strong>Available tools</strong></summary>

### Scene tools

```text
inspect_scene
clear_scene
spawn_robot
spawn_primitive
spawn_stairs
set_scene_object_pose
remove_scene_object
open_scene_viewer
close_scene_viewer
play_scene
pause_scene
step_scene
reset_scene
apply_scene_force
```

### Evaluation tools

```text
list_environments
load_environment
reset_environment
start_simulation
stop_simulation
inspect_simulation_state
list_checkpoints
load_checkpoint
run_rollout
retrieve_rollout_result
get_episode_statistics
```

The live schemas are available at `GET /api/tools`. A tool can also be invoked directly for debugging:

```bash
curl -X POST http://127.0.0.1:8010/api/tools/spawn_robot \
  -H 'Content-Type: application/json' \
  -d '{"arguments":{"name":"g1","x":0,"y":0,"z":0,"yaw_deg":0}}'
```

</details>

## Project structure

```text
app/                            Studio UI and API proxy routes
components/scene-viewport.tsx   Browser-native 3D scene
backend/workshop/agent.py       Model-directed agent loop
backend/workshop/tools.py       Typed tool registry and budgets
backend/workshop/scene.py       Persistent scene service
backend/workshop/scene_worker.py MuJoCo scene worker
backend/workshop/mjlab_worker.py G1 evaluation worker
backend/tests/                  Runtime and safety tests
scripts/dev.sh                  Combined development launcher
```

## Verification

```bash
make test
npm run lint
```

Or run the suites separately:

```bash
PYTHONPATH=backend python3 -m pytest
npm test
```

The Python suite uses the explicit demo adapter and deterministic model doubles, validating tool sequences, persistence, and checkpoint allowlisting without CUDA or network calls.

## Current boundary

Workshop v0.3 can author and control an interactive scene, choose evaluation actions, observe results, recover within its tool fence, and report what happened. It deliberately cannot yet:

- launch or modify training
- change rewards, curricula, PPO settings, environments, or domain randomization
- write into mjlab or checkpoint roots
- execute user-supplied shell commands or Python
- run an open-ended self-improvement experiment loop

Those capabilities should arrive as new, reviewable tools—not as hidden automation.

## Project context

Workshop is being developed as an agentic systems class project at the American University of Beirut. The current MVP focuses on the central research and product question: **can an LLM turn an embodied goal into transparent, bounded action inside a real simulator?**

---

<p align="center">
  <strong>Workshop</strong><br />
  Build agents that learn by doing.
</p>
