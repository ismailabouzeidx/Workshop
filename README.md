<p align="center">
  <img src="docs/assets/workshop-icon.png" alt="Workshop icon — a robot repairing itself with a screwdriver" width="220" />
</p>

<h1 align="center">Workshop</h1>

<p align="center">
  <strong>Build agents that learn by doing.</strong><br />
  An LLM-controlled workspace for mjlab tasks, RSL-RL training preparation, and Unitree G1 policy evaluation.
</p>

<p align="center">
  <img alt="MVP 0.4" src="https://img.shields.io/badge/MVP-0.4-4F6CFF?style=flat-square" />
  <img alt="mjlab" src="https://img.shields.io/badge/Runtime-mjlab-1A1A1A?style=flat-square" />
  <img alt="RSL-RL" src="https://img.shields.io/badge/Learning-RSL--RL-1A1A1A?style=flat-square" />
  <img alt="Unitree G1" src="https://img.shields.io/badge/Robot-Unitree_G1_29DoF-1A1A1A?style=flat-square" />
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#the-agentic-loop">Agentic loop</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#current-boundary">MVP boundary</a>
</p>

---

## What Workshop is

Workshop turns a natural-language robotics goal into transparent, bounded action over **mjlab's registered task system**. The model can inspect available G1 tasks, choose the right environment, understand its manager graph, prepare an RSL-RL training draft, validate the configuration, and evaluate compatible policy checkpoints.

The brand captures that idea directly: **a robot repairing itself with a screwdriver**—an agent that does not only answer, but acts, checks its work, and improves.

> **There is no scripted production planner.** The LLM chooses the tools, arguments, order, and stopping point. Workshop provides typed tools, runtime validation, execution budgets, and evidence.

## Why mjlab-first

The first Workshop prototype treated a free-form MuJoCo scene as the product's source of truth. That is useful for visual experiments, but it does not define the observations, actions, rewards, terminations, randomization, curriculum, or policy configuration needed for learning.

MVP 0.4 moves the source of truth to mjlab:

| Before | Now |
|---|---|
| Individual MuJoCo bodies and props | Registered mjlab tasks |
| Scene-only state | Complete manager-based RL environments |
| CPU scene stepping | GPU-parallel MuJoCo Warp worlds |
| No path from scene to policy | RSL-RL configuration and checkpoints |
| Visual layout as the environment | Scene + MDP + training configuration |

The browser renders the real 29-DoF Unitree G1 visual mesh from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1).
The registered mjlab configuration—not the browser preview—remains authoritative
for physics, observations, actions, rewards, and training.

## What the MVP can do

- discover Unitree G1 tasks directly from the installed mjlab registry
- inspect observations, actions, rewards, terminations, events, commands, curricula, and metrics
- select one task as the shared workspace, evaluation, and future training context
- visualize flat, rough, and stair task families around the real Menagerie G1 mesh
- configure parallel-world count, iterations, learning rate, seed, video, and run name
- validate a training draft and produce the exact supported mjlab CLI command
- find checkpoints only inside configured allowlisted log roots
- reject incompatible task/checkpoint combinations
- run bounded RSL-RL policy rollouts through the isolated mjlab worker
- collect reward, fall, velocity-tracking, stability, and survival evidence
- expose every model-selected action in the UI
- use free local Qwen inference or the OpenAI Responses API

## The agentic loop

```mermaid
flowchart LR
    U["Your robotics goal"] --> L["LLM agent"]
    L -->|chooses| T["Typed mjlab tools"]
    T --> R["Task registry"]
    T --> D["Training draft"]
    T --> E["Policy evaluation"]
    R & D & E -->|state + evidence| L
    L -->|done| O["Result + action trace"]

    G["Runtime guardrails"] -. validation + budgets .-> T
```

- **The model owns the plan.** It decides which task and action are useful next from the goal, schemas, and accumulated evidence.
- **mjlab owns the environment.** A task bundles the physical scene and the complete manager graph used for learning.
- **The runtime owns the fence.** It validates arguments, restricts filesystem access, enforces budgets, and isolates heavy workers.
- **The UI owns observability.** The selected task, manager graph, training draft, and action trace remain visible.

Deterministic model doubles exist only in tests. If the configured model is unavailable, Workshop returns a configuration error instead of substituting scripted behavior.

## Interface

The studio combines a Codex-like assistant with a compact robotics workspace:

- **Environment** — choose a registered G1 task, inspect its manager graph, and preview its terrain
- **Training** — edit and validate an RSL-RL draft without launching a job
- **Runs** — inspect evidence from bounded policy evaluations
- **Assistant** — describe the outcome you want and watch the LLM choose tools
- **Activity** — audit direct UI actions and model-selected calls

Try prompts such as:

```text
Choose the best mjlab task for teaching G1 to climb stairs.

Inspect the rewards and curriculum for the selected task.

Configure a 4,096-world training draft with a 3e-4 learning rate and validate it.

Find a compatible checkpoint and evaluate it for ten seconds.
```

## Quick start

### Prerequisites

- Python 3.11+
- Node.js 22.13+
- a WebGL-capable browser
- an mjlab source installation
- an NVIDIA GPU for training and the current Linux rollout setup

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

Open [http://localhost:3000](http://localhost:3000). The control API runs at `http://127.0.0.1:8010`.

For frontend development without mjlab:

```bash
WORKSHOP_BACKEND=demo ./scripts/dev.sh
```

The demo backend identifies itself explicitly and never substitutes fixture metrics for a failed physical rollout.

## Model configuration

Workshop defaults to a free local model:

```bash
export WORKSHOP_AGENT_PROVIDER=local
export WORKSHOP_LOCAL_MODEL=unsloth/Qwen3-1.7B-bnb-4bit
export WORKSHOP_LOCAL_DEVICE=auto
export WORKSHOP_LOCAL_MAX_NEW_TOKENS=384
```

Use OpenAI for more reliable multi-tool planning:

```bash
export WORKSHOP_AGENT_PROVIDER=openai
export OPENAI_API_KEY=your_key_here
export WORKSHOP_OPENAI_MODEL=gpt-5.6-luna
export WORKSHOP_OPENAI_REASONING_EFFORT=medium
```

Both providers use the same tool-directed loop. Never commit a real API key; `.env*` files are ignored except for `.env.example`.

## mjlab configuration

```bash
export WORKSHOP_MJLAB_ROOT=/path/to/mjlab
export WORKSHOP_MJLAB_PYTHON=/path/to/mjlab/.venv/bin/python
export WORKSHOP_CHECKPOINT_ROOTS=/path/to/mjlab/logs/rsl_rl
export WORKSHOP_MJLAB_DEVICE=cuda:0
```

`WORKSHOP_CHECKPOINT_ROOTS` uses the platform path separator (`:` on Linux and macOS). Checkpoints outside these roots cannot be selected through the agent.

## Architecture

```mermaid
flowchart TB
    subgraph Client["Browser · vinext / React / Three.js"]
        P["Task preview"]
        M["Manager graph"]
        C["Training + assistant"]
    end

    subgraph API["FastAPI control plane"]
        A["Workshop LLM agent"]
        TR["Typed mjlab tool registry"]
        W["Workspace state"]
    end

    subgraph MJ["Installed mjlab"]
        RG["Registered tasks"]
        MW["MuJoCo Warp environments"]
        RL["RSL-RL policies"]
    end

    C -->|goal| A
    A -->|tool calls| TR
    TR --> W
    TR --> RG
    TR --> MW
    TR --> RL
    RG --> P
    RG --> M
    TR -->|evidence| A
```

The API remains lightweight. Task discovery, MuJoCo Warp, CUDA, and policy loading happen inside an isolated process using mjlab's own Python environment.

<details>
<summary><strong>Agent tool surface</strong></summary>

```text
list_mjlab_tasks
select_mjlab_task
inspect_mjlab_workspace
configure_training_draft
validate_training_draft

list_policy_checkpoints
load_policy_checkpoint
reset_mjlab_environment
start_mjlab_simulation
stop_mjlab_simulation
inspect_simulation_state
run_policy_rollout
retrieve_rollout_result
get_episode_statistics
```

The live schemas are available at `GET /api/tools`. Registered tasks are available at `GET /api/mjlab/tasks`.

</details>

## Verification

```bash
make test
npm run lint
```

The backend suite uses an explicit demo adapter and deterministic model doubles to validate task selection, training-draft generation, compatibility checks, tool budgets, and rollout reporting without launching CUDA work.

## Current boundary

Workshop v0.4 can select and inspect real mjlab tasks, prepare a training configuration, validate the exact launch command, and evaluate existing policies. It deliberately does not yet:

- launch, pause, resume, or terminate training jobs
- edit reward functions or manager code
- create and register new task packages
- write into the mjlab source tree or checkpoint roots
- execute user-provided shell commands or Python
- run an open-ended self-improvement experiment loop

The next milestone can add a reviewed training-job tool around `mjlab.scripts.train.launch_training`, with durable run state, log streaming, cancellation, GPU arbitration, and explicit user approval.

## Project context

Workshop is being developed as an agentic systems class project at the American University of Beirut. MVP 0.4 focuses on a precise question: **can an LLM turn an embodied learning goal into a transparent, valid mjlab task and training plan?**

---

<p align="center"><strong>Workshop</strong><br />Build agents that learn by doing.</p>
