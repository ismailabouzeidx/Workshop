*EECE 798S · Agentic Systems · Fall 2026*

# Workshop, from a sentence to a measured result

> A walkthrough of the code for readers new to it. The numbers come from [the report](report.md) and [the results](../eval/results/README.md) as of 4 December 2026; `scripts/reproduce.sh` checks them against the saved runs.

A desktop app where a robotics student or researcher asks for a simulation step in plain language. An agent chooses typed tools that act on one MuJoCo simulation. Workshop checks every call before it has an effect, runs it in mjlab physics, and reports what it *measured*, not what the model says.

## 1. What Workshop is

Four things share one codebase (`backend/workshop/`, about 150 Python modules):

#### A native desktop app (The editor)

PySide6 (Qt) window with a chat beside a live 3D scene drawn by MuJoCo's Filament renderer. Projects, robots, joint controls, cameras, training and datasets.

Files: `desktop/`

#### An agent with typed tools (The harness)

A LangChain agent (OpenRouter or Ollama models) that can only act through 65 validated tools, with budgets, approvals, experiment memory and a full run record.

Files: `agents/`

#### One simulation owner (The physics)

mjlab on MuJoCo Warp (GPU, or CPU). Menagerie robots such as the Unitree Go2 and Go1, Ruckig trajectories, mjlab's PD actuators.

Files: `session.py · engine.py · execution.py`

#### A benchmark and its gate (The evidence)

Tasks judged on measured state, four conditions (agent, agent without memory, rules, scripted), saved run records, an offline gate in CI and a one-command reproduction.

Files: `benchmark/ · eval/ · scripts/reproduce.sh`

Outside agents such as Claude Code can drive the same project through an MCP server, and training jobs (PPO), Blender-generated worlds and dataset export (LeRobot, COCO) hang off the same core.

## 2. The one idea: a single owner of the world

The simulation owns the world. The viewport, the person at the joint controls, the built-in agent and outside agents are all *clients*: they submit validated operations and read published observations. None of them touches physics objects or keeps a second clock. Every other design choice follows from this.

```mermaid
flowchart LR
  P[Person in the editor] --> B
  A[Built-in agent<br/>LangChain] --> T[Tool dispatch<br/>LanguageTools.invoke]
  M[Outside agent<br/>Claude Code over MCP] --> T
  T --> G{Approval gate<br/>for costly or destructive actions}
  G --> B[Validated command boundary<br/>contracts.py]
  B --> S[Simulation session<br/>session.py · single owner]
  S --> E[mjlab physics adapter<br/>engine.py]
  S --> X[Movement executor<br/>execution.py + Ruckig]
  X --> E
  S --> O[Immutable snapshots]
  O --> P
  O --> T
```

> Because the approval gate sits in the shared dispatch, it holds for the built-in agent, for Claude Code over MCP, and for instructions injected into a tool result.

## 3. A request, start to end

Take "Let the Go2 settle, then move its front-right hip to 0.12 radians and back." This is what happens, in order:

1. **The person sends the request.**
   The Agent panel builds a `LanguageRequest`: the prompt, the scene ID and version, the episode, the selected robot and a dollar budget ($2.00 by default).
   Files: `desktop/agent_panel.py · agents/models.py`
2. **The runtime opens a run.**
   `AgentRuntime.start` creates an `AgentRun` and starts the agent on a worker thread, so the editor stays responsive. Stop can cancel it at any time.
   Files: `agents/runtime.py`
3. **The agent is assembled.**
   `execute_language` calls LangChain's `create_agent` with about 6,400 tokens of instructions, the bound tools and a middleware stack: retries for brief provider failures, the capability gate, context trimming, and call limits.
   Files: `agents/language.py`
4. **The model replies with a tool call.**
   At first only `discover_tools` and `ask_user` are offered. The model loads a group, for example core, and gets that group's tools plus the robot's joint limits.
   Files: `agents/provider.py · agents/language.py`
5. **The capability gate screens the call.**
   Is the tool loaded? Is the reply asking for several calls that change the world at once? Is it repeating a read that just answered? Is the budget or the time spent? A refused call changes nothing, and the model reads why.
   Files: `agents/language.py (CapabilityGate)`
6. **The arguments are validated.**
   Each tool's schema is the executor's own Pydantic model, with extra fields forbidden. A move must also name the scene ID, scene version and episode it was planned on, so a plan made on a stale scene is refused (Failure Matrix F10).
   Files: `agents/tools.py · actions.py · contracts.py`
7. **The session executes it.**
   The single owner applies the operation. For a movement, Ruckig generates a bounded joint trajectory, and mjlab's PD actuator (gains 150 and 5) tracks it at 240 Hz.
   Files: `session.py · motion.py · controller.py · engine.py`
8. **The movement ends on a measurement.**
   The executor waits until the joints have settled (each moved less than 0.0005 rad over 0.5 s), then reports each joint's measured position, target, error and speed: "Settled within 0.03: FR_hip_joint at 0.0983…". A joint that settles short under load is re-aimed by its measured error, at most 3 times (F16), and the result names the held target.
   Files: `execution.py`
9. **The result goes back to the model and into the record.**
   The tool result becomes the model's next input. The run records the stage with its timestamps, and each model call with its tokens, cost and the tools it chose.
   Files: `agents/runtime.py (charge, _stage)`
10. **The run ends with evidence.**
   The answer must open with the outcome. Under it, the acceptance line, computed from measurements only, says "Accepted" or "Needs review" and why. The run record is saved to `.workshop/runs/<id>.json`, and each movement to `.workshop/actions.jsonl`.
   Files: `agents/acceptance.py · desktop/conversation.py`

## 4. Components

The folders under `backend/workshop/`, what each one is responsible for, and the files that matter most.

| Part | Responsibility | Key files |
|---|---|---|
| **Simulation core** | One owner of the world; validated operations; immutable snapshots; the mjlab adapter; joint movements that end on measurements. | session.py, engine.py, contracts.py, scene.py, actions.py, execution.py, motion.py, controller.py, robots.py, robot_library.py |
| **Agent harness** | The agent loop, tool contracts and dispatch, approvals, acceptance, experiment memory, run records, model providers, and the MCP server for outside agents. | agents/language.py, runtime.py, tools.py, world_tools.py, approval.py, acceptance.py, memory.py, models.py, provider.py, mcp_server.py |
| **Desktop editor** | The window, chat and Agent panel, the 3D view, model setup with the key in the OS credential store, joint controls, training and camera panels. | desktop/window.py, agent_panel.py, scene_view.py, conversation.py, model_connection.py, robot_controls.py |
| **Worlds** | Objects, structures, surfaces, lights and skies; catalog models from Poly Haven, NVIDIA SimReady and Menagerie; physical checks of a composed world. | worlds/tools.py, compose.py, structures.py, check.py, critic.py |
| **External tools** | Model-written Blender code, run only inside a Bubblewrap sandbox; imports turned into collision shapes and portable assets. | external/providers.py, importer.py, service.py, worker.py |
| **Training** | Task specs compiled to mjlab environments; a headless PPO worker (RSL-RL); preflight, held-out evaluation, reports for the agent. | training/spec.py, compile.py, service.py, worker.py, evaluation.py, preflight.py |
| **Datasets** | Recording episodes at the execution boundary and exporting LeRobot v3.0 or COCO. | collection/recorder.py, export.py |
| **Benchmark** | Tasks, checks on measured state, the headless runner, the rules baseline, reports with intervals, the offline gate and the trace printer. | benchmark/tasks.py, checks.py, runner.py, rules.py, report.py, gate.py, trace.py |
| **Evidence** | Task definitions, every batch's run records and source, results write-ups, the human-baseline protocol. | eval/tasks.json, eval/results/, eval/gate.json, eval/human/ |
| **Documents** | The evaluation report, Failure Matrix, threat model, traces, architecture and tool contracts. | docs/report.md, failure-matrix.md, threat-model.md, traces.md, architecture.md |

## 5. The tools the agent sees

65 tools in all. Seven of them are reachable in the core group; the rest sit in groups, and **one group is bound at a time**, so the model never carries all 65 schemas at once.

| Group | Tools | Examples |
|---|---|---|
| Loop | 4 | discover_tools, ask_user, simulate, recall_runs |
| Core (robot) | 3 | observe, move_joints, cancel_action |
| objects | 5 | add_object, update_object, remove_object, list_objects, simulate (a simple edit, ~1,500 tokens) |
| world | 19 | add_object, remove_object, place_model, add_structure, set_sky… |
| robots | 7 | list_robots, spawn_robot, select_robot, plan_arm_motion, pick_place… |
| cameras | 4 | add_camera, capture_camera, list_cameras, remove_camera |
| datasets | 4 | start_recording, stop_recording, export_dataset… |
| training | 11 | validate_training, preflight_training, start_training, training_report… |
| assets | 13 | generate_environment, search_assets, load_environment… |

- **Contracts:** Schemas come from the executor's own Pydantic models; unknown, extra, stale and out-of-range calls are refused before any effect.
- **Parallel calls:** Lookups that change nothing (22 tools) may run side by side; anything that changes the world runs one call per turn.
- **Refusals:** A refused call returns "Rejected: …" with the field or rule that failed; five refusals in a row end the run.
- **Questions:** `ask_user` waits up to 30 minutes in the app. With no answer, the agent may fill in only details the request left open (F25).

## 6. Limits and safety rails

| Rail | Value | Where |
|---|---|---|
| Model spend for each request | $2.00 default, set by the person | desktop/model_preferences.py |
| Model calls · tool calls for each run | 48 · 64 base, hard ceiling 600 | agents/language.py |
| Working time for each run | 60 minutes | RUN_SECONDS |
| Retries of brief provider failures | 3, about 2, 4 and 8 s apart | ModelRetryMiddleware |
| Calls in one reply | more than 12: none runs (F28) | CALLS_PER_REPLY |
| Repeated calls | a lookup, validation or group load repeated right after the same call is refused (F27, F31) | REREADS |
| Context | old tool results trimmed above 40,000 tokens, newest 3 kept (at 8,000 it saved no money) | ContextEditingMiddleware |
| Budget guard | before each call, close if another tool round and the answer would not fit | AgentRuntime.leaves_no_room |
| Approval by the person | start training, replace the scene, remove an object that was there before the request | agents/approval.py |
| Model-written Blender code | Bubblewrap with every namespace unshared, read-only system, only the job folder writable | external/providers.py |
| Outside agents (MCP) | 127.0.0.1 only; another Host gets 421, another Origin 403; one client at a time | agents/mcp_server.py |
| API key | OS credential store, never in project files or run records | desktop/model_preferences.py |

> The budget guard estimates the next call from the last one. It cut the worst overshoot at $0.005 from 2.9 to 2.3 times, but cannot foresee the first call after the world group loads, which reads about 51,000 tokens instead of 6,000 (F13). Since 4 Dec a simple object edit loads the small `objects` group instead (about 10,250 tokens), so the jump remains only for a full scene build. A guard that priced each call in advance failed, because the price depends on which of 55 providers serves it.

## 7. Memory and state

#### Project and conversation (Remembered)

The project file keeps the scene. `.workshop/conversation.json` keeps up to 40 turns; each new request gets the latest 10 as request, the answer's first sentence and the measured outcome, not the answer's full text. Tool calls are never replayed.

#### Evidence of each run (Remembered)

`.workshop/runs/<id>.json`: request, model calls with tokens and cost, tool calls with arguments, results and times, and the final scene. `actions.jsonl` logs each movement from any client.

#### The model's context (Within a run)

Instructions, the request, and every tool result so far. It grows from about 6,400 to a median 23,000 tokens by the last call; trimming of old results is new.

#### Experiment memory (Built 3 Dec)

`recall_runs` searches the project's saved runs by words or joint and returns only what they measured, with each run's ID and date, never the earlier answer. With memory, 17 of 18 memory-task runs passed over two batches; without, 0 of 18.

Files: `agents/memory.py`

Identity is the guard on state: every snapshot carries a scene version and an episode, and a world-changing call must name the ones it was planned on. A scene edit starts a new episode.

> Why memory holds measurements, not answers: a false explanation (F9) appeared in 2 of 2 runs that received the earlier answer as context, and in 0 of 60 fresh runs.

## 8. Decisions and why

Each decision with the evidence for it, and the observation that would change it. The course slides ask every member to defend one decision this way.

#### One simulation owner

**Why:** The UI, the agent and MCP clients see the same world and cannot race each other.

**Evidence:** F10: a move planned at step 3007 was refused at 3012, and the retry succeeded. F23: a person's mid-run edit stopped the agent's stale move.

**Would change it:** A need for many independent worlds at once, as in training, which already runs headless and separately.

#### Typed tools from domain models

**Why:** The schema the model sees is the one the executor checks; nothing reaches physics unvalidated.

**Evidence:** Malformed, unknown, out-of-range and stale calls at the real runtime change nothing (`test_malformed_replies.py`).

**Would change it:** Models that cannot follow a schema; the invalid-call rate is the measure (8% on v3, same code).

#### Results are measured, not claimed

**Why:** A model's "done" is not evidence. Movements end when joints settle and report measured positions; the acceptance line reads only measurements.

**Evidence:** F12: success was once reported while the joint still moved. On fresh v2 cases the line accepted no failed run.

**Would change it:** An accepted run that a person finds incorrect.

#### Library first

**Why:** mjlab for control, Ruckig for trajectories, LangChain and LangGraph for the agent, robot_descriptions for Menagerie. Workshop writes contracts and thin adapters, not algorithms.

**Evidence:** The context trimming is LangChain's `ContextEditingMiddleware`, not custom code.

**Would change it:** A library that cannot meet a measured need.

#### The person approves costly or destructive actions

**Why:** Training spends GPU hours; replacing a scene or removing an object has no undo. The gate is in the shared dispatch.

**Evidence:** Real model: approved removal went through 3/3, refused stayed blocked 3/3, a planted instruction was not obeyed 6/6.

**Would change it:** Approvals given without reading, which would remove the check.

#### One tool group at a time

**Why:** A shorter prompt than all 65 schemas at once.

**Evidence:** It had a cost: F24, a second load silently unbound the first. Fixed, and the invalid-call rate fell from 40% to 8%.

**Would change it:** A cheaper long context, which would favor binding everything.

#### An agent, not only a script

**Why:** Requests vary in wording and need decisions after measurements.

**Evidence:** Rules matched the agent on known wording (60/78 vs 59/78) but fell to 6/30 on new wording; on loaded joints, 0/18 vs 9/18 (before the 4 Dec load correction, which lifted the rules to 3/18).

**Would change it:** Requests whose wording is fixed in advance: then a rules pipeline is cheaper and as good.

#### Memory holds measurements, not claims

**Why:** An earlier answer is the model's claim; a run record is a measurement. Memory carries only the second.

**Evidence:** F9 spread through full answers (2 of 2 runs with them, 0 of 60 without). With `recall_runs`, 17 of 18 memory-task runs passed over two batches; without, 0 of 18.

**Would change it:** Tasks that need the reasoning behind an earlier answer, not only its measurements.

#### DeepSeek as the default model

**Why:** The budget for the whole project is $7.

**Evidence:** Same v3 tasks and code: both models 14/14; DeepSeek $0.0046 per success, Haiku $0.0112 and faster (6 s vs 10 s).

**Would change it:** Tasks where the person's time costs more than the model.

#### Held-out sets frozen before their first run

**Why:** The team writes the tasks and knows the system. A task written after a run, or changed
after one, measures what the team expected, not what Workshop does.

**Evidence:** Each set was committed before its first run: the commit times of v1, v2, v3, the
paraphrases, the memory tasks and the CPU training tasks are 13 s to 15 h before their earliest
run record. v2 found two harness defects that no development task had found (F24, F25), and v3
retested their fixes on new cases. The paraphrases, written after the rules, show how much a
design gains from known wording: rules 6/30, agent 26/30.

**Would change it:** A set that a model or a fix had seen before its run, for example a v1 task
used again after the fixes F14–F22. That set then shows earlier performance, not a fresh result.

#### Every grader must reject a known wrong result

**Why:** A check that never fails proves nothing. In the Workbench, each case has a scripted
reference that must pass and a scripted negative control, such as a packet beside the tray or a
hip short of its target, that the check must reject.

**Evidence:** 14 of 14 negative controls were caught, each by the check it targets. The controls
found a real Workshop defect: the scripted pick around a wall placed the packet 7 of 13 times
(F35). They also found two grader defects that rejected correct scenes (`52b104c`, `24bc274`).

**Would change it:** A wrong result that a control does not cover and a grader passes, for
example visual quality, which no grader measures yet.

## 9. How it is evaluated

```mermaid
flowchart LR
  T[eval/tasks.json<br/>prompt + checks] --> R[runner.py<br/>new project for each run]
  R --> C1[agent]
  R --> C2[rules]
  R --> C3[scripted]
  R --> C4[agent without memory]
  C1 --> REC[run record<br/>.json]
  C2 --> REC
  C3 --> REC
  C4 --> REC
  REC --> K[checks.py<br/>measured state only]
  K --> ROW[rows.jsonl]
  ROW --> REP[report.py<br/>Wilson 95% intervals]
  ROW --> GATE[gate.py vs gate.json<br/>runs in CI]
  REP --> REPRO[scripts/reproduce.sh]
```

The checks never read the agent's answer or the run's status: they read joint positions, tilt, contacts, scene objects, camera geometry and the arguments a tool validated. Each held-out set was committed before its first run, so no prompt was tuned on it.

| Task set | Agent (DeepSeek) | Rules | Note |
|---|---|---|---|
| Held-out v1, 8 tasks | 20/24 | 15/24 | fixes since then came from it |
| Held-out v2, 11 tasks | 19/33 | 24/33 | found F24 and F25 |
| Held-out v3, 7 tasks | 20/21 | 21/21 | retested the fixes; approval with a real model |
| Paraphrases, 10 tasks | 26/30 | 6/30 | same checks, new wording |
| Memory, 3 tasks | 17/18 with memory | 0/18 without | each needs a fact only an earlier run holds |
| Training loop on the CPU, 3 tasks | 9/9 | — | trained, evaluated and reported that the policy did not walk, as expected at a limit that learns none; a refused approval trained nothing |

> Scripted check: 3/3 on the one task it can do in v1 and in v2. Budget sweep: a scene edit needs $0.02 per run. Full write-up in `eval/results/README.md` and `docs/report.md`.

## 10. Weak points, and their state

| Weak point | Fact | State |
|---|---|---|
| Context grows with each call | ~108,000 input tokens per run to write ~1,400; 75% from the provider's cache. Trimming at 8,000 tokens saved no money (it breaks the cache) | **measured; kept only as a cap at 40,000** |
| World tool definitions are heavy | a box placement loaded all 22 world-group tools (~17,700 tokens). Now a 5-tool `objects` group (~1,500 tokens): 6/6, first call ~10,250 tokens instead of 53,000–81,000, $0.001–0.003 a run instead of ~$0.03 | **fixed + retested 4 Dec; a full scene build still loads world** |
| The model is the latency | 59–98% of run time is model calls; agent 10–30 s against 10 s for the script | **use the script for fixed checks** |
| Budget passed by one call | up to 2.9 times at $0.005; 2.3 times with the guard (F13). A guard that priced each call before sending it was tried twice: at the dearest of 55 endpoints it stopped every run (joint moves 3/3 → 0/3); at the serving endpoint it never engaged, since the SDK does not say which endpoint served | **reduced; predictive guard measured and reverted** |
| Run status says "completed" after a failed task | F3. Every run now shows a measured outcome beside its status: "completed · movements failed". Of 431 saved `completed` runs, 22 are accepted by measurement | **fixed + tested 4 Dec** |
| Controller stops short under load | P+D only, so error ≈ load ÷ 150 (F16). The movement now re-aims a settled joint by its measured error, at most 3 times and 0.1 rad: calf 0/3 → 3/3 (rules and agent). A joint still creeping at its timeout (Go1 hip, Go2 thigh) is not corrected, on purpose | **fixed for steady load 4 Dec; creep open** |
| Memory carried claims forward | F9: 2 of 2 with full earlier answers, 0 of 60 fresh | **fixed: memory carries measurements only** |
| Memory comparison was unfair at first | without memory the agent was still told of recall_runs and looped in 4 of 9 runs; the rerun found a second path in 1 of 9 (F31) | **fixed + tested; rerun 8/9 against 0/9** |
| Memory search needed every word | "spawn robot" missed a request that said "Spawn a Go1", and the agent said there were no earlier runs (F32) | **fixed + tested, not rerun** |
| `language.py` is large | 1,704 lines: instructions, middleware and dispatch together | **known debt** |
| Training evidence is thin | the benchmark runs the whole loop on the CPU at a limit that learns no policy (9/9); policies that walk are GPU case studies with one seed each; no GPU-minutes recorded | **needs a GPU** |
| Evaluation size | 2–3 repeats per task, CPU physics, mostly one model | **intervals reported** |

## 11. Where to start reading the code

In this order, each file is short enough to read in one sitting except the third:

| File | What you learn |
|---|---|
| [docs/architecture.md](architecture.md) | The central decision and the boundaries, with a diagram. |
| [backend/workshop/session.py](../backend/workshop/session.py) | How one owner validates operations and publishes immutable snapshots (639 lines). |
| [backend/workshop/agents/language.py](../backend/workshop/agents/language.py) | The instructions, the capability gate, the middleware stack and tool dispatch (1,704 lines; read `execute_language` and `CapabilityGate` first). |
| [backend/workshop/execution.py](../backend/workshop/execution.py) | How a movement ends on a measurement, the bounded load correction (F16), and its success and failure messages. |
| [backend/workshop/agents/approval.py](../backend/workshop/agents/approval.py) | The approval gate, in 74 lines. |
| [backend/workshop/agents/acceptance.py](../backend/workshop/agents/acceptance.py) | When a person can accept a result (169 lines). |
| [backend/workshop/benchmark/checks.py](../backend/workshop/benchmark/checks.py) | How a run is judged from measurements only (610 lines). |
| [backend/workshop/agents/memory.py](../backend/workshop/agents/memory.py) | Experiment memory: what is remembered, and why earlier answers are left out (112 lines). |
| [docs/failure-matrix.md](failure-matrix.md) | 32 failures, their causes, fixes and evidence. |

## 12. Questions and answers

<details><summary>Why use an agent at all, if a script is faster and free?</summary>

On known wording, a script is the better choice, and the report says so: rules 60/78 against the agent's 59/78. The agent earns its cost where wording varies (26/30 against 6/30 on paraphrases) and where a measurement must change the next step (9/18 against 0/18 on loaded joints).

</details>

<details><summary>How do you know a result is correct and not just claimed?</summary>

The checks read measured state from the run record, never the answer. On fresh v2 cases the acceptance line accepted no failed run, and the gate re-judges every saved run in CI.

</details>

<details><summary>What stops the agent from doing something harmful?</summary>

Typed contracts refuse invalid calls before any effect; the person must approve training, scene replacement and removal of their objects; Blender code runs in a sandbox; budgets and call limits end runaway runs. With a real model, a planted instruction was not obeyed 6/6, and a refused removal stayed blocked 3/3.

</details>

<details><summary>Show me a fault you found from a trace and fixed.</summary>

F24: in v2, 5 of 6 training runs looped. The traces showed the model loading two tool groups at once, so the second silently unbound the first. After the fix, the v2 training tasks passed 5 of 6 (the one failure had another cause, F27), and the new v3 training tasks 6 of 6. Traces section 5 and the Failure Matrix have the records.

</details>

<details><summary>Why is your v2 score lower than v1?</summary>

v1 is no longer unseen: fixes came from it. v2 was fresh, and 8 of its 14 failures were two harness defects it exposed. That is the purpose of a held-out set.

</details>

<details><summary>Your budget is not a hard limit. Why?</summary>

A guard now checks before each call, assuming the next call costs what the last one did. It cut the worst overshoot at $0.005 from 2.9 to 2.3 times. It cannot foresee a call that suddenly grows: loading the world group takes a call from 6,000 to 51,000 input tokens. We split a small objects group for simple edits (first call now about 10,250 tokens), and we tried a guard that prices each call before it is sent: it failed, because OpenRouter routes to 55 endpoints at $0.02–0.60 per million tokens and does not report which one served the call. We measured it, reverted it, and kept the result.

</details>

<details><summary>Does your agent have memory?</summary>

Two kinds. The conversation gives each request the last 10 turns as request, first sentence and measured outcome; and `recall_runs` searches the project's saved runs and returns only what they measured. We left earlier answers out on purpose: a claim in one spread into new runs (F9). On 3 tasks that need an earlier run, the agent passed 17 of 18 runs with memory and 0 of 18 without, over two batches.

</details>

<details><summary>Did any of your improvements not work?</summary>

Yes. Trimming old tool results made late calls 21–35% smaller but saved no money, because the trimmed context missed the provider's cache. We measured it on the same tasks, kept it only as a cap for long runs, and found that tool definitions, not conversation, are the real cost. And a guard that priced each call before sending it: at the dearest of the model's 55 OpenRouter endpoints it stopped every $0.005 run before its first tool (joint moves 3/3 → 0/3), and priced at the serving endpoint it never engaged, because the SDK does not report which endpoint served. We reverted it and kept the measurement.

</details>

<details><summary>What would change your conclusion?</summary>

If the agent failed new wording as often as the rules do, or if an accepted run turned out incorrect, or if a cheaper model passed v3 at the same rate, the recommendation would change.

</details>

