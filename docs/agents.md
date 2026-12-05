# Connect an agent

Open **Tools** in the project header to inspect available tools and their schemas.
The built-in agent discovers tools by group, including `world`, `robots`, `cameras`,
`datasets`, `objects`, `training`, and `assets`. [Tool reference](harness-tools.md)

## Run a language task with OpenRouter

Open the model button in the composer and choose **OpenRouter → Browse models**.
Search by name or model ID and choose one marked **Chat and tools** to run Workshop
tasks. The picker loads the current catalog and supports refresh. You can also enter
an ID directly. Enter your OpenRouter API key and accept. Enter a task and click **Send**.
The same discovery, world, Blender and training tools are available to either provider.
Model choices are remembered across projects and launches. The masked API key is
saved in your system credential store through `keyring` 25.7.0 (MIT, Python ≥3.9).
Linux needs an unlocked Secret Service provider such as GNOME Keyring or KWallet.
If the store is unavailable, Workshop reports that the key is session-only.
You can also configure your local `.env`:

```dotenv
WORKSHOP_AGENT_PROVIDER=openrouter
WORKSHOP_AGENT_MODEL=provider/model-id
OPENROUTER_API_KEY=your-key
```

Replace `provider/model-id` with an actual OpenRouter model ID that supports tools.
Tasks and environment observations go to OpenRouter and its selected model provider;
OpenRouter bills API usage. The key is masked in setup and is not written to project
files or agent run records. `WORKSHOP_AGENT_BASE_URL` applies only to Ollama.
Switch back using **the model button → Ollama**, or set `WORKSHOP_AGENT_PROVIDER=ollama`.

The adapter uses [LangChain's native ChatOpenRouter integration](https://reference.langchain.com/python/langchain-openrouter/chat_models/ChatOpenRouter)
(`langchain-openrouter` 0.2.8, MIT; OpenRouter SDK 0.10.8, Apache-2.0). Both support
Workshop’s Python 3.11–3.13 range. Requests have a 10-minute
timeout and a 16,000-token output limit, so whole Blender scene scripts fit, with SDK
SDK retries disabled. The agent runtime retries brief provider failures.
Tests cover tool calls, authentication, server failures, and native provider switching.
The evaluation report includes runs with live OpenRouter models. [Evaluation report](report.md)

The **$** field beside the prompt sets the request's model budget, which defaults
to $2. Workshop checks the provider's reported spend between calls, so one call
can exceed the limit. Choosing **No budget** removes the cap. Local Ollama calls
report no spend. [Cost and constraints](report.md#8-cost-and-constraints)

## Run a language task with Ollama

Install [Ollama](https://docs.ollama.com/linux), then start its server if your
installation does not already run it as a service:

```bash
./scripts/run-ollama.sh
```

In another terminal, pull a model that supports tools and confirm it is available:

```bash
ollama pull qwen3:1.7b
ollama list
```

[`qwen3:1.7b`](https://ollama.com/library/qwen3:1.7b) is a 1.4 GB example with tool
support; larger models such as `qwen3:4b` can also be used. Model downloads and inference
memory are additional to Workshop's
physics requirements; larger models need more RAM/VRAM. Workshop does not install
Ollama, download weights, or start its server when opening a project.

For Ollama, set these values in `.env` or choose Ollama in model setup:

```bash
WORKSHOP_AGENT_PROVIDER=ollama
WORKSHOP_AGENT_MODEL=qwen3:1.7b
WORKSHOP_AGENT_BASE_URL=http://127.0.0.1:11434
```

Use the exact model tag you pulled. Existing `.env` files need these entries
added. Alternatively, click **the model button in the composer** to enter a model tag and Ollama
server URL. Your saved model choice takes precedence over `.env`. This connection needs no API key.
The task and observations go to the configured Ollama server; remote tracing is disabled.

1. Launch `./workshop`, create a **Go2 agent workflow** project, and wait for preparation.
2. Select the robot in the scene, and enter a task such as:
   “Let the Go2 settle, move its front-right hip to 0.08 radians, then return it
   to its starting target and report the measured results.”
3. Click **Send**. The model uses `discover_tools` to load tool schemas and
   get the current scene and episode identity and source joint limits.
4. Follow **Execution**, **Trace**, and **Evidence** for tool calls and measurements.
   Workshop saves finished runs to `.workshop/runs/`. **Export run** saves the
   latest run without its final scene snapshot.

Alongside the three robot/environment tools, the language harness implements:

- **`discover_tools`** — discover the selected robot's implemented capabilities and schemas.
- **`simulate`** — advance the existing world for 0.1–5 simulation seconds, pause,
  and return physical state; useful for settling and inspecting dynamics.

The language `move_joints` adapter submits the existing typed action, starts
playback, waits for its measured terminal result, and pauses. Its returned snapshot
includes the action status and failure reason; the trace retains completion-time
measurements. A timeout is returned to the model as a failed movement so it can
respond to the result. The underlying environment/API still acknowledges acceptance
first; it does not equate acceptance with success. Physics stays paused between tools.

Run completion and measured outcome are displayed separately. The acceptance
line shows **Accepted** or **Needs review** for movements based on measurements
such as joint error and robot stability. Follow-up requests use recent measured
outcomes, and the agent can search earlier project records with `recall_runs`.
[Run records and observations](code-tour.md#3-a-request-start-to-end)

Go2, Go1 and downloaded quadrupeds train PPO policies from
[task specs](training.md#task-specs). The built-in
tasks are walking, climbing stairs, turning in place, standing up after a fall,
jumping and pushing a ball. A model can also write its own spec from mjlab's terms
and checked math expressions, which preflight tries before training. Camera
capture is available; the text-only model receives metadata, not image pixels.
Demonstrations and labeled camera datasets are available in the datasets tool group.

Read-only lookups can run together. Operations that change the world run one at
a time. Workshop asks for approval before the first training attempt in a request,
before replacing a scene, and before removing user objects. Once training is
approved, the agent can read each attempt's report and retry within the request's
training budget. [Approvals and budgets](threat-model.md)

Goals keep existing source joint limits, scene/episode
validation, action deadlines, and motor limits. Invalid requests and changed episodes
stop the run. A run adopts its own successful scene edits while retaining its
original request in the report. **Stop** interrupts inference, cancels only the run's active movement,
holds its reference, and pauses the simulation. The Data collection tools record
control-rate demonstrations separately. [Recording and export](data-collection.md)
When a task leaves out something that matters, such as "add a camera" without
saying where, the model asks: the Agent panel shows its question with suggested
answers and a box for your own. Otherwise its reply ends with the assumptions it made.
The reply appears in the Agent panel as the model writes it, and a reasoning model's
thinking shows dimmed above it while it works out what to do, so a long model call reads
as progress rather than a stalled "Thinking…". The thinking stays with each turn afterwards;
the composer's **Thinking** switch shows or hides it everywhere and is remembered. Enter
sends a message; Shift+Enter starts a new line.
Stopping a model turn also cancels a training job it started. After the turn finishes,
use **Training → Cancel training** to stop its independent learning job.

LangChain 1.4.4 supplies the agent/tool loop and call-limit middleware on LangGraph
1.2.14. The native provider adapter uses `langchain-ollama` 1.1.0 and Ollama's Python
SDK 0.6.3. These packages are MIT licensed and compatible with Workshop's Python
3.11–3.13 range. See the official [LangChain agent API](https://docs.langchain.com/oss/python/langchain/agents),
[ChatOllama integration](https://docs.langchain.com/oss/python/integrations/chat/ollama),
and [Ollama tool calling](https://docs.ollama.com/capabilities/tool-calling).

Verification exercised LangChain and the native Ollama SDK with explicit model/HTTP
test fixtures, including a complete native GPU reach/return, physical failure feedback,
Stop, validation, capability filtering, and call limits. The exact Go2 training
prompt also ran against a live local Ollama server with `qwen3:1.7b`: the model
discovered tools and selected `start_training`, and learning continued after its
turn finished. This verifies that workflow; arbitrary language-task reliability
depends on the chosen model and measured tool outcomes.
The expanded catalog also passed a live read-only Ollama discovery/list flow;
the native world/camera workflow uses explicit model fixtures and actual CUDA
physics/sensors. Its short training checks do not establish new learned skills.

If the run reports an Ollama connection error, check that the server is running,
its URL is correct, and `ollama list` includes the exact configured tag. A model
without tool support cannot operate the harness. Inference timeouts remain visible.

## Drive Workshop from another agent (MCP)

Workshop's agent tools are also an MCP server, so an outside agent such as Claude Code can
build scenes, spawn robots and start training through the same validated contracts the
built-in agent uses. Every tool except `discover_tools` and `ask_user` is listed with its
schema and rules. Calls run one at a time, training pictures and camera captures come back
as images, and an error result reports the same reason the built-in agent would see and
changes nothing.
Training requires a trainable robot. Use CUDA for policy training or CPU for
workflow checks of up to 20 iterations and 64 environments. Scene generation
requires Blender and its sandbox. [Blender setup](blender-environments.md#setup)

### From the running editor

Open **Model** in the Agent panel and turn on *Let another agent drive this project over
MCP*. The editor then serves the scene you are watching over HTTP on this computer only
(127.0.0.1, on a free port it remembers) and shows the line that registers it in Claude
Code, with a Copy button:

```bash
claude mcp add --transport http workshop http://127.0.0.1:PORT/mcp
```

Register it once: the switch and the port are remembered, so the editor listens again at
its next launch. The Agent panel shows the connected agent’s name, tool calls and
relayed messages. Between calls, you can press **Play** or **Pause** in the editor.
The agent can use `set_playback` to operate the same control. Playback continues across
chat turns until someone pauses it. The project marks scene edits for saving as usual.
One MCP client holds the scene at a time. It releases its run when it finishes a turn,
disconnects or makes no call for two minutes. Turning off sharing closes the port.

Scenes are built in a live Blender scene that stays open for the agent's run:
`edit_blender_scene` runs a small piece of Blender Python against it in seconds, and
`build_blender_scene` replays the edits through ordinary generation, so the agent can
measure and correct dozens of times instead of waiting minutes per round. An agent that goes quiet and comes back keeps its live scene.
See [the live Blender scene](blender-environments.md#the-live-blender-scene).

The shortest path is to pick **Claude Code** or **Codex** as the provider in Model setup.
Workshop checks that the command is installed, and Send in the Agent panel then opens that
agent in a terminal beside the scene with your message as its first prompt, this project
served to it over MCP for that run only, and its notes written to the project's
`.workshop/agent/` folder as `CLAUDE.md` and `AGENTS.md`: what the project is, the scene at
that moment, what this computer can do, and the method the built-in agent follows, in the
same words. The same method is the MCP server's instructions, so an agent registered by hand
gets it too. The agent runs on its own plan, signed in on your computer; Workshop never sees
that login.

When you open Claude Code from Workshop, your terminal prompts and final replies
appear in the project chat automatically. Other MCP clients can relay messages with
`tell_user`. For a follow-up, a Workshop-launched terminal can read
`.workshop/agent/recent-conversation.json`, which the editor refreshes after each
finished turn. The saved transcript in `.workshop/conversation.json` keeps the
original wording. Expand **Thinking** on a reply to inspect its recorded trace.

### Headless, over stdio

Serve a project without the editor (a missing folder is created):

```bash
PYTHONPATH=backend .venv/bin/python -m workshop.agents.mcp_server --project ~/workshop-projects/demo --device cpu
```

Register it in Claude Code once, with absolute paths:

```bash
claude mcp add workshop --env PYTHONPATH=/path/to/workshop/backend -- /path/to/workshop/.venv/bin/python -m workshop.agents.mcp_server --project /path/to/workshop-projects/demo --device cpu
```

The connected agent shows up in the project as a run of stages. When it disconnects, the
scene is saved to the project and the run is added to the project's conversation, so
opening the project in the editor shows what it built and how its run ended. The agent's
own replies stay in its client: MCP never sends them to Workshop.

## Run the reference workflow

Choose **Reference check** in Agent, keep the hip target at `0.080 rad`, and
choose **Reference check** from the Activity window, then click **Send**. This local scripted baseline needs no Ollama server or model.
It uses LangGraph to inspect, settle for two simulation seconds, reach, return,
and verify through the same environment. It captures the held starting target
and requires measured error ≤0.030 rad and speed ≤0.1 rad/s for both movements.
Actual GPU runs passed with four world contacts. This provides a comparison for
model-selected operations without changing the physics or action implementation.
