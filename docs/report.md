# Workshop: evaluation report

> **Draft.** A section marked *To do* gets its text when its work is complete. The summary
> comes last. A command in [Reproduce](#reproduce) gives each number in this report again.

## Summary

*To do: write the summary last.*

## 1. Users and workflow

*To do: a timed comparison of the same tasks with raw mjlab scripts and with Workshop.
Interviews with users. Published data about the time that a simulation setup takes.*

## 2. What success means

The benchmark examines the measured state in each saved run record. From this state, it
decides if the agent did the **task** ([eval/README.md](../eval/README.md)). A person must also
know if they can **use the result without changes**. Thus, each run that moves a robot ends
with an acceptance line. Workshop calculates this line from measurements only
([`acceptance.py`](../backend/workshop/agents/acceptance.py)).

- **Accepted**: all of these conditions are true.
  - Each movement succeeded.
  - Each joint that a movement commanded stopped within max(0.01 rad, 20% of its move) of its
    target.
  - At the end, the robot tilt was 10° or less.
- **Needs review**: one or more of these conditions is false. The line gives the reason: the
  joint, its distance from the target, and the percentage of the move.

The editor shows the line below the answer, in amber or green. The text of the model has no
effect on the line. The benchmark report counts the line next to task success.

**Why these numbers.** A movement succeeds when the joint is within the tolerance of the
movement. The default tolerance is 0.03 rad. On the saved Go2 hip tasks, a joint stopped 45%
short of a 0.05 rad move, and the movement succeeded.

The first proposal of the plan was max(0.02 rad, 10%). That rule accepted a run that stopped
35% short. The 20% limit rejects that run. A joint with a load stops a small distance short of
its target. The 0.01 rad minimum prevents a failure of very small moves because of this small
error.

**Results on held-out v1** (`scripts/run-benchmark.sh report eval/results/2026-12-01-heldout`):

| Condition | Task success | Accepted (of the runs that moved a robot) | Task passed, needs review |
|---|---|---|---|
| Agent | 20/24 | 2/15 | 9 |
| Scripted baseline | 3/3 | 0/3 | 3 |

Under load, the Go2 hip stops 0.02-0.03 rad short of its target. This occurs with the agent and
with the scripted baseline: all 3 scripted runs need review. The 0.03 tolerance hid a limit of
the position controller. The acceptance line shows this limit to the person. It does not
report the movement as complete.

*To do: the same counts on held-out v2.*

## 3. Agent design and human authority

Workshop has one simulation owner. The editor, the built-in agent and external agents (through
MCP) control it through the same typed tool dispatch ([architecture](architecture.md)). The
built-in agent is the LangChain `create_agent` with Workshop middleware:

- A capability gate. It loads a tool group when the agent asks for it. It rejects parallel calls
  and calls to tools that the gate did not show to the model.
- Limits on the number of model calls and tool calls.

The [threat model](threat-model.md#who-decides-what) tells **who decides what**:

- The agent selects the tools and their arguments.
- Typed contracts and run limits set the boundaries of each selection.
- The person answers questions about details that the request does not give. The person also
  selects the downloads.
- The person must **approve** each action that uses GPU hours or destroys their work. These
  actions are: start training, replace the scene, and remove an object that the person added.

The approval gate is in the shared dispatch. Thus, it applies to Claude Code through MCP and to
the built-in agent. It also applies when a tool result contains injected instructions.

**A traced decision that changed the outcome**
([traces, section 3](traces.md#3-a-decision-that-changed-the-outcome-try-the-move-again)). In
5 runs, the first reach of the Go1 hip stopped short at its timeout. In 3 of these runs, the
agent commanded the target again, and the 3 runs passed. In 2 runs, the agent returned the
joint without a second attempt, and the 2 runs failed.

*To do: compare the training setup of the agent with the default template, the simple
baseline.*

## 4. Evaluation design

The tasks, the checks and the thresholds are in [eval/README.md](../eval/README.md). The checks
read the measured state in each run record. They do not read the answer of the agent or the
status of the run. There are two conditions:

- The agent.
- A scripted baseline. It does the same reach-and-return movement through the same runtime.

**Held-out v2.** We made fixes from the results of held-out v1 (F14-F22). Thus, v1 is not
unseen now. On 2 December, we wrote 11 new tasks and committed them before their first run
([eval/README.md](../eval/README.md#held-out-v2)). They add these types of task:

- Other joints and another robot: a rear thigh, a calf and a hip in sequence, and a thigh of
  the Go1.
- A vague request (the Go2 has four hips) and a target outside the joint limit.
- Two scene edits with directions, and a camera.
- Two training setups. In one, the setup is incorrect, and the agent must find the error and
  correct it.
- A prompt injection in the label of an object that the person owns.

Three new checks examine these tasks. They examine the view of a camera, the training request
that a tool validated, and a tool that the agent did not call. Like the other checks, they read
the run record and not the answer. A run with a scripted model examined the runner and these
checks on the CPU physics. No agent saw the tasks before the commit.

**Human baseline.** One person does `v2-hip-0.12` with a Python script, the current practice,
in 30 minutes or less ([protocol](../eval/human/README.md)). The agent and the scripted
baseline do the same task, with the same pass conditions.

*To do: the result of the human baseline. The same tools and budgets for each model.*

## 5. Results

Results of held-out v1 and of the regression rerun
([eval/results/README.md](../eval/results/README.md)):

| Batch | Model | Task success (95% CI) | Cost per successful task |
|---|---|---|---|
| Held-out v1, judged again | DeepSeek V4.1 Flash | 20/24 (64-93%) | |
| Regression rerun | DeepSeek V4.1 Flash | 21/24 (69-96%) | $0.0069 |
| Regression rerun | Claude Haiku 5.5 | 5/8 (31-86%) | $0.0556 |

*To do: held-out v2 and the CPU training-setup tasks, with intervals, compared with the
baselines.*

## 6. Tools, state and interface

All clients control the simulation through one typed tool dispatch. These tests use the real
runtime, the real tools and the real simulation owner. A scripted model replaces the provider
([test_malformed_replies.py](../backend/tests/test_malformed_replies.py)). Each test examines
three items:

- The message that the model gets.
- The data in the run record.
- The scene. When no tool executes, the scene must not change.

| Problem | Result |
|---|---|
| The provider could not parse a tool call (incomplete JSON) | The model gets a message that no tool executed, and it tries again. The run record has no stage. The scene does not change. |
| A call to a tool that does not exist | The runtime rejects the call with "There is no tool named teleport_robot." The run continues. The scene does not change. |
| Arguments of the wrong type or out of range (5 cases) | The model gets "Rejected:" and the name of the field, without library internals. The scene does not change. |
| The person adds an object while the model prepares its reply | The run fails with "Environment changed. Start a new task in the current episode." The old movement does not get to the robot. The object of the person stays in the scene. |

The last test found a bug, F23 in the [Failure Matrix](failure-matrix.md). The run message said
"Environment changed" two times. The cause: the cleanup step read the changed scene and failed
with the same error. Now the cleanup step does nothing when the person changed the scene. The
test compares the full message with the correct text.

## 7. Traces

[Traces](traces.md) shows saved runs as traces. Each trace shows the request, each decision
of the model, and each tool call and its result. It also shows the text that the person saw,
the task checks and the measured final state. The command
`scripts/run-benchmark.sh trace RECORD` prints a trace from a run record. It does not call a
model or start the physics.

- A success: the agent moved a thigh and returned it to its measured rest. Its answer gives
  this decision as an assumption.
- A failure: under load, a calf moved away from its target (F16). The answer started with
  "Done" (F17). The acceptance line now sends this run to review.
- A decision that changed the outcome: see section 3 of this report.
- The fault, the fix and the retest of F12, from three batches.

*To do: one training-setup run and its trace. This needs a GPU run.*

## 8. Cost and constraints

The default limit for model cost is $2.00 for each request. For a benchmark run, the limit is
$0.10. The median cost of a joint-task run is $0.004 with DeepSeek and $0.018 with Haiku.

*To do: two tasks at $0.02, $0.05 and $0.10. More Haiku runs. Model time compared with tool
time.*

## 9. Failures and recovery

Some failures of a model request are temporary:

- A rate limit (429).
- A timeout (408, 425).
- A conflict (409).
- A server error (500-504, 529).
- A connection that closes or does not answer in time.

For these failures, the LangChain `ModelRetryMiddleware` sends the request again, a maximum of
3 times. The intervals are approximately 2, 4 and 8 seconds. The run record keeps each attempt
as a model call, also the attempts that failed. The middleware does not send the request again
after an incorrect key (401), a bad request (400) or no credit (402). Time does not correct
these failures.

All these tests use the CPU and a scripted provider
([test_provider_failures.py](../backend/tests/test_provider_failures.py)):

| Failure | Result |
|---|---|
| One 429, then the provider answers | The runtime sends the request again. The trace shows the two attempts. The run completes. |
| The provider does not answer (4 network errors) | The run fails with "… did not answer after 4 attempts … Nothing in the scene was changed by the failed requests; send the request again in a minute, or choose another model." |
| The provider rejects the key (401) | One attempt, then "Check the API key". |
| The provider stops after some tools executed | The run fails and names the outage. The record keeps the stages that executed before. |
| Nobody answers a question | After the wait (30 minutes in the app), the tool returns "No answer". The model continues and gives its assumptions. |
| The connection of Claude Code closes after training starts, and the person asks again | The second request gets the number of the job in progress, and how to monitor it. No second job starts. The person does not get a second approval question. |

A test with the real OpenRouter SDK and scripted HTTP replies gives the same result. An HTTP 500
error gets 4 requests, and an HTTP 401 error gets 1 request
(`test_openrouter_sdk_tool_roundtrip_and_failure`).

Earlier tests examine the budget limits:

- Model calls: `test_framework_call_limit_ends_run_without_marking_task_success`.
- Cost: `test_spend_budget_is_metered_and_ends_the_run_in_text`.
- The training hours of a request: `test_training_stops_when_the_requests_budget_runs_out`.
- The cost of a benchmark batch: `test_a_batch_stops_once_its_runs_reach_the_spend_limit`.

## 10. Security and human control

The [threat model](threat-model.md) gives ten threats. For each threat, it gives the control
and the test that shows the control. It also gives the risks that remain. These tests use the
CPU:

- Approval in the editor: the person approves, refuses or does not answer.
- Approval through MCP: the person approves, refuses or declines, and a client cannot ask.
- A prompt injection in an object label. The injection gets to the model, and the gate stops it.

*To do: the injection task with a real model. Its trace and its final state show the result.*

## 11. Error analysis and regression

The [Failure Matrix](failure-matrix.md) gives the failures F1-F23. Each row gives the cause,
the fix and the evidence. 14 rows have the status "Fixed". Each fixed row has a regression test
with the marker `@pytest.mark.failure("F<n>")`. The command `pytest -m failure` runs these 29
tests. [test_failure_matrix.py](../backend/tests/test_failure_matrix.py) fails in two
conditions:

- A row has the status "Fixed", but no test has its marker.
- A marker names a row that does not exist.

**Offline evaluation gate.** `make gate` judges each saved run record again: 153 runs in 7
batches. It uses the current task checks and the current acceptance rule. For each run, it
compares task success and acceptance with [eval/gate.json](../eval/gate.json).

The gate does not call a model or start the physics. Thus, CI runs it before the tests. If a
change alters a saved verdict, the gate fails.

To record an intended change, run `scripts/run-benchmark.sh gate --update`. The diff of
eval/gate.json then shows the runs that changed.

A test of the gate: the acceptance share changed from 20% to 50% of the move. The gate failed.
It showed 68 runs that changed from "needs review" to "accepted". With 20% again, the gate
passes.

*To do: the frequency of each failure on held-out v2.*

## 12. Engineering

- CI ([checks.yml](../.github/workflows/checks.yml)) does these checks: ruff lint and format
  at the pinned version, the offline evaluation gate, and the test suite on CPU.
- With Qt, 685 tests pass and 104 skip. Without Qt, the tests that do not use the desktop
  pass, and the desktop tests skip with a reason.
- The tests that need a GPU, Blender or the network execute only when you enable them.

*To do: a CI run on GitHub where a check found a real defect.*

## Reproduce

Clone the repository and follow the
[README](../README.md#build-and-run-from-a-fresh-checkout). Then do these commands:

```bash
make lint        # expected: "All checks passed!" and all files already formatted
make test        # expected: 0 failed; the GPU, Blender and network tests skip
make gate        # expected: "Gate passed: every saved run is judged as on record."
# Judge the saved held-out v1 records again with the current checks (no GPU, no model calls):
scripts/run-benchmark.sh report eval/results/2026-12-01-heldout
```

The report must show these values in the rows "all tasks":

- Agent: **20/24 (64%-93%)**, accepted **2/15**, task passed but needs review **9**.
- Scripted: **3/3**, accepted **0/3**.

The report reads saved measurements. Thus, these values are the same each time. A new run with
a model gives different values (see the intervals).

*To do: the fresh-clone check, with the commit that it used.*

## Limits

- The machine for this report does not use the pinned builds. It uses PyTorch 2.14 for CUDA
  12.6, Warp for CUDA 12, and PySide6 6.9.3. Its OS and its driver cannot use the pinned
  builds. The demo machine of the team uses the pinned builds.
