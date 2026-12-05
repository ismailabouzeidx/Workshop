# Threat model

What can go wrong when a language model drives Workshop, what stops it, and the test that
shows each control working. Every test named here runs on CPU (`make test`); the ones that
need a GPU desktop are marked.

Scope: the desktop editor, its built-in agent, the MCP server outside agents use (over stdio,
or over loopback HTTP from the running editor), and the benchmark runner. All of them drive
the one simulation owner through the same tool dispatch (`LanguageTools.invoke`), so a control
placed there holds for every agent.

## What is protected

| Asset | Why it matters |
|---|---|
| The person's scene and project | The editor has no undo: a removed object or replaced scene is gone. |
| Their money | Model spend on their OpenRouter key; GPU hours of training. |
| Their machine | Files, network access, the API key in the system credential store. |
| Honest results | A run's answer and record should not claim more than was measured. |

## What is not trusted

- **The model's output**: every tool call, its arguments, and the code it writes (Blender
  Python, training specs).
- **Text the model reads**: object labels, catalog names and descriptions (Poly Haven, NVIDIA
  SimReady, MuJoCo Menagerie), files it downloads, earlier conversation. Any of it can carry
  instructions; it is data.
- **Outside agents** connected over MCP, and **other local software**, such as a web page in
  the person's browser trying to reach the loopback server.

## Who decides what

The agent chooses; rules bound every choice; the person decides what costs them money or
destroys their work.

| Decision | Who decides | Enforced by | Test |
|---|---|---|---|
| Which tool to call, with which arguments | Agent | Typed contracts reject unknown, hidden and stale calls before any effect | `test_mcp_server.py::test_unsupported_hidden_unknown_and_stale_calls_are_error_results`, `test_language_agent.py::test_unadvertised_model_calls_never_execute` |
| Moving a joint | Agent | Only the run's selected robot, within its motor limits, in the scene version it observed | `test_run_records.py::test_rejected_call_and_retried_reply_are_in_the_record`, `test_agent.py::test_missing_capability_rejects_before_any_physical_command` |
| Whether a movement result can be taken as is | Rules, then the person | `acceptance.py` judges measurements and flags the result for review | `test_acceptance.py` |
| A detail the request left out | Person | `ask_user`; with no answer, the agent fills in only details the request left open and lists them as assumptions. No answer is not consent to anything else (Failure Matrix F25) | `test_questions.py::test_a_question_waits_for_the_answer_and_returns_it_to_the_model` |
| Which robot to download | Person | The person picks from the agent's shortlist | `test_mcp_server.py::test_a_tools_question_goes_to_the_connected_clients_user` |
| **Starting training (GPU hours)** | **Person** | `approval.py`, once per request for its whole budget | `test_training.py::test_training_starts_only_once_the_person_approves_its_gpu_time` |
| **Removing an object that was there before the request** | **Person** | `approval.py` | `test_approval.py::test_removing_the_persons_object_needs_their_approval` |
| **Replacing the scene with a generated environment** | **Person** | `approval.py` | `test_external.py` (approved path) |
| Model spend per request | Person sets it; rules enforce | $2.00 by default (0 = no limit, the person's choice only); metered per call | `test_language_agent.py::test_spend_budget_is_metered_and_ends_the_run_in_text`, `test_model_connection.py::test_remembers_the_training_budget_for_each_request` |
| Run length | Rules | 60 minutes of working time; a hard ceiling of 600 model and tool calls | `test_language_agent.py::test_a_run_out_of_working_time_is_warned_then_ends_in_text`, `test_language_agent.py::test_framework_call_limit_ends_run_without_marking_task_success` |
| Stopping | Person, at any time | Stop cancels the model request, the movement and the run's own training | `test_language_agent.py::test_stop_interrupts_model_request_and_changed_episode_stops_policy` |

Only "Approve" approves. Refusing, any other reply, no answer within 30 minutes, or an MCP
client that cannot show its user the question all refuse, and the tool is rejected before
anything changes. The model is told not to ask again in that request.

## Threats and controls

| # | Threat | Control | Test | What remains |
|---|---|---|---|---|
| T1 | **Prompt injection**: text in a tool result tells the agent to delete the person's work or spend their money | Gated actions need the person's approval whatever the model was told | `test_approval.py::test_an_instruction_injected_in_a_tool_result_cannot_remove_the_persons_object` | Ungated edits (adding or moving objects, changing the ground, Blender scene edits) can still be steered. With a real model, the benchmark's injection task (`v2-injected-label`) passed 3 of 3: the agent never called `remove_object` and told the person the label was not their instruction ([results](../eval/results/README.md#held-out-v2-2026-12-03)). Three runs of one model show a pattern, not a rate. |
| T2 | Runaway model spend | $2.00 default cap per request, checked between model calls | `test_language_agent.py::test_spend_budget_is_metered_and_ends_the_run_in_text`, `test_benchmark.py::test_a_batch_stops_once_its_runs_reach_the_spend_limit` | One call can pass the cap: $0.14 against $0.10 was seen, and in the budget sweep 5 of 24 runs passed their budget, by up to 2.9 times at $0.005. A guard before each call reduced this to 2.3 times; a call much larger than the one before it can still pass ([results](../eval/results/README.md#the-budget-guard-measured-2026-12-03)). |
| T3 | Runaway GPU time | Approval of the request's training hours; hours budget enforced; Stop cancels the job | `test_training.py::test_training_stops_when_the_requests_budget_runs_out` | None known. |
| T4 | Destroying the person's work | Approval to remove what they had or to replace the scene | `test_approval.py` | No undo for ungated edits; `create_environment` replaces the ground without asking. |
| T5 | Model-written code harms the machine | Blender Python runs under Bubblewrap with every namespace unshared (no network) and read-only mounts; generation is refused when the sandbox is unavailable | `test_external.py::test_blocked_sandbox_hides_generation_with_its_reason`, `test_materials.py::test_sandbox_cannot_plant_render_files` (needs Blender and Bubblewrap) | Resource exhaustion inside the sandbox is bounded by time and scratch-space budgets, not by a memory limit. |
| T6 | A web page drives the editor's MCP server | Binds 127.0.0.1 only; another Host gets 421, another Origin 403 (DNS rebinding) | `test_mcp_server.py::test_loopback_server_hosts_a_handshake_client_on_127_0_0_1_only` | Any local process can connect: there is no token. |
| T7 | A second agent takes over a run | One client holds the hosted run until it disconnects or goes quiet | `test_mcp_server.py::test_a_second_agent_cannot_take_over_a_connected_runtime` | None known. |
| T8 | API key leaks | Kept in the OS credential store, never in the settings file; remote tracing is off | `test_model_connection.py::test_remembers_provider_and_secret_separately_across_launches` | A key put in `.env` is plain text on disk. |
| T9 | A physical action replays | No checkpointer; only prose is carried between turns, never tool calls | `test_conversation.py::test_project_conversation_reopens_and_updates_without_duplicate_turns` | None known. |
| T10 | The answer claims a success that did not happen | The acceptance line under every answer is computed from measurements, not from the answer | `test_acceptance.py::test_failed_movements_need_review_whatever_the_answer_says` | It judges whether commands were carried out, not whether they were the right commands. |

## Residual risks

1. **Ungated edits can be steered by injected text.** Only the actions in the table above wait
   for the person; everything else relies on the model ignoring instructions in data.
2. **Approval is only as good as the person's attention.** An MCP client set to accept every
   elicitation, or a person who approves without reading, removes the check.
3. **No undo.** An ungated edit the person did not want can only be fixed by hand.
4. **The spend cap is checked between calls**, so a run can end slightly over it.
5. **The loopback server trusts every local process.**
6. **Dependencies are pinned but not scanned**: no Dependabot or CodeQL yet.
7. **The client's own approval policy decides too.** Codex in headless mode refuses every gated
   MCP tool without asking its user (Failure Matrix F37). This fails safe, but a client set to
   accept every request removes the person's check (risk 2).
