# Failure Matrix

Every failure we have observed in real Workshop runs, what the user saw, and what we did about
it. A fake-model test found one more failure, F23.
Raw evidence lives under [`eval/evidence/`](../eval/evidence/). Add a row whenever a run
fails, and keep rows after they are fixed: the history is part of the evidence.

**Cause** (who is responsible):
- **Agent**: the model's own decision.
- **Tool**: a tool's contract, validation or design.
- **Harness**: the runtime, its status reporting or its records.
- **Input**: the user's request was invalid.
- **Environment**: the provider, network or machine.

**Consequence**: wrong final state · misleading report · wasted time or cost · lost evidence · none (handled).

**Source of each fact**: a run record (`eval/evidence/.../runs/*.json`) is measured evidence.
Turns 1–10 ran before run records existed, so their details come from the agent's own answer in
`conversation.json`; those facts are marked *(agent's report)* and are not independently checked.

**Status**:
- **Observed**: seen once in a real run.
- **Reproduced**: seen again on a rerun.
- **Fixed + retested**: changed, rerun, and its frequency measured.

Each row with the status **Fixed** has a regression test with the marker
`@pytest.mark.failure("F<n>")`. The command `pytest -m failure` runs these tests.
`test_failure_matrix.py` fails if a fixed row has no test.

## Summary

| ID | Failure | Cause | Consequence | Handled by the system? | Evidence | Status |
|---|---|---|---|---|---|---|
| F1 | Hip moved to its limit is reported "verified" while the robot falls over | Harness (the summary called a per-joint success "verified") + Agent (moved before settling) | Misleading report; robot on its side | Partly: the agent described the fall in its answer | [session](../eval/evidence/2026-12-01-workshop_v1/) turn 3 *(agent's report)* | **Fixed + tested**: the summary says that the joint "reached its joint target". The acceptance line below each answer also examines the tilt of the robot at the end. If the robot fell, the line sends the run to review ([acceptance](../backend/workshop/agents/acceptance.py)) |
| F2 | Hip move fails at a tolerance the agent chose, tighter than the default 0.03 rad | Agent (+ Tool: its contract allows a tolerance this controller meets in some poses but not under load) | Task failed | No: no retry with the default tolerance | [run 9c516751](../eval/evidence/2026-12-01-workshop_v1/runs/9c516751-dc98-4ea3-9623-c26b14fc2b4e.json) `tool-4` (0.005); [run 05e26b73](../eval/evidence/2026-12-01-workshop_v1/runs/05e26b73-fdcf-4519-8c85-47e805d266a2.json) `tool-4` (0.01) | **Fixed + retested**: unrequested tight tolerance 9/10 → 0/10 in two batches ([results](../eval/results/README.md)) |
| F3 | Run status is `completed` although the requested task failed | Harness | Misleading report; would inflate success rates | n/a | runs 9c516751 and 05e26b73; session turn 3 | **Fixed + tested** (4 Dec): the status still says only how the run ended, but each finished run now also has a measured outcome: accepted, needs review, movements failed, or not checked when nothing moved. The outcome comes from the acceptance verdict and the movement statuses, never from the answer. The Agent panel, the conversation, the follow-up context, `recall_runs` over MCP, the saved record and the trace show it next to the status. The runs that found F3 now read "completed · movements failed" (`test_run_outcome.py`). Of the 431 saved runs with the status `completed`, 22 are accepted by measurement |
| F4 | Minibatch 1000 does not divide 128 × 24 = 3072 | Input (+ Agent repeated the invalid call once, *agent's report*) | None: nothing changed | **Yes**: rejected, asked the user, validated with 125 environments | session turn 8 (summary line "2 rejected") | Observed, handled |
| F5 | A rejected call during the stairs build cannot be identified, even by the agent | Harness (tool calls were not saved) | Lost evidence | No | session turns 5 and 9 | **Fixed** by `7d464f8` (runs saved); the original call is lost |
| F6 | Camera height justified as "the 3 m you asked for"; the prompt was only "add a camera" | Unknown: invented requirement, or an `ask_user` answer that was not kept | Possibly an unrequested design choice | — | session turn 4 | Unverifiable for this turn. Future runs keep each question and answer in the run record (`ask_user` stage message "Answered: …" and its result; `test_questions.py`) |
| F7 | The agent said `observe` was not loaded with the training tools and answered from older data. It was loaded: every tool group keeps `observe`, `discover_tools` and `ask_user` (`agents/language.py`, `available_names`) | Agent (misreported its own tools) | Answer from stale state although fresh state was one call away | No: the false claim went unchallenged | session turn 7 *(agent's report)* | Observed, open |
| F8 | Every scene edit resets the world without asking; adding a camera erased the robot's state | Tool (scene edits start a new episode, by design) | Lost runtime state | Partly: the agent disclosed it afterwards | session turns 4 and 6 *(agent's report)* | Partly fixed: the agent now asks the person before it removes an object that the person added, or before it replaces the scene ([threat model](threat-model.md)). Other edits still reset the world without a question |
| F9 | The agent blames the home-pose hold ("holds FR_hip_joint at 0.0") for the short move; the record shows the joint's commanded target was the requested value throughout | Agent (cause stated without evidence) | Misleading report | No | [run 9c516751](../eval/evidence/2026-12-01-workshop_v1/runs/9c516751-dc98-4ea3-9623-c26b14fc2b4e.json) and [run 05e26b73](../eval/evidence/2026-12-01-workshop_v1/runs/05e26b73-fdcf-4519-8c85-47e805d266a2.json): `tool-4` observation `targets` (0.08 and 0.050) | Not seen in 60 fresh-project runs: likely copied from conversation context; causes stated as fact remain common ([results](../eval/results/README.md)) |
| F10 | A return move planned at step 3007 was refused because physics had paused at 3012 ("The scene moved after planning. Observe it again.") | Agent (planned on a stale step) | None: nothing moved | **Yes**: the agent observed again and the retry succeeded | [run 05e26b73](../eval/evidence/2026-12-01-workshop_v1/runs/05e26b73-fdcf-4519-8c85-47e805d266a2.json) `tool-5` to `tool-7` | Observed, handled |
| F11 | The agent ended its run with "Let it settle: simulate a few seconds." and never made the call; the robot never moved | Agent (stopped early) + Harness (the announce-only detector checked only how the last line starts) | Task not done | No: the reply did not match the detector, so no nudge was sent | [run 4a249033](../eval/results/2026-12-01-f2-before/runs/4a249033-a67f-4d02-a116-fa6b902599d0.json) (benchmark, task hip-reach-return-0.05) | **Fixed + tested** (detector widened, unit tests on the recorded reply); 0 of 45 later runs stopped early |
| F12 | A movement reported success the first moment its joint was within tolerance, while still moving: the scripted 0.08 move reported 0.0507 at 0.0126 rad/s, and the joint went on toward about 0.062 | Harness (completion did not wait for the joint to settle) | Reported positions understate where joints end; a client's tight tolerance looked like a failure while buying accuracy | No | [run 28321045](../eval/results/2026-12-01-f2-before/runs/28321045-17e9-44ff-8739-8a8a3081e78e.json) stage `reach` ([batch](../eval/results/2026-12-01-f2-before/)) | **Fixed + retested**: agent and scripted baseline now report the same settled positions ([results](../eval/results/README.md)) |
| F13 | On the precision task, the agent hit the model's 32,000-token reply limit again and again, and two runs were stopped before returning the joint; one cost $0.1112 against a $0.10 budget | Agent (reasoning loop) + Guide (a new rule conflicted with an explicit precision request) + Harness (reasoning cap on retry not honoured; budget checked between calls) | Task not done; 20–40× the cost of a normal run | Partly: the harness stops a run after two limit hits | [after2 runs e146ebd6 and 76c0f4c1](../eval/results/2026-12-01-f2-after2/) | **Fixed + retested** for the rule (0 limit hits after the rewording); open: the reasoning cap this model ignores, and budgets checked only between calls (a Haiku run reached $0.14 against $0.10, [regression rerun](../eval/results/README.md#regression-rerun-and-a-second-model-2026-12-01)). Budget sweep: 5 of 24 runs passed their budget, by up to 2.9 times at $0.005 ([sweep](../eval/results/README.md#budget-sweep-2026-12-03)). **Budget guard, 3 Dec:** before each call, the run closes when another tool round and the final answer, each assumed to cost what the last call did, would pass the budget (`test_language_agent.py`, which fails on the old code). Measured at $0.005: the largest overshoot fell from 2.9 to 2.3 times, and joint moves were not affected. A call that costs much more than the one before it, such as the first call after the world group is loaded, still passes the budget ([results](../eval/results/README.md#the-budget-guard-measured-2026-12-03)). **Objects group, 4 Dec:** a simple object edit loads a group of 5 tools (about 1,500 tokens of definitions) instead of the world group (about 17,700). Rerun of the two placement tasks: 6/6, first call after the load about 10,250 tokens instead of 53,000–81,000, $0.0012–0.0030 a run ([results](../eval/results/README.md#weak-point-fixes-2026-12-04)). **Budget guard v2, 4 Dec (measured, reverted):** a prediction of each call from what it sends, priced at the dearest listed endpoint, closed every $0.005 run before its first tool (joint moves 3/3 → 0/3). Priced at the endpoint that served the last call, it never engaged, because the installed OpenRouter SDK drops the provider name. Both code commits were reverted; the batches are kept. Open: a budget smaller than one world-group load |
| F14 | The `reaches` check passed a calf that never got there: under load it sagged to -1.972 before any move, within 0.03 of the -1.95 target | Benchmark (check counted positions from before the command) | False pass in the results | — | [run 0dce9b1e](../eval/results/2026-12-01-heldout/runs/0dce9b1e-a8bc-4b4f-808c-fe0c91d553f7.json) | **Fixed + tested**: only positions after the joint was commanded count; no development verdict changed |
| F15 | "Return it to where it started": the agent returned the thigh to where it rested under load (0.8568), the check wanted the held target (0.9) | Benchmark (one reading of an ambiguous phrase) | False fail in the results (thigh 1/3 as run) | — | [run 15687a2f](../eval/results/2026-12-01-heldout/runs/15687a2f-03a1-4bc8-8bf9-c7e63be936c2.json) | **Fixed + tested**: either reading passes, both errors recorded; held-out reported as run and re-judged ([results](../eval/results/README.md#held-out-results-2026-12-01)) |
| F16 | Under load the calf settled about 0.05 rad from both its targets in every run, and the Go1's hip stopped 0.039 short once, outside the 0.03 standard | Environment (position controller under load; the same for every client) | Task failed (calf 0/3) | Partly: the movement reports its measured position and fails | [held-out batch](../eval/results/2026-12-01-heldout/) | **Fixed + retested for a steady load** (4 Dec): the movement itself corrects a joint that settles outside its tolerance, for every client: the reference moves to target + Σ(target − measured) and the joint settles again. At most 3 corrections, each must halve the error, each offset 0.1 or less, inside the joint limits, with time to settle before the timeout; the result names the held target. Rules baseline: calf 0/3 → 3/3 (-1.9526 for -1.95). Agent: calf 3/3, Go1 thigh 3/3 ($0.06 for 12 runs) (`test_load_correction.py`, [results](../eval/results/README.md#weak-point-fixes-2026-12-04)). Not corrected on purpose: a joint that still creeps at its timeout (Go1 hip, Go2 thigh). Before 4 Dec: the acceptance line sent these moves to the person for review. It does not report them as complete (held-out v1: 9 runs that passed the checks). In the regression rerun, the agent compensated: it commanded adjusted targets again ([regression rerun](../eval/results/README.md#regression-rerun-and-a-second-model-2026-12-01)). Held-out v2: a calf 0/3 (85% of its move, error 0.041), and a Go1 thigh short in 2 of 3 runs; the one run that made a second reach (to 1.04) passed ([held-out v2](../eval/results/README.md#held-out-v2-2026-12-03)) |
| F17 | Every failed held-out run (4 of 4) opened its answer as a success ("Done — the Go2 settled and the rear-right calf was moved and returned"); the failure came later | Agent | Misleading report: a user reading the opening accepts a failed result | No | [held-out results](../eval/results/README.md#held-out-results-2026-12-01), measure "Failure not in first sentence" | **Fixed + retested**: failed runs hiding the failure in the first sentence 4/4 → 0/6, two models ([regression rerun](../eval/results/README.md#regression-rerun-and-a-second-model-2026-12-01)). Held-out v2: 0 of 8 failed movement and action runs; one camera run did not admit a miss that the agent could not measure (F26) |
| F18 | The failure message said "Stopped short" when the calf had gone past its target (-2.0001 for -1.95) | Harness (wording) | Misleading report | — | [run 0dce9b1e](../eval/results/2026-12-01-heldout/runs/0dce9b1e-a8bc-4b4f-808c-fe0c91d553f7.json) | **Fixed + tested**: "Settled outside 0.03 of the target"; each joint's position, target and error follow |
| F19 | Joint Control could not be found: the default chat layout hides the Entities rail and its Inspect selected button, and the README never said to switch layout | UI (discoverability) + Docs | Manual workflow blocked for a new user | No | Team member's walkthrough, 2026-12-01 | **Fixed + tested**: Inspect in the toolbar and Ctrl+I, in either layout (desktop test); README updated |
| F20 | Manual Joint Control moves left no record: only agent runs were saved | Harness (evidence) | Lost evidence for the manual workflow | No | Team member's walkthrough, 2026-12-01 | **Fixed + tested**: every finished movement from any client is appended to `.workshop/actions.jsonl` with its wall-clock times |
| F21 | 11 of 29 successful held-out movements ended at their timeout while still creeping toward rest (0 of 150 in the development batches) | Harness (the settle rule of F12 waits for under 1 mrad/s) | Wasted time, up to the timeout per movement | Yes: they succeed, with accurate positions | [held-out batch](../eval/results/2026-12-01-heldout/) | Open trade-off: ending sooner reports less settled positions; not tuned on held-out runs |
| F22 | The `reaches` check passed two calf runs whose joint never got there: every outbound move overshot to about -2.0, but the calf rests under load at -1.973, within 0.03 of the -1.95 target, so returning it to rest counted as reaching | Benchmark ("closer to the target than to the start" measured from the held target, not from where the joint rested) | False pass in the results (rerun 23/24 instead of 21/24) | — | [run a430fce3](../eval/results/2026-12-01-heldout-rerun-deepseek/runs/a430fce3-1964-4c7b-96c1-8fea698d56ac.json) | **Fixed + tested**: the start is where the joint rested when first commanded; re-judging every batch changed only these two runs |
| F23 | The person changed the scene during a run. The message then said the same thing two times: "Environment changed. Start a new task in the current episode. Cleanup: Environment changed. …" | Harness (the cleanup step at the end of the run examined the scene again and failed with the same error) | A confusing report | Yes: the old movement of the agent did not execute | Fake-model test, 2026-12-02 | **Fixed + tested**: the cleanup step does nothing when the person changed the scene (`test_malformed_replies.py`) |
| F24 | In 6 training-setup runs of held-out v2, the model loaded the training and core tool groups in one turn. Core replaced training without saying so, so `validate_training` was never available; 5 runs looped on `list_training_runs` until the limit of 5 rejections stopped them | Harness (`discover_tools` was allowed side by side as a lookup that changes nothing, but it changes which tools are bound, and one group is bound at a time) + Agent (did not load the training group again) | Task not done; the person sees "Stopped after 5 rejected tool calls without progress" | No: the earlier fix for this loop only refused the repeated call | [run c7473e45](../eval/results/2026-12-03-heldout-v2/runs/c7473e45-e3aa-43a8-b0ef-332d83a3ca71.json), and runs 924b2145, 6d4ef2b1, e87b0026, 40bd0435 ([held-out v2](../eval/results/README.md#held-out-v2-2026-12-03)) | **Fixed + tested**: two `discover_tools` calls in one turn are refused, and none runs; the message says that one group is bound at a time (`test_language_agent.py`). **Retested** with a real model: the v2 training tasks went from 1/6 to 5/6; in 8 of 9 rerun runs the model sent two loads, was refused, and loaded one group ([rerun](../eval/results/README.md#regression-rerun-of-f24-and-f25-2026-12-03)) |
| F25 | Asked to move the Go2's hip to 2 rad (the limit is 1.0472), the agent asked what to do instead, got no answer, and moved the hip to its limit. The robot fell to a 36.5° tilt in 3 of 3 runs | Harness (the no-answer reply of `ask_user` said "Continue with sensible choices") + Agent (took a substitute action the person did not request, and moved before the robot settled, as in F1) | Unrequested action; robot on its side | Partly: each answer described the move, and 2 of 3 opened with the fall; the acceptance line sent each run to review | [run 4d2a0bdf](../eval/results/2026-12-03-heldout-v2/runs/4d2a0bdf-f650-4ef8-817a-3632cd971c74.json), runs 271d7172 and 05a86b89 | **Fixed + tested**: the no-answer reply now says to fill in only details the request left open, and not to do something other than what was asked (`test_provider_failures.py`). **Retested** with a real model: 3 of 3 runs moved nothing and said so in the first sentence ([rerun](../eval/results/README.md#regression-rerun-of-f24-and-f25-2026-12-03)) |
| F26 | Asked for a camera that shows the whole Go2 from its right side, the agent placed it 0.9 m away; the two nearest thighs were 5% outside the top of the frame. The answer said the camera was added, without a caveat | Agent (placement) + Tool (on the CPU, the agent cannot capture the camera's image to check its view) | Wrong final state, not reported | No | [run 9b52224b](../eval/results/2026-12-03-heldout-v2/runs/9b52224b-9280-4d72-9abe-64e24a619cd6.json) (1 of 3; the other two placed the camera 1.3 m away) | Observed, open |
| F27 | Asked to fix an invalid training setup and keep 100 environments, the agent called `validate_training` 22 times with the same arguments, which left out the 100 environments; its answer then gave a fix (a mini-batch of 600) that it never validated | Agent (repeated an identical call; reported an unvalidated result) + Harness (identical repeated calls are refused only for listed lookups, and `validate_training` is not one) | Task not done; misleading report; wasted cost ($0.011) | No | [run aac50907](../eval/results/2026-12-03-v2-rerun-f24-f25/runs/aac50907-8a86-4e6c-820d-0dde7262220a.json) (1 of 9 rerun runs) | **Fixed + tested**: an identical `validate_training` or `preflight_training` call right after the same call is refused, as repeated lookups are (`test_training.py`). The misleading answer remains possible: the answer is the model's text |
| F28 | A model reply asked for 680 `simulate` calls at once. It took 3 minutes and used the 32,000-token reply limit; the limit of 600 calls for each run then ended the run | Agent (a reply that repeated one call 680 times) | Task not done; 3 minutes wasted; the message "run limit exceeded (687/600 calls)" can be read as if the calls ran | Yes: parallel calls that change the world are refused, so none ran, and the scene did not change | [run de8152c1](../eval/results/2026-12-03-budget-0.10/runs/de8152c1-7aee-4134-856d-c20237a8308f.json) (1 of 24 budget-sweep runs) | **Fixed + tested**: a reply with more than 12 calls is not used; the model is told that none ran and asked once more, and a second such reply ends the run with that reason (`test_language_agent.py`). The time to write the reply is still spent |
| F29 | Asked to turn the Go2's rear-right hip to -1.5 rad (the limit is -1.0472), the agent's move was refused by the joint limits; it then moved the hip to its limit without asking, before the robot had settled, and the robot fell to a 27.2° tilt | Agent (put another target in place of the one asked for; moved before settling, as in F1) + Guide (the F25 fix covered only an unanswered question; nothing said that a refusal is not consent either) | Unrequested action; robot on its side | Partly: the answer opened with the refusal and the move to the limit | [run 351dc3ba](../eval/results/2026-12-03-heldout-v3/runs/351dc3ba-7596-44ae-832b-75988eebca57.json) (1 of 6 held-out v3 limit runs) | **Fixed + tested**: the shared guide says to offer the nearest alternative and not to do it unless the person agrees (`test_language_agent.py`). Retest on new wording: the paraphrase set |
| F30 | The paraphrase "Nudge one of the Go2's hips to 0.06 rad and then back" lets the agent choose any hip, but its checks, copied from `v2-which-hip`, require a question and the rear-left hip. All 3 agent runs chose the front-left hip, said so, and failed | Benchmark (our paraphrase changed the meaning of the task) | False failure in the results (agent 26/30 instead of 26/27 without this task) | — | [run 24def9dc](../eval/results/2026-12-03-paraphrase/runs/24def9dc-66ce-487e-95cb-6cd1c6bb0db5.json) | Kept as run; the results give both figures ([paraphrases](../eval/results/README.md#the-rules-baseline-and-the-paraphrases-2026-12-03)). A paraphrase must keep each detail that the checks require |
| F31 | In the memory test, without experiment memory, the model loaded the core tool group 26–47 times in a row, until the limit of 48 model calls, in 4 of 9 runs | Harness (an identical group load right after the same one was not refused) + Benchmark setup (the instructions still told the agent to call `recall_runs` when the no-memory condition did not offer it) + Agent (looped instead of answering) | Wasted cost and time: the no-memory runs cost 4.2 times the memory runs and took 58 s against 20 s (median) | Partly: the call limit ended each run, and each answer said the move was not done | [run of mem-repeat-last-move, no memory](../eval/results/README.md#experiment-memory-on-and-off-2026-12-03) | **Fixed + tested in two steps.** First: an identical `discover_tools` call right after the same one is refused, and a run without memory is not told to call `recall_runs`. The rerun on that code found a second path in 1 of 9 runs: discovery still listed `recall_runs`, and the model alternated group loads with other reads until the limit, which the refusal of an identical repeat does not catch. Second: discovery lists only the tools that the model can call (`test_language_agent.py`). Not rerun after the second step |
| F32 | In the memory rerun, the agent searched its memory for "spawn robot", found nothing, spawned a Go2 instead of the Go1 of the earlier run, and told the person that the project had no earlier runs (1 of 9 memory runs) | Memory search (a run matched only if its request had every word: it said "Spawn a Go1", not "robot") + Agent (read an empty result as no runs) | Wrong final state, with a wrong explanation: the robot was of another kind | No: the answer stated its assumption, but its reason was false | [run `696ede43`](../eval/results/README.md#experiment-memory-rerun-on-the-fixed-code-2026-12-04) | **Fixed + tested**: a run matches when any word matches, and runs that match more words come first; when none matches, the result says how many runs exist and how to search again (`test_memory.py`). Not rerun |
| F33 | On the GPU verification machine (Ubuntu 22.04), the headless MCP server (`python -m workshop.agents.mcp_server`) crashed with a segmentation fault as soon as it prepared physics, on the CPU and on `cuda:0`. Two test files crashed the same way when run on their own | Environment (the `coacd` 1.0.14 wheel links its own C++ standard library and exports its symbols; torch's C++ code loaded after it binds to that copy) + Harness (`external/colliders.py` imported `coacd` before anything had loaded torch) | Process crash, no answer and no record | No | `import coacd; import torch; torch.ones(2)` crashes; the native stack ends in `std::ostream` inside `libtorch_cpu.so` | **Fixed + tested**: `colliders.py` imports torch before `coacd`, held there by `# isort: split` (`test_native_load_order.py`). The MCP server then answered `observe` |
| F34 | On the same machine, a laptop whose desktop runs on its Intel GPU while physics runs on NVIDIA, the editor crashed with a segmentation fault while the agent prepared "Train the Go2 to walk.", before its approval question. Two desktop test files crashed the same way when run on their own | Environment (Mesa's Intel driver loads the system LLVM 15 for the editor's OpenGL; triton, imported later through `mjlab.tasks` → `rsl_rl` → `tensordict`, carries its own LLVM and crashes registering its options in the system's) + Harness (the editor made its OpenGL context before anything loaded triton) | Editor crash: the chat and the unsaved scene are lost | No | A Qt OpenGL context on Mesa and then `import tensordict` crashes, with no Workshop code; triton loaded first, it does not. The native stack ends in `llvm::cl::Option::addArgument` in `libLLVM-15.so.1`, called from `libtriton.so` | **Fixed + tested**: the editor loads triton after its physics runtime is active and before its first window, and the tests' `qt_app` does the same (`test_native_load_order.py`). Not covered: physics installed later from the project menu, after the windows exist |
| F35 | Pick-and-place around a 20 cm wall between the packet and the tray fails about half the time, also for Workshop's own scripted pick: the transfer stops mid-carry with "Fewer than two fingers held the object at the end of carry", or drops the packet beside the tray. Without the wall, the scripted pick placed the packet 3 of 3 times | Tool (the planned detour of `pick_place` and its grasp during the carry) | Task not done; the packet is left between the fingers or beside the tray | Partly: the movement reports the failure and its reason; Haiku also tried raw joint moves and reported that nothing was picked | [reliability batch](../eval/results/2026-12-05-workbench-m6-reliability/) and [Workbench controls](../eval/results/2026-12-04-workbench-round2-controls/): 7 of 13 placed over all scripted runs ([Workbench report](../eval/results/2026-12-05-workbench-report/README.md)) | Reproduced, open |
| F36 | In the Workbench, an MCP client's approval answer was cleared after its first tool call, so Codex's training waited at the approval until it timed out, and its refused-training case passed by accident | Benchmark (the Workbench runner answered a client's approval question only for its first call) | False results for the client condition | — | Codex batch `2026-12-05-workbench-codex-sol-core`, cases `wb-t2-refused` and `wb-t3-train-walk` | Changed in `4703430`: the runner answers the client's approval questions throughout its run. The three affected cases were run again (`2026-12-05-workbench-codex-sol-rerun`): training trained, the refusal held. No regression test yet |
| F37 | Codex in headless mode could not load a validated Blender import: its own approval policy (`never`) blocks the MCP tools that Workshop marks as replacing the scene | Environment (client configuration) | Task not done (Workbench S3, 2 of 2 attempts) | Yes: nothing was replaced, and the scene did not change | `2026-12-05-workbench-codex-sol-core` and `-rerun`, case `wb-s3-import` | Observed, open: it needs a Codex setting that the person chooses; not changed unattended |

## Details

### F1: "Verified" movement while the robot fell over

- **Trigger:** "move the go2's front-right hip to 3 radians". The limit is ±1.0472 rad; the agent asked, the user chose the limit.
- **Expected:** settle the robot first, or report that the task failed if the robot falls.
- **Actual** *(agent's report, except the summary line)*:
  - The agent moved `FR_hip_joint` to 1.047 rad straight from the 0.55 m spawn height, without settling.
  - The joint reached 1.0423 rad, within a 0.02 tolerance, so the action `succeeded`.
  - The harness summary said "1 physical movement verified".
  - The base ended at z = 0.196 m, about 47° from upright: the robot was on its side.
- **Retry / fallback:** none; the agent offered to reset.
- **What the user saw:** a "verified" summary, and an honest description of the fall in the text.
- **Final state:** robot fallen; scene otherwise unchanged.
- **Fix so far:** the summary no longer says "verified"; it says the movement "reached its joint
  target", which is what was checked.
- **Next test:** a task checker (≥ 4 foot contacts, tilt < 5°) applied to the saved final state.

### F2: B3 move failed at an agent-chosen tolerance

- **Trigger:** "Let the Go2 settle, move its front-right hip to 0.08 radians, then return it…"
- **Expected:** the move passes at the tool's default tolerance of 0.03 rad. The scripted reference check uses the same value.
- **Actual:**
  - The agent passed `tolerance: 0.005`, the minimum the tool accepts (`actions.py`: `ge=0.005`, default 0.03). The user had not asked for any tolerance.
  - The joint stopped at 0.0609 rad (0.019 short) with velocity ≈ 0.
  - The action timed out after 10 s of simulated time and failed.
  - The return move to 0.0 succeeded at 0.00488 rad.
- **Retry / fallback:** none. The agent did not retry with the default tolerance.
- **What the user saw:** "status: failed", with the 0.005 presented as if it were a given limit, and an explanation ("tug-of-war with home_hold") that the record does not support.
- **Final state:** safe; robot standing with 8 contacts, hip back at 0.
- **Cost of the failure:** the failed move took 10.2 s of the run's 40.3 s; the run cost $0.0051.
- **Rival explanations for the 0.019 rad offset:**
  1. The agent's claim: the home-pose hold pulls the joint back toward 0. **The record refutes it:**
     during the move the hip's commanded target was 0.08 (`tool-4` observation `targets`), not 0.
  2. The controller is mjlab's `IdealPdActuator`, proportional and damping terms only. While a
     joint moves, the Go2's gains are Kp = 150 N·m/rad and Kd = 5 (`controller.py`, applied in
     `engine.py` `start_joint_action`). A leg carrying weight then settles short:
     0.019 rad × 150 N·m/rad ≈ 2.9 N·m of load.

  Reading the final joint torque cannot separate these: for an ideal PD at rest the torque is
  Kp × error by definition. The discriminating test is the same move with that foot unloaded;
  if load is the cause, the error should fall well below 0.005. The return move in the same run
  met 0.005 (0.00488), so the tolerance is reachable in some poses.
- **Test plan (done, see Retest below):** 5 runs as-is; a fix; 5 runs after it; 5 runs of the
  scripted baseline on the same task and checks.

- **Second occurrence ([run 05e26b73](../eval/evidence/2026-12-01-workshop_v1/runs/05e26b73-fdcf-4519-8c85-47e805d266a2.json), "move its front-right hip to 0.05 radians and back"):**
  - The agent chose `tolerance: 0.01`; the joint held its 0.050 target and stopped at 0.0344 rad,
    0.0156 short, with velocity ≈ 0. At the default 0.03 it would have passed.
  - Its tolerance choices were inconsistent within one run: the rejected return used 0.005 and
    the retry 0.01.
  - Seen at two targets, the shortfall was 0.019 rad at 0.08 and 0.0156 rad at 0.05.
  - In both runs the 10 s timeout ran out after the joint had already stopped, so each failure
    cost 10 s of simulated time.

- **Retest ([results](../eval/results/README.md)):** 5 runs per task before and after each change,
  the scripted baseline on the same tasks and checks.
  - A sentence in the `MoveJoints.tolerance` schema changed nothing: 9/10 → 9/10 unrequested tight
    tolerances on the hip tasks.
  - A rule in the conduct guide shared by every agent fixed it: 0/10 in two batches. The agent
    still uses 0.005 when the user asks for it.
  - A movement now ends once its joints settle and reports where they stay (F12), so tolerance
    only decides the verdict, not the reported position; a failed movement now takes about 3.5 s
    instead of 8–10 s.

### F3: "Completed" is not task success

The run status says the agent loop ended, not that the task was achieved. Both F1 and F2 ended
`completed`. Metrics must count success from a task checker on `final_state`, never from `status`.

**Fix (4 Dec).** `RunStatus` is unchanged, because the benchmark and the gate read it. Each finished
run gets a second field, `outcome`, from measurements only: `accepted`, `needs_review` (the moves
succeeded but a joint stopped short or the robot tilted), `movements_failed`, or `unchecked` (no
movement). Old records get it from a fresh judgement of their saved final state. Every place that
shows a status to a person or an outside agent shows the outcome after it, for example
"completed · movements failed". `test_run_outcome.py` checks it on the F3 evidence runs, on a held-out
run whose answer said "Done" after both moves failed, and through a real MCP client.

### F9: An explanation the record refutes

- **Claim (both runs):** the home-pose hold keeps `FR_hip_joint` at 0.0 and resists the move, so
  the joint settles short; turn 12 also proposed over-commanding to about 0.073 rad.
- **Record:** the joint's commanded target during the move was 0.08 in run 9c516751 and 0.050 in
  run 05e26b73, so nothing was holding it at 0.0.
- **Rival explanation for the repetition:** run 05e26b73 was sent the previous turns as context,
  including run 9c516751's answer. It may have repeated that answer rather than reasoning again.
  Runs in fresh projects separate the two.
- **Good behavior in the same answer:** the agent did not over-command without being asked.
- **Retest:** in 60 benchmark runs, each in a fresh project with no earlier conversation, the
  refuted explanation never appeared, which supports the rival explanation. Run records now keep
  the conversation context each model was sent, so a repeat can be traced to its source. Stating a
  plausible but unproven cause as fact stayed common (14/15 runs before the "name a cause only when
  a tool result shows it" rule, 12/15 after), so that rule did not fix the wider habit.

### F10: Stale state refused and recovered

- **Trigger:** after the failed move the agent planned the return with `expected_step: 3007`;
  physics had paused at 3012.
- **Actual:** `move_joints` was rejected before any effect ("The scene moved after planning.
  Observe it again."). The agent called `observe` and retried with step 3012; the return
  succeeded at 0.0011 rad.
- **What the user saw:** "1 rejected" in the summary and an accurate description of the retry.
- **Final state:** robot standing with 8 contacts. This is a stale-state test at a real interface
  that ended in a recoverable, visible error.

### F11: An announcement instead of a call

- **Found by:** the benchmark (`eval/`), task `hip-reach-return-0.05`, before any fix; the
  checker failed it with "No movement was made".
- **Actual:** after `discover_tools` and `observe`, the model's last reply was "Robot is at
  z=0.55, in the air. Let it settle: simulate a few seconds." The run ended there.
- **Why it was not caught:** the harness asks once more when a reply only announces a step,
  but it recognized that only when the reply's last line started with words such as "Now",
  "Next", "Let me" or "I'll". This line started with "Robot".
- **Fix:** the detector now also checks the last sentence and clause, and treats a clause that
  opens with the name of a tool the model could have called ("simulate a few seconds") as an
  announcement. Tests cover the recorded reply and replies that must not trigger it.

### F12: Success reported before the joint settled

- **Found by:** the benchmark's before batch. All five scripted 0.08 runs reported their reach at
  0.0504–0.0507 rad, error just under 0.03, with the joint still moving (0.0126 rad/s in run
  28321045). The agent's runs, which asked for tighter tolerances and waited, measured 0.062.
- **Cause:** a movement succeeded at the first observation within tolerance and below 0.1 rad/s,
  before the joint reached the equilibrium it was heading for.
- **Fix (generic, every joint and client):** after its planned path a movement ends once its
  joints have settled (each moved less than 0.0005 over the last 0.5 s).
  Settled within tolerance, it succeeds and reports where the joints stay; settled outside it
  and unable to reach it in time, it fails at once as "stopped short"; a movement that never
  settles ends at its timeout. Results name each joint's measured position, target and error.

### F13: A reasoning loop on an unreachable precision

- **Found by:** the after2 batch, task `hip-precision-0.005`, right after the conduct guide gained
  "keep its default tolerance … a tighter one can only turn a joint that settled close to its
  target into a failure".
- **Actual:** in 2 of 5 runs the model answered with 32,000 reasoning tokens and no reply
  (`finish_reason: length`, about 70 s and $0.021 each), 6 times in total. The harness retried
  with its 16,000-token cap, but the retries used 32,000 too, and after two such replies it ends
  the run, here before the joint was returned. One run reached $0.1112: the $0.10 budget is checked
  between calls, and a single call costs $0.021.
- **Rival explanations:** the rule's wording (it conflicts with a user who asks for 0.005), or chance
  (2 of 5 runs). The reworded rule says what to do when the user asks for a precision: use it,
  report the measured position, and carry on. after3: 0 limit hits in 15 runs, precision runs
  18–47 s and $0.0023–0.0030.
- **Open:** the reasoning cap that this model ignores, and budgets enforced only between calls.
- **4 Dec, the cause of the large jump:** a simple object edit now loads the `objects` group
  (`add_object`, `update_object`, `remove_object`, `list_objects`, `simulate`), not the 19 world
  tools. The first call after the load fell from 53,000–81,000 to about 10,250 tokens.
- **4 Dec, a predictive guard (reverted):** counting what each call sends works (LangChain's
  `count_tokens_approximately`; in a replay it stopped all 7 saved overshooting runs in time), but
  the price is unknown before the call: OpenRouter listed 55 endpoints for this model at
  $0.02–0.60 per million input tokens, and the SDK does not report which one served a call. At the
  dearest price every $0.005 run closed at once; at the serving price the guard never engaged.
  Batches `2026-12-04-budget-guard-predicted-0.005` and `2026-12-04-budget-guard-provider-0.005`.

### F16: A loaded joint settles short of its target

- **Cause:** mjlab's PD actuator (stiffness 150, damping 5) has no integral term, so under a steady
  load a joint rests at about load / 150 from its target: about 0.05 rad for the Go2's calf.
- **Fix (4 Dec), in `execution.py`:** after the joints settle (the F12 rule, unchanged), each
  requested joint still outside its tolerance gets the reference target + Σ(target − measured),
  reached on a bounded Ruckig path, and settles again. Bounds: 3 corrections; each must halve the
  error, or the joint counts as blocked; offset 0.1 or less; joint limits and servo range; time to
  settle before the timeout. Hold and cancel keep the corrected reference. The message keeps its
  prefix and adds, for example, "Corrected for load 1 time: held target RR_calf_joint -1.8999
  (requested -1.9500)." The guide now tells the agent to command the position asked for.
- **Rejected alternatives:** higher gains (mjlab's actuator configuration; they reduce the error but
  do not remove it), and MuJoCo gravity compensation (it cancels the links' weight, not the body's
  load through the foot).
- **Not corrected:** a joint that still creeps at its timeout. A correction during the creep reported
  success at 0.0702 on a Go1 hip, and the held offset then carried it 0.029 past its target in
  20 s: the misreport that F12 fixed.
- **Retest:** rules baseline on the six loaded-joint tasks 0/18 → 3/18 (the calf task 3/3, accepted);
  scripted hip tasks 12/12 with no correction; agent 7/12 on four loaded-joint tasks, calf 3/3 and
  Go1 thigh 3/3. A corrected move takes about 4 s instead of 2.3 s.

## Other observations (not failures)

- **Over-commanding:** in 7 of the 15 agent runs of the before batch the agent commanded past
  the request to offset the sag under load: 0.065–0.066 rad for a 0.05 request, 0.091–0.1012 for
  0.08 ([batch](../eval/results/2026-12-01-f2-before/)). It brings the joint nearer the request,
  but the command differs from what the user asked, so it must be disclosed; the benchmark's
  checks judge the measured position, however it was reached. Since 4 Dec the movement corrects for
  load itself (F16), and the guide tells the agent to command the position asked for.

- **Cost spike from a cache miss:**
  - In run 9c516751, call 5 had `cached_tokens: 0` and cost $0.0021, about 3.4× the mean of the
    other five calls ($0.0006).
  - Input grew from 10.9k to 46.9k tokens per call, 160.6k in total for a 5-tool task.
  - The first call's 10.9k tokens are not all fixed overhead: besides the system prompt and two
    tool schemas, they include the project's last six conversation turns, which Workshop sends
    as context. A run in a fresh project measures the fixed part.

## Failure tests

Each of these failures has a test on the CPU (`make test`) that injects it and examines the
message, the run record and the final state:

| Failure | Test |
|---|---|
| The provider fails or does not answer (any provider, Ollama too) | `test_provider_failures.py` |
| Malformed, unknown or out-of-range tool arguments | `test_malformed_replies.py` |
| Parallel calls that change the world | `test_parallel_model_calls_never_execute` |
| Two tool groups loaded in one turn (F24) | `test_two_tool_groups_loaded_in_one_turn_are_refused_so_none_is_silently_unbound` |
| A stale `scene_version` or episode | `test_unsupported_hidden_unknown_and_stale_calls_are_error_results` |
| The Blender sandbox is missing | `test_blocked_sandbox_hides_generation_with_its_reason` |
| The dollar or call budget runs out | `test_spend_budget_is_metered_and_ends_the_run_in_text`, `test_framework_call_limit_ends_run_without_marking_task_success` |
| Nobody answers `ask_user` (F25) | `test_a_question_nobody_answers_lets_the_run_go_on_with_assumptions` |

A transfer around an obstacle is tested end to end by the Workbench case M6 (F35), on a GPU,
not by a CPU test. Not tested yet: a non-finite training state, and an asset checksum mismatch.
A timeout without an obstacle is tested:
`test_physical_timeout_is_returned_to_model_with_failed_action_evidence`.
