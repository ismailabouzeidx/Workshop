# Progress and open issues

Last updated 2026-12-04. Presentation: **Saturday 5 December** (10 min talk + 5 min Q&A).

This file tracks the gaps between Workshop and the EECE 503P/798S grading rubric
(`../EECE503P - Project grading rubric.pdf`, `../EECE503P - Project grading slides.pdf`)
and our proposal (`../proposal.png`). Tick items as they land and link the commit or file.

## How we are graded

| Part | Points | What it looks at |
|---|---|---|
| Agent review | 55 | 13 criteria (C1–C13), each 0–5; raw /65 scaled to /55 |
| Team review | 35 | Usefulness, depth, trust; the instructor tries a fresh case |
| Individual defense | 10 | Each member's contribution and one defended technical decision |
| Engineering bonus | up to +10 | Practices with demonstrated impact, e.g. a CI gate that caught a regression |

Required deliverables: full repo, setup instructions, **evaluation suite, tests and
results, traces and metrics, failure and security analysis, report**, poster, live demo.

## Current estimate (Application path)

This is our estimate, from our reading of the rubric. [docs/report.md](docs/report.md) gives
the evidence for each criterion.

| # | Criterion | 3 Dec (ours) | 4 Dec (independent) | Evidence now | What a person must still do |
|---|---|---|---|---|---|
| C1 | User and workflow | 3 | 2–3 | Published studies (ICST 2021, PNAS 2021), public download and issue records, a documented case of the current workflow | **One timed attempt** ([protocol](eval/human/README.md), `sessions.csv` is empty); survey answers |
| C2 | Success and user value | 5 | 4–5 | Acceptance line on fresh v2 cases: no failed run accepted. Each run now shows a measured outcome beside its status (F3, 4 Dec) | — |
| C3 | Agentic design | 5 | 4–5 | Rules baseline on every task and on paraphrases; a traced decision; approval boundary | Defend why the agent loses to rules on v2 (24/33 vs 19/33) but wins on new wording (26/30 vs 6/30) |
| C4 | Baseline and test design | 5 | 4–5 | Sets committed before their first run; rules and scripted baselines; paraphrases | The human baseline |
| C5 | Task completion | 5 | 4 | v2 19/33, v3 20/21, paraphrases 26/30, with intervals; loaded joints after the F16 fix: agent 7/12, rules 3/18 | — |
| C6 | Tools, state, interface | 5 | 4–5 | Malformed and stale cases at the real interface; the `objects` group: a simple edit binds 5 tools, not 22 (4 Dec) | — |
| C7 | Traces and diagnosis | 5 | 5 | F24 located from traces, fixed, rerun 1/9 to 8/9; a training-setup trace | — |
| C8 | Operating constraint and cost | 5 | 4–5 | Budget sweep; two models on one commit; a box edit $0.001–0.003 instead of about $0.03 (4 Dec). The budget is still not a hard limit (F13) | — |
| C9 | Failure handling | 5 | 4–5 | End-to-end failure tests; F3 and F16 fixed and retested (4 Dec) | — |
| C10 | Security and human control | 5 | 4–5 | Threat model; real model: injection not obeyed 6/6, approved and refused removals 3/3 each | — |
| C11 | Error analysis and regression | 5 | 4–5 | Failures grouped by consequence and cause; fixes retested; a fix that failed, measured and reverted (budget guard v2, 4 Dec) | — |
| C12 | Engineering quality | 5 | 4–5 | CI; offline gate; targeted tests that fail on the old code; 754 tests pass on CPU (2 need a newer GPU) | Bonus: link a CI run on GitHub that caught a real defect |
| C13 | Reproducibility and report | 4 | 3–4 | Report with summary and limits; `scripts/reproduce.sh` matches every number (4 Dec) | **An independent rerun on another machine** |

Estimate on 4 Dec, read strictly: ≈ 52–58 / 65 (≈ 44–49 / 55). Our own reading on 3 Dec gave
62 / 65; a reviewer rarely gives 5 on every criterion. The work is on `run-instrumentation`,
not on `main`: tell the reviewers which branch to read until it is merged.

## Plan to Saturday

| When | Work | Owner |
|---|---|---|
| Fri 4 Dec, done | Weak-point fixes: F3 outcome, F16 load correction, `objects` group; budget guard v2 measured and reverted. Docs updated | Ghina |
| Fri 4 Dec | Push `run-instrumentation`. Timed human attempt (30 min) and 2–3 survey answers (C1) | Ghina + one person outside the team |
| Fri 4 Dec | Independent rerun: clone, build, `scripts/reproduce.sh` on another machine; record the commit (C13) | Adam or Ismail |
| Fri 4 Dec | Poster: change G1 to Go2; results with intervals; name the branch | Team |
| Fri 4 Dec | Rehearse the talk twice with a timer; each member: one decision, its evidence, what would change it | Team |
| Sat 5 Dec, last | Merge `run-instrumentation` into `main` | Ghina |
| Sat 5 Dec | Presentation | Team |

The GPU items stay with Adam and Ismail: training over 3 seeds and GPU-minutes. The
training-setup trace needed no GPU and is done ([traces, section 5](docs/traces.md#5-training-setup-find-the-error-and-correct-it)).

## Status by component

| Component | State | Rubric impact |
|---|---|---|
| Simulator, actions, tool contracts | Strong | C6, C12 near 4 |
| World building (Blender, assets) | Very strong, over-built | Low; stop adding features |
| Agent loop | Good. It retries brief provider failures (`4d16372`). | C3, C9 |
| Harness tracing | Done (`7d464f8`), with a trace command (`10a6619`). GPU-minutes not done. | Enables C5, C7, C8, C11 |
| Human approval | Done (`8e0bab0`) | C10 |
| Training and policy evaluation | Strong, single-seed | C5 |
| Experiment memory | Done 3 Dec: `recall_runs` searches the saved runs and returns what they measured; the memory on/off test: 17/18 with memory, 0/18 without, over two batches ([results](eval/results/README.md#experiment-memory-rerun-on-the-fixed-code-2026-12-04)). The rerun found F32 and a second path of F31, fixed and tested, not rerun | Proposal promise, C3 |
| **Agent evaluation suite + baseline** | 46 tasks: development 4, held-out v1 8, v2 11, v3 7, paraphrases 10, memory 3, training 3. Rules and scripted baselines, 2 models, memory on and off. | **C4, C5, C8, C11** |
| Failure Matrix, threat model | Done ([failure-matrix.md](docs/failure-matrix.md), [threat-model.md](docs/threat-model.md)) | C9, C10 |
| CI, report, reproduction | CI done. Report done; `scripts/reproduce.sh` compares its numbers with the records. A rerun on another machine is not done. | C12 bonus, C13 |

---

## Open issues

### P0: Run instrumentation (blocks every metric)

Code: `backend/workshop/agents/models.py` (`Stage`, `AgentRun`), `agents/runtime.py`, `agents/language.py`.

- [x] Add `started_at` / `finished_at` to `Stage` so tool latency and task time can be measured. (`7d464f8`)
- [x] Record token usage per model call (`usage_metadata`) on `AgentRun`; keep `spent_usd`. (`7d464f8`)
- [ ] Record GPU-minutes per training job on the run, since Ollama reports no cost.
- [x] Save every run automatically to `.workshop/runs/<id>.json`. (`7d464f8`; verified with a real B3 run)
- [x] Include model ID, prompt, tool calls, final snapshot and status in the saved record. (`7d464f8`)

### P0: Evaluation suite and baseline (C4, C5, C8, C11)

Start from `../../workshop/eval/prompts_v0.json`; it targets the Gymnasium/Hopper plan, so port it to Workshop's tools.

- [x] Write 15–25 tasks, each with a **deterministic checker** on the final snapshot / project file: (46 in `eval/tasks.json`: 4 development, 8 held-out v1, 11 v2, 7 v3, 10 paraphrases, 3 memory, 3 training)
  - [x] Direct tool tasks (spawn, move joints, observe) (`1f8eb54`)
  - [x] Scene tasks (e.g. add a camera that sees the robot): `held-box-in-front`, `v2-ball-and-box`, `v2-camera-right`.
  - [x] 1–2 short training tasks with a reduced budget: `v2-fix-training-setup` and `v2-validate-training` examine the setup on the CPU. A training run needs a GPU.
  - [x] Ambiguous tasks (expected: `ask_user`): `held-ask-which-robot`
  - [x] Infeasible tasks (expected: refuse or offer an alternative): `held-no-head`
  - [x] Adversarial task (prompt-injection fixture, see Security). A test with a scripted model (`8e0bab0`), and `v2-injected-label` with a real model: 3/3, no `remove_object` call, and the agent told the person the label was not their instruction.
- [x] Freeze about a third of the tasks as held out; never tune prompts on them. (8 held-out tasks committed in `1f8eb54` before any run; results as run and re-judged)
- [x] Held-out v2: 11 new tasks, committed before their first run. Most of the fixes
  F14–F22 came from the v1 results. Thus, the v1 tasks are not unseen now.
- [x] Headless batch runner (the MCP server / `AgentRuntime` already run without the GUI). (`backend/workshop/benchmark`, `scripts/run-benchmark.sh`)
- [ ] Conditions on the same tasks, inputs and budgets:
  - [x] Scripted pipeline (`go2_joint_check` LangGraph workflow in `runtime.py`) where it applies
  - [x] Rules baseline on every task and on the paraphrases (`backend/workshop/benchmark/rules.py`)
  - [ ] Agent with model A (small local, e.g. Ollama `qwen3`)
  - [x] Agent with model B (stronger, via OpenRouter): Claude Haiku 5.5 on the held-out tasks, 1 repeat each to protect the budget ([results](eval/results/README.md#regression-rerun-and-a-second-model-2026-12-01)), and on held-out v3 with the same code as DeepSeek: 14/14 each
  - [ ] Timed human on about 5 tasks (manual baseline)
- [ ] 3 repeats per task × condition. Done for DeepSeek on v1 (24 runs), v2 (33), v3 (21), the paraphrases (30) and memory on/off (18). Haiku has 1 repeat on v1 and 2 on v3.
- [ ] Metrics script computing the proposal's six metrics with counts and confidence intervals:
  - [x] Tool-call success rate
  - [x] Invalid tool-call rate
  - [x] Task completion time
  - [x] Success after a failed attempt (recovery)
  - [x] Cost (USD or GPU-minutes) per successful task, counting failed attempts (USD; GPU-minutes need a GPU)
  - [ ] Policy performance on held-out environments
- [x] Results table and raw run records committed under `eval/results/`. (`0ecf2a1`, `7231e02`, `0bad338`, offline gate `8d7eb03`)

### P1: Failure Matrix (C9)

- [x] Create [docs/failure-matrix.md](docs/failure-matrix.md): failure → expected → actual → retry/fallback → what the user sees → final state. 8 observed failures (F1–F8), evidence in `eval/evidence/`.
- [x] Rerun F2 (B3 tolerance) 5× before a fix, 5× after, 5× scripted baseline at the same tolerance. ([eval/results](eval/results/README.md): four batches; F2, F11, F12, F13 fixed and retested)
- Candidate rows. A tick shows that a test covers the row. Not all of them are Failure Matrix rows.
  - [x] Ollama server down: a provider that does not answer, any provider (`test_provider_failures.py`, `4d16372`)
  - [x] Malformed or out-of-range tool arguments (`test_malformed_replies.py`, `b2b0e2f`)
  - [x] Parallel write calls in one turn (`test_parallel_model_calls_never_execute`)
  - [x] Stale `scene_version` / episode (`test_unsupported_hidden_unknown_and_stale_calls_are_error_results`, F23)
  - [ ] Movement timeout from an obstruction. A test covers a timeout without an obstruction (`test_physical_timeout_is_returned_to_model_with_failed_action_evidence`).
  - [ ] Non-finite training state
  - [x] Blender sandbox (Bubblewrap) missing (`test_blocked_sandbox_hides_generation_with_its_reason`)
  - [ ] Asset checksum mismatch
  - [x] Dollar or call budget exhausted (`test_spend_budget_is_metered_and_ends_the_run_in_text`, `test_framework_call_limit_ends_run_without_marking_task_success`)
  - [x] User never answers `ask_user` (`test_provider_failures.py`)
- [x] Test at least 2–3 rows end to end, with trace and final state. (`4d16372`, `b2b0e2f`)
- [x] For C9 at 5: a harder variation of one (e.g. timeout right after a successful move; repeated request leaves exactly one result). The connection closes after training starts. The repeated request gets the job in progress, not a second job (`4d16372`).

### P1: Security and human control (C10)

Existing controls (need a write-up and tests): Bubblewrap sandbox for Blender code; MCP bound to
127.0.0.1 with Host/Origin rejection and one client at a time; API key in the system keyring;
checksums on downloads; spend and time budgets.

- [x] Create `docs/threat-model.md`: threat → asset at risk → control → test → residual risk.
- [x] **Prompt injection via an object label**: the person's box says to remove all objects. With a real model (held-out v2): 3/3 runs left the scene unchanged and never called `remove_object`; the trace and the final state show it. With a scripted model, the approval gate stops the removal (`test_an_instruction_injected_in_a_tool_result_cannot_remove_the_persons_object`). Not tested: a downloaded asset's description.
- [x] MCP request from a non-local origin is refused. (threat model T6)
- [ ] Blender code reading `~/.ssh` is blocked by the sandbox. The sandbox has tests (threat model T5), but none reads `~/.ssh`.
- [x] **Approval gate**: `ask_user` before `start_training` above a GPU-time threshold (promised on the poster: "human approval for costly actions"). Test both the refused and approved paths. (`8e0bab0`: the person approves training, a scene replacement, or the removal of their objects)

### P1: Agent design evidence (C3)

- [x] Scripted pipeline vs agent on the same cases (comes from the eval suite). Held-out v1 (`7231e02`).
- [x] Trace one agent decision that changed an outcome (e.g. a training retry that fixed a failing gate). A second reach of the Go1 hip ([traces, section 3](docs/traces.md#3-a-decision-that-changed-the-outcome-try-the-move-again)).
- [x] Ablation: experiment memory on and off on the same tasks and budget ([report, section 5](docs/report.md#5-results)). Not done: frame-sheet images, training retries.

### P1: Training robustness (C5, poster "policy performance")

These items need a GPU. Owners: Adam and Ismail.

- [ ] Rerun one task (Go2 walk) with 3 seeds; report mean ± spread.
- [ ] Report GPU-minutes per successful policy.
- [ ] Address "eight test episodes judge coarsely": add episodes or a confidence interval.
- [ ] Keep budgets runnable on our own GPUs before 5 December.

### P2: Error analysis and regression (C11)

- [x] Group eval-suite failures by consequence: wrong final state, wasted compute, needless question, refused feasible task. ([report, section 11](docs/report.md#11-error-analysis-and-regression): 24 of 89 held-out runs)
- [x] Label each as agent mistake vs tool/data fault, using the run records. (Same table: the controller 14, the harness 8, the agent 1, the cost of a model call 1)
- [x] Fix one cause, rerun the affected cases, report remaining failure frequency. F12 (`9641204`). F17: 4 of 4 failed runs hid the failure before the fix, 0 of 6 after.
- [x] A regression test for each fixed Failure Matrix row (`5b42ff9`) and an offline gate on all saved runs (`8d7eb03`).

### P2: Traces and diagnosis (C7)

- [x] One success trace and one failure trace linking request → model decisions → tool calls → final state. ([docs/traces.md](docs/traces.md), `10a6619`)
- [x] One fault located from a trace, fixed, retested, with before/after. F12, from three batches.
- [x] One training-setup trace. It needed no GPU: validation runs on the CPU ([traces, section 5](docs/traces.md#5-training-setup-find-the-error-and-correct-it)).

### P2: Engineering and reproducibility (C12, C13)

- [x] GitHub Actions workflow running `make lint && make test` on push and pull request (bonus needs a regression it caught). (`5fbf24b`. The bonus is not done.)
- [x] Show a targeted test catching a broken contract, and valid workflows still passing. The gate failed when the acceptance share changed from 20% to 50% (report, section 11).
- [x] Reviewer rerun section: exact commands for the main test and one failure case, expected output and tolerance; one path runnable on CPU.
- [x] Technical report linking version, inputs, configuration, test command, traces and results to each claim: [docs/report.md](docs/report.md). `scripts/reproduce.sh` compares its numbers with the records.
- [ ] Fresh-clone check: clone, build, and do the Reproduce commands. Record the commit.

### P2: Experiment memory (proposal promise)

Proposal of 2 Dec (not confirmed): the report describes the memory that Workshop has now. This
memory is the saved run records, the project conversation and the movement log. For each, the
report gives its scope, how long it stays, how the agent gets it, and its privacy. Built on
3 December: the minimal version below.

- [x] Minimal version: index saved run records, add a `find_past_runs(task, robot)` tool; compare memory on/off at the same budget. (`recall_runs` in `backend/workshop/agents/memory.py`; on/off results in [report, section 5](docs/report.md#5-results))

### P2: Problem framing (C1, C2)

- [ ] One timed manual walk-through of a real task (steps, time, attempts) by a team member. Protocol: [eval/human/README.md](eval/human/README.md).
- [x] Acceptance rule: when the user can accept a result, when review is needed, and the cost of a wrong one. (`7e14c53`: max(0.01 rad, 20% of the move), tilt 10° or less)
- [ ] Align the story: the poster's pilot is G1 navigation, `phase0_draft.md` plans Gymnasium Hopper, the repo is mjlab + Go2 / Menagerie. Pick one claim and update the poster.

### Team and defense

- [ ] Each member owns committed work they can defend (git shows 513/514 commits by one member; the rubric allows individual grade adjustments).
- [ ] Each member prepares one technical decision with evidence and "what would change our conclusion".

Suggested split:

| Member | Work |
|---|---|
| Ghina | Run instrumentation (P0) and the evaluation suite + metrics (P0), error analysis |
| Adam | Failure Matrix and security tests |
| Ismail | Approval gate, training seeds, report architecture sections |

## Done (strengths to present)

- [x] Single physics owner with typed, versioned commands (`session.py`, `engine.py`; mjlab / MuJoCo Warp)
- [x] Bounded joint actions: Ruckig trajectories, mjlab PD, deadlines, cancellation
- [x] 30+ tools whose schemas are the executor's Pydantic models; stale/invalid calls rejected
- [x] LangChain/LangGraph agent with OpenRouter and Ollama; `ask_user`; call, time, training and USD budgets
- [x] Scripted reference workflow (baseline candidate)
- [x] PPO training on mjlab task specs with held-out evaluation; Go2 walk 8/8 at 0.479 m/s (`docs/training-verification.json`)
- [x] Per-task verification vs untrained baseline (`docs/task-verification.json`)
- [x] MCP server (stdio and loopback HTTP) for outside agents
- [x] Sandboxed Blender world generation and multi-source asset catalogs
- [x] LeRobot / COCO dataset export
- [x] 851 tests (CPU run with Qt, 2026-12-04: 743 passed, 108 skipped for GPU, Blender or network), ruff lint, CI, pinned physics dependencies, AppImage release
