# Progress and open issues

Last updated 2026-12-03. Presentation: **Saturday 5 December** (10 min talk + 5 min Q&A).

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

| # | Criterion | 1 Dec | 2 Dec | Evidence now | Main gap |
|---|---|---|---|---|---|
| C1 | User and workflow | 1–2 | 1–2 | None | No timed manual case. No interviews. |
| C2 | Success and user value | 2–3 | 3–4 | Acceptance line from measurements (`7e14c53`), its counts on held-out v1 | Counts on held-out v2 |
| C3 | Agentic design | 3 | 3–4 | Approval gate (`8e0bab0`), who decides what, a traced decision that changed the outcome | Training setup of the agent against the default template (GPU) |
| C4 | Baseline and test design | **1** | 2–3 | 11 tasks (8 held out), scripted baseline, checks on measured state | Runs on held-out v2 (11 tasks, committed before any run). The human baseline result. |
| C5 | Task completion | 1–2 | 2–3 | 20/24 and 21/24 (DeepSeek), 5/8 (Haiku), with 95% intervals | Runs on v2. Training tasks. |
| C6 | Tools, state, interface | 4 | 4–5 | Malformed, unknown, out-of-range and stale calls at the real interface (`b2b0e2f`) | None known |
| C7 | Traces and diagnosis | 3 | 4 | Success, failure, a decision, and F12 fault → fix → retest ([docs/traces.md](docs/traces.md)) | Training-setup trace (GPU) |
| C8 | Operating constraint and cost | 1–2 | 2–3 | Cost per successful task. $2 cap for each request, $0.10 cap for each benchmark run. | Two tasks at $0.02, $0.05 and $0.10. Model time against tool time. GPU-minutes. |
| C9 | Failure handling | 2 | 4 | Failure Matrix F1–F23, retry of provider failures, end-to-end failure tests (`4d16372`) | None known |
| C10 | Security and human control | 2 | 3–4 | Threat model T1–T10 with tests (`6dc775d`), approval gate, injection test with a scripted model | Injection task with a real model |
| C11 | Error analysis and regression | **1** | 3–4 | A regression test for each fixed row (`5b42ff9`), offline evaluation gate (`8d7eb03`), retests of F2, F12 and F17 | Failure frequency on v2 |
| C12 | Engineering quality | 4 | 4 | CI: lint, gate and CPU tests on each push (`5fbf24b`) | Bonus: a CI run that found a real defect |
| C13 | Reproducibility and report | 2–3 | 3 | Report draft with Reproduce commands | Summary. Fresh-clone check. |

Estimated raw total on 2 Dec ≈ 38–47 / 65 (≈ 32–40 / 55). On 1 Dec it was ≈ 26–32 / 65.

3 Dec: a strict re-assessment, counting only evidence in the repository, gave ≈ 41 / 65 before the v2
run. The v2 run (19/33, injection 3/3) found two harness defects, F24 and F25, now fixed with
regression tests; their rerun with a real model is pending.

## Plan to Saturday

| Day | Work | Owner |
|---|---|---|
| Wed 2 Dec | Update this file. Draft held-out v2, review it, and commit it before its first run. Write the C1 protocol. | Ghina |
| Thu 3 Dec | One paid batch on v2: the agent and the scripted baseline, 3 repeats. Timed manual runs (about 5 tasks) and interviews. The memory section of the report. | Ghina |
| Fri 4 Dec | Report summary and fresh-clone check. Poster: change G1 to Go2. Talk and defenses. Push. | Team |
| Sat 5 Dec | Presentation | Team |

The GPU items stay with Adam and Ismail: training over 3 seeds, the training-setup trace and
GPU-minutes.

## Status by component

| Component | State | Rubric impact |
|---|---|---|
| Simulator, actions, tool contracts | Strong | C6, C12 near 4 |
| World building (Blender, assets) | Very strong, over-built | Low; stop adding features |
| Agent loop | Good. It retries brief provider failures (`4d16372`). | C3, C9 |
| Harness tracing | Done (`7d464f8`), with a trace command (`10a6619`). GPU-minutes not done. | Enables C5, C7, C8, C11 |
| Human approval | Done (`8e0bab0`) | C10 |
| Training and policy evaluation | Strong, single-seed | C5 |
| Experiment memory | Not built. Proposal: future work in the report (see P2) | Proposal promise |
| **Agent evaluation suite + baseline** | 22 tasks: development, held-out v1 and held-out v2 (run on 3 Dec: agent 19/33, scripted 3/3). Scripted baseline, 2 models. | **C4, C5, C8, C11** |
| Failure Matrix, threat model | Done ([failure-matrix.md](docs/failure-matrix.md), [threat-model.md](docs/threat-model.md)) | C9, C10 |
| CI, report, reproduction | CI done. Report draft. Fresh-clone check not done. | C12 bonus, C13 |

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

- [ ] Write 15–25 tasks, each with a **deterministic checker** on the final snapshot / project file: (11 so far in `eval/tasks.json`: 3 development, 8 held-out v1)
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
  - [ ] Agent with model A (small local, e.g. Ollama `qwen3`)
  - [x] Agent with model B (stronger, via OpenRouter): Claude Haiku 5.5 on the held-out tasks, 1 repeat each to protect the budget ([results](eval/results/README.md#regression-rerun-and-a-second-model-2026-12-01))
  - [ ] Timed human on about 5 tasks (manual baseline)
- [ ] 3 repeats per task × condition. Done for DeepSeek on v1 (24 runs) and v2 (33 runs). Haiku has 1 repeat.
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
- [ ] Optional ablation: frame-sheet images on/off, or training retries on/off.

### P1: Training robustness (C5, poster "policy performance")

These items need a GPU. Owners: Adam and Ismail.

- [ ] Rerun one task (Go2 walk) with 3 seeds; report mean ± spread.
- [ ] Report GPU-minutes per successful policy.
- [ ] Address "eight test episodes judge coarsely": add episodes or a confidence interval.
- [ ] Keep budgets runnable on our own GPUs before 5 December.

### P2: Error analysis and regression (C11)

- [ ] Group eval-suite failures by consequence: wrong final state, wasted compute, needless question, refused feasible task.
- [ ] Label each as agent mistake vs tool/data fault, using the run records.
- [x] Fix one cause, rerun the affected cases, report remaining failure frequency. F12 (`9641204`). F17: 4 of 4 failed runs hid the failure before the fix, 0 of 6 after.
- [x] A regression test for each fixed Failure Matrix row (`5b42ff9`) and an offline gate on all saved runs (`8d7eb03`).

### P2: Traces and diagnosis (C7)

- [x] One success trace and one failure trace linking request → model decisions → tool calls → final state. ([docs/traces.md](docs/traces.md), `10a6619`)
- [x] One fault located from a trace, fixed, retested, with before/after. F12, from three batches.
- [ ] One training-setup trace (GPU).

### P2: Engineering and reproducibility (C12, C13)

- [x] GitHub Actions workflow running `make lint && make test` on push and pull request (bonus needs a regression it caught). (`5fbf24b`. The bonus is not done.)
- [x] Show a targeted test catching a broken contract, and valid workflows still passing. The gate failed when the acceptance share changed from 20% to 50% (report, section 11).
- [x] Reviewer rerun section: exact commands for the main test and one failure case, expected output and tolerance; one path runnable on CPU.
- [ ] Technical report linking version, inputs, configuration, test command, traces and results to each claim. Draft: [docs/report.md](docs/report.md).
- [ ] Fresh-clone check: clone, build, and do the Reproduce commands. Record the commit.

### P2: Experiment memory (proposal promise)

Proposal of 2 Dec (not confirmed): the report describes the memory that Workshop has now. This
memory is the saved run records, the project conversation and the movement log. For each, the
report gives its scope, how long it stays, how the agent gets it, and its privacy. The report
gives experiment memory as future work.


- [ ] Either scope it down in the report as future work, or
- [ ] Minimal version: index saved run records, add a `find_past_runs(task, robot)` tool; compare memory on/off at the same budget.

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
- [x] 803 tests (CPU run with Qt, 2026-12-03: 699 passed, 104 skipped for GPU, Blender or network), ruff lint, CI, pinned physics dependencies, AppImage release
