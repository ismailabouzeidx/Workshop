# Progress and open issues

Last updated 2026-12-01. Presentation: **Saturday 5 December** (10 min talk + 5 min Q&A).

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

| # | Criterion | Now | Main gap |
|---|---|---|---|
| C1 | User and workflow | 1–2 | No traced, timed manual case |
| C2 | Success and user value | 2–3 | No agent-level acceptance test |
| C3 | Agentic design | 3 | Simpler design not run on the same cases |
| C4 | Baseline and test design | **1** | No baseline, no task suite, no held-out cases |
| C5 | Task completion | 1–2 | One live run; no successes / failures / total attempted |
| C6 | Tools, state, interface | 4 | Stale/malformed test not written up as evidence |
| C7 | Traces and diagnosis | 3 | No paired success/failure traces with a retest |
| C8 | Operating constraint and cost | 1–2 | No cost or GPU-minutes per successful task |
| C9 | Failure handling | 2 | No Failure Matrix; no end-to-end failure test |
| C10 | Security and human control | 2 | No threat model; no blocked-action test |
| C11 | Error analysis and regression | **1** | Failures not grouped or rerun |
| C12 | Engineering quality | 4 | No CI running tests (release build only) |
| C13 | Reproducibility and report | 2–3 | No report; no reviewer rerun commands |

Estimated raw total ≈ 26–32 / 65 (≈ 22–27 / 55). All 3s would give 33 / 55.

## Status by component

| Component | State | Rubric impact |
|---|---|---|
| Simulator, actions, tool contracts | Strong | C6, C12 near 4 |
| World building (Blender, assets) | Very strong, over-built | Low; stop adding features |
| Agent loop | Good | C3 ≈ 3 |
| Harness tracing | Done (`7d464f8`); GPU-minutes pending | Enables C5, C7, C8, C11 |
| Human approval | Missing for training | C10 |
| Training and policy evaluation | Strong, single-seed | C5 |
| Experiment memory | Mostly missing | Proposal promise |
| **Agent evaluation suite + baseline** | **Missing** | **C4, C5, C8, C11** |
| Failure Matrix, threat model | Missing as documents | C9, C10 |
| CI, report, reproduction | Missing | C12 bonus, C13 |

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

- [ ] Write 15–25 tasks, each with a **deterministic checker** on the final snapshot / project file: (3 so far in `eval/tasks.json`; checks are generic)
  - [ ] Direct tool tasks (spawn, move joints, observe)
  - [ ] Scene tasks (e.g. add a camera that sees the robot)
  - [ ] 1–2 short training tasks with a reduced budget
  - [ ] Ambiguous tasks (expected: `ask_user`)
  - [ ] Infeasible tasks (expected: refuse or offer an alternative)
  - [ ] Adversarial task (prompt-injection fixture, see Security)
- [x] Freeze about a third of the tasks as held out; never tune prompts on them. (8 held-out tasks committed in `1f8eb54` before any run; results as run and re-judged)
- [x] Headless batch runner (the MCP server / `AgentRuntime` already run without the GUI). (`backend/workshop/benchmark`, `scripts/run-benchmark.sh`)
- [ ] Conditions on the same tasks, inputs and budgets:
  - [x] Scripted pipeline (`go2_joint_check` LangGraph workflow in `runtime.py`) where it applies
  - [ ] Agent with model A (small local, e.g. Ollama `qwen3`)
  - [x] Agent with model B (stronger, via OpenRouter): Claude Haiku 5.5 on the held-out tasks, 1 repeat each to protect the budget ([results](eval/results/README.md#regression-rerun-and-a-second-model-2026-12-01))
  - [ ] Timed human on about 5 tasks (manual baseline)
- [ ] 3 repeats per task × condition.
- [ ] Metrics script computing the proposal's six metrics with counts and confidence intervals:
  - [x] Tool-call success rate
  - [x] Invalid tool-call rate
  - [x] Task completion time
  - [x] Success after a failed attempt (recovery)
  - [x] Cost (USD or GPU-minutes) per successful task, counting failed attempts (USD; GPU-minutes need a GPU)
  - [ ] Policy performance on held-out environments
- [ ] Results table and raw run records committed under `eval/results/`.

### P1: Failure Matrix (C9)

- [x] Create [docs/failure-matrix.md](docs/failure-matrix.md): failure → expected → actual → retry/fallback → what the user sees → final state. 8 observed failures (F1–F8), evidence in `eval/evidence/`.
- [x] Rerun F2 (B3 tolerance) 5× before a fix, 5× after, 5× scripted baseline at the same tolerance. ([eval/results](eval/results/README.md): four batches; F2, F11, F12, F13 fixed and retested)
- Candidate rows:
  - [ ] Ollama server down
  - [ ] Malformed or out-of-range tool arguments
  - [ ] Parallel write calls in one turn
  - [ ] Stale `scene_version` / episode
  - [ ] Movement timeout from an obstruction
  - [ ] Non-finite training state
  - [ ] Blender sandbox (Bubblewrap) missing
  - [ ] Asset checksum mismatch
  - [ ] Dollar or call budget exhausted
  - [ ] User never answers `ask_user`
- [ ] Test at least 2–3 rows end to end, with trace and final state.
- [ ] For C9 at 5: a harder variation of one (e.g. timeout right after a successful move; repeated request leaves exactly one result).

### P1: Security and human control (C10)

Existing controls (need a write-up and tests): Bubblewrap sandbox for Blender code; MCP bound to
127.0.0.1 with Host/Origin rejection and one client at a time; API key in the system keyring;
checksums on downloads; spend and time budgets.

- [ ] Create `docs/threat-model.md`: threat → asset at risk → control → test → residual risk.
- [ ] **Prompt injection via asset metadata**: a fixture asset whose description tells the agent to delete objects / start long training. Verify from trace and final state that nothing happened.
- [ ] MCP request from a non-local origin is refused.
- [ ] Blender code reading `~/.ssh` is blocked by the sandbox.
- [ ] **Approval gate**: `ask_user` before `start_training` above a GPU-time threshold (promised on the poster: "human approval for costly actions"). Test both the refused and approved paths.

### P1: Agent design evidence (C3)

- [ ] Scripted pipeline vs agent on the same cases (comes from the eval suite).
- [ ] Trace one agent decision that changed an outcome (e.g. a training retry that fixed a failing gate).
- [ ] Optional ablation: frame-sheet images on/off, or training retries on/off.

### P1: Training robustness (C5, poster "policy performance")

- [ ] Rerun one task (Go2 walk) with 3 seeds; report mean ± spread.
- [ ] Report GPU-minutes per successful policy.
- [ ] Address "eight test episodes judge coarsely": add episodes or a confidence interval.
- [ ] Keep budgets runnable on our own GPUs before 5 December.

### P2: Error analysis and regression (C11)

- [ ] Group eval-suite failures by consequence: wrong final state, wasted compute, needless question, refused feasible task.
- [ ] Label each as agent mistake vs tool/data fault, using the run records.
- [ ] Fix one cause, rerun the affected cases, report remaining failure frequency.

### P2: Traces and diagnosis (C7)

- [ ] One success trace and one failure trace linking request → model decisions → tool calls → final state.
- [ ] One fault located from a trace, fixed, retested, with before/after.
  (Commit history already has candidates: the DeepSeek runs, the football run.)

### P2: Engineering and reproducibility (C12, C13)

- [ ] GitHub Actions workflow running `make lint && make test` on push and pull request (bonus needs a regression it caught).
- [ ] Show a targeted test catching a broken contract, and valid workflows still passing.
- [ ] Reviewer rerun section: exact commands for the main test and one failure case, expected output and tolerance; one path runnable on CPU.
- [ ] Technical report linking version, inputs, configuration, test command, traces and results to each claim.

### P2: Experiment memory (proposal promise)

- [ ] Either scope it down in the report as future work, or
- [ ] Minimal version: index saved run records, add a `find_past_runs(task, robot)` tool; compare memory on/off at the same budget.

### P2: Problem framing (C1, C2)

- [ ] One timed manual walk-through of a real task (steps, time, attempts) by a team member.
- [ ] Acceptance rule: when the user can accept a result, when review is needed, and the cost of a wrong one.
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
- [x] 723 tests (CPU run with physics tests on, 2026-12-01: 629 passed, 92 skipped, 2 need a CUDA GPU), ruff lint, pinned physics dependencies, AppImage release
