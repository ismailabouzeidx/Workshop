# Reviewer guide

This page is the starting point for the review of Workshop. It gives a route through the
evidence in the order of the course's grading slides. Each step gives the time, what to open
or run, and the expected result.

Workshop lets a robotics student or researcher prepare, run and check MuJoCo experiments with
an agent. The agent selects typed tools. Workshop validates each call, measures the result and
asks the person before training, replacing a scene or removing their objects.

## Time plan

| Time | Do these steps |
|---|---|
| 10 minutes | Steps 1, 2 and 3. Read; no installation. |
| 30 minutes | Add step 4: replay every result from the saved records. No GPU and no model key. |
| 2 hours | Add step 5 (a fresh case) and use the [rubric map](#6-rubric-map) to check each criterion. |

## 1. Who needs this? (3 minutes)

- **User:** a robotics student or researcher who prepares MuJoCo experiments one step at a
  time with hand-written scripts.
- **Current practice and its cost:** each new joint, robot, object or camera needs a new
  script. A script can report success while the result is wrong: our scripted check accepted a
  hip that stopped 34% short of its target.
- **Decision that our result changes:** use a rules pipeline when the wording of a request is
  known in advance. Use the agent when the wording varies, or when a measurement must change
  the next step.
- **Read:** [report, section 1](docs/report.md#1-users-and-workflow) and
  [summary](docs/report.md#summary).

## 2. What should I try? (4 minutes)

**Representative case:** `v2-hip-0.12`, a held-out task frozen before its first run.

> Let the Go2 settle, then move its front-right hip to 0.12 radians and back.

**Expected final state:** the base speed is at most 0.05 m/s before the move, the hip stops
within 0.03 rad of 0.12, the hip returns within 0.03 rad of its start, and the body tilt is at
most 10°.

| Condition | Result | Time per run | Cost per run |
|---|---|---|---|
| Workshop agent (DeepSeek V4.1 Flash) | 3/3 | about 30 s | about $0.005 |
| Rules baseline (fixed patterns, same tools and checks) | 3/3 | 11 s | $0 |
| Scripted check (joint and target given as numbers) | 3/3 | 11 s | $0 |
| Codex alone, standalone MuJoCo script, timed by a team member | passed on its second launch | 2 min | not recorded |

**Open the saved trace** of one agent run. It shows each model call, each tool call, the
measured hip position (0.0952 for 0.12) and the acceptance line:

```bash
scripts/run-benchmark.sh trace \
  eval/results/2026-12-03-heldout-v2/runs/d1054343-dd01-4f56-9186-8289954575ad.json
```

**Where the agent is better and where it is not:** on new wording the agent passed 26/30 and
the rules 6/30. On the original wording the rules did as well or better (60/78 against 59/78)
at no cost. [Report, section 3](docs/report.md#3-agent-design-and-human-authority)

## 3. Where does it fail? (3 minutes)

**Difficult case:** `held-calf-negative`. The rear-right calf carries the robot's weight.

> Let the Go2 settle, then move its rear-right calf to -1.95 radians and back.

- **Observed:** the calf settled at -2.0001, an error of 0.0501 rad, outside the 0.03
  tolerance. Both movements failed, but the agent's answer started with "Done" (F16, F17).
- **Trace:**
  `scripts/run-benchmark.sh trace eval/results/2026-12-01-heldout/runs/0dce9b1e-a8bc-4b4f-808c-fe0c91d553f7.json`
  ([saved copy](docs/traces.md#2-failure-move-a-calf-that-carries-load)).
- **Cause:** the PD controller has no integral term, so a joint under load rests short of its
  target ([Failure Matrix F16](docs/failure-matrix.md#f16-a-loaded-joint-settles-short-of-its-target)).
- **Recovery:** the movement now corrects a joint that settles outside its tolerance, at most
  3 times. The same task then passed 3/3 with the rules and 3/3 with the agent. Corrected run:
  `eval/results/2026-12-04-load-correction-rules/runs/73508bec-87a1-4635-8fce-1ab0fec50ad0.json`
  (error 0.0026).
- **Still open:** a joint that still creeps at its timeout is not corrected. Pick-and-place
  around a wall succeeds 7 of 13 times (F35).

## 4. Replay the results (about 5 minutes, CPU only)

The replay judges every saved run again with the current checks. It compares each value with
the report. It needs no GPU, no model key and only four Python packages.

```bash
git clone https://github.com/ismailabouzeidx/Workshop.git && cd Workshop
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python "pydantic>=2.10,<3" scipy==1.16.2 numpy==2.3.4 langchain==1.4.4
scripts/reproduce.sh --records-only
```

**Expected result:** 27 lines that start with `PASS`, then `Every check matches the report.`
It takes about 30 seconds. The tolerance is zero, because the script reads saved measurements.

To make the Workbench table again from its saved runs, use the command in
[report, Workbench](docs/report.md#workbench-a-wider-capability-check).

## 5. Try a fresh case (needs the full setup)

1. Install the full environment with the
   [source setup guide](docs/getting-started.md#build-and-run-from-a-fresh-checkout).
2. Open [eval/try/fresh-case.json](eval/try/fresh-case.json). Change the prompt and the checks
   to another joint, target or robot.
3. Run it with the rules baseline. This needs no model key:

   ```bash
   scripts/run-benchmark.sh run --tasks eval/try/fresh-case.json \
     --out /tmp/workshop-try-rules --condition rules --repeats 1 --device cpu
   ```

4. To run the agent, put an OpenRouter key in `.env` and use `--condition agent`.
5. Print the report of the batch: `scripts/run-benchmark.sh report /tmp/workshop-try-rules`.

## 6. Rubric map

| Criterion | Start here |
|---|---|
| 1. User and workflow | [Report, section 1](docs/report.md#1-users-and-workflow) |
| 2. Success and user value | [Acceptance line and thresholds](docs/report.md#2-what-success-means) |
| 3. Agentic design | [Agent, rules and human authority](docs/report.md#3-agent-design-and-human-authority) |
| 4. Baseline and test design | [Matched baseline and selection check](docs/report.md#baseline-and-test-design-c4) |
| 5. Task completion | [Results](docs/report.md#5-results) and [Workbench](docs/report.md#workbench-a-wider-capability-check) |
| 6. Tools, state and interface | [Report, section 6](docs/report.md#6-tools-state-and-interface) |
| 7. Traces and diagnosis | [Traces](docs/traces.md) |
| 8. Operating constraint and cost | [Budget sweep and latency](docs/report.md#8-cost-and-constraints) |
| 9. Failure handling | [Failures and recovery](docs/report.md#9-failures-and-recovery) and [Failure Matrix](docs/failure-matrix.md) |
| 10. Security and human control | [Report, section 10](docs/report.md#10-security-and-human-control) and [threat model](docs/threat-model.md) |
| 11. Error analysis and regression | [Report, section 11](docs/report.md#11-error-analysis-and-regression) |
| 12. Engineering quality | [Report, section 12](docs/report.md#12-engineering) and [code tour](docs/code-tour.md) |
| 13. Reproducibility and report | [Step 4](#4-replay-the-results-about-5-minutes-cpu-only) and [report, Reproduce](docs/report.md#reproduce) |

The [evidence index](docs/report.md#evidence-index) gives more links for each criterion.

## 7. Known limits

- The timed attempt by a person is pending. The protocol is in [eval/human](eval/human/README.md).
- No person outside the team has run the replay yet.
- Each benchmark task ran 2 or 3 times; each Workbench case ran once.
- The main benchmark ran on CPU physics with one main model (DeepSeek V4.1 Flash).
- The team wrote the tasks and checks. Each held-out set was committed before its first run.
- On known wording, a rules pipeline is as good as the agent and costs nothing.

## 8. Team

| Member | Main contribution | Decision to defend |
|---|---|---|
| Ismail Abou Zeid | The Workshop system: simulation owner, tools, agent harness, desktop and releases | [One simulation owner](docs/code-tour.md#8-decisions-and-why) |
| Ghina Daoud | The evaluation: benchmark tasks, held-out sets, baselines, failure analysis and report | [Held-out sets frozen before their first run](docs/code-tour.md#8-decisions-and-why) |
| Adam Manasfi | The Workbench benchmark and the GPU verification | [Every grader must reject a known wrong result](docs/code-tour.md#8-decisions-and-why) |
