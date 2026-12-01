# Results: movement reporting and tolerance choice (Failure Matrix F2, F9, F11, F12, F13)

Four batches on 2026-12-01, each the same three tasks from [`../tasks.json`](../tasks.json),
5 repeats, `deepseek/deepseek-v4.1-flash-1017` through OpenRouter, physics on CPU, $0.10 budget
per agent run, fresh project per run. The full generated table, with every run, is
[`2026-12-01-f2-report.md`](2026-12-01-f2-report.md) (`scripts/run-benchmark.sh report` on the four
folders). Every run record, the source each batch loaded (`source.tar.gz`) and its SHA-256 are in
the batch folders.

| Batch | Source | What changed before it |
|---|---|---|
| [`before`](2026-12-01-f2-before/) | `c8ce4b2908fe` | Nothing: the baseline, with run records (`7d464f8`) and the summary-wording fix (F1) |
| [`after1`](2026-12-01-f2-after1/) | `59aa766fa451` | Movement results name each joint's measured position, target and error; a movement at rest outside tolerance fails fast as "stopped short"; `MoveJoints.tolerance` schema says to keep the default; the shared guide says to name a cause only when a tool result shows it; records keep the conversation context; the announce-only detector checks clauses and tool names (F11) |
| [`after2`](2026-12-01-f2-after2/) | `262b26ac741f` | Movements end only once joints have **settled** (moved < 0.0005 over 0.5 s), success included (F12); the shared conduct guide says to keep the default tolerance unless the user asks for a precision |
| [`after3`](2026-12-01-f2-after3/) | `fe0c56bd6a99` | That rule reworded for when the user *does* ask: use the precision, report the measured position and carry on (F13). Agent only: the scripted path does not read the guide |

## Results (agent, 15 runs per batch)

| | before | after1 | after2 | after3 |
|---|---|---|---|---|
| Task success, measured state (95% CI) | 14/15 (70–99%) | 15/15 (80–100%) | 13/15 (62–96%) | **15/15 (80–100%)** |
| Unrequested tolerance tighter than 0.03 (hip tasks) | 9/10 | 9/10 | **0/10** | **0/10** |
| Hip-task runs with a movement that "failed" | 9/10 | 10/10 | **0/10** | **0/10** |
| Median time of a failed movement (simulated) | 8.0 s | 2.7 s | 3.6 s | 3.5 s |
| Median run time (wall) | 44 s | 36 s | 27 s | **20 s** |
| Precision task, median / longest run | 110 / 212 s | 62 / 70 s | 93 / 304 s | **20 / 47 s** |
| Model calls that hit the 32,000-token reply limit | 0 | 0 | 6 | **0** |
| Agent cost, all 15 runs | $0.0867 | $0.0695 | $0.2255 | **$0.0476** |
| Cost per successful task, failures included | $0.0062 | $0.0046 | $0.0173 | **$0.0032** |

Joint positions the checks measured, agent vs scripted baseline (5 runs each):

| | before | after1 | after2 | after3 |
|---|---|---|---|---|
| 0.08 rad task, agent | 0.0616–0.0622 | 0.0572–0.0628 | 0.0574–0.0575 | 0.0569–0.0575 |
| 0.08 rad task, scripted | 0.0504–0.0507 | 0.0515–0.0518 | 0.0575 | (not rerun) |
| 0.05 rad task, agent | 0.0000–0.0496 | 0.0334–0.0469 | 0.0324–0.0331 | 0.0324–0.0331 |
| 0.05 rad task, scripted | 0.0273–0.0276 | 0.0292–0.0293 | 0.0331–0.0332 | (not rerun) |

The scripted baseline succeeded 10/10 in every batch it ran.

## What the batches show

1. **F2, tolerance chosen without being asked, is fixed and retested.** A hint in the tool schema
   changed nothing (9/10 → 9/10). One sentence in the conduct guide shared by every agent did
   (9/10 → 0/10, twice). The agent still uses 0.005 when the user asks for it, as it should.
2. **F12, success reported before the joint settled, is fixed.** Before, a movement succeeded at
   the first instant within tolerance, so the scripted baseline reported 0.0505 while its joint
   was still moving. after1's speed threshold (0.01 rad/s) was too loose for a loaded joint that
   creeps at a few mrad/s; after2's window rule fixed it. Agent and scripted baseline now report
   the same settled positions (0.0575 and 0.0331), so the comparison is like for like.
3. **The remaining error is the controller, not the agent.** Under load the hip settles 0.017–
   0.023 rad short of its target in both conditions. That passes the 0.03 standard and fails
   a 0.02 one for the 0.08 task (see the sensitivity columns in the full table). The agent's
   higher before-batch positions came from holding a tight tolerance for 10 s while the joint
   kept creeping, at the cost of a failed movement each time.
4. **F13, a reasoning loop, appeared after a change and was fixed by the next one.** In after2, on
   the precision task, 2 of 5 runs hit the model's 32,000-token reply limit repeatedly ($0.126 of
   that batch's $0.2255) and were stopped before returning the joint. The new rule told the agent
   a tight tolerance could only cause failures, which conflicts with a user who asks for one.
   Rewording it for that case removed the loop (0 limit hits in after3). With 5 runs per batch
   this is evidence, not proof. Two harness gaps showed up on the way: the 16,000-token reasoning
   cap on a retry was not honoured by this model (the retries also used 32,000), and the dollar
   budget is checked between model calls, so one run ended at $0.1112 against $0.10.
5. **F9, the refuted "home hold pulls the joint back" explanation, did not occur in fresh
   projects** (0 of 60 agent runs; a keyword search's single match says the hip "no longer had to
   fight the same torque", a load explanation), while it appeared in both runs of the manual session where
   the second run was sent the first one's answer. This supports the rival explanation that it
   was copied from conversation context. Stating the load as the cause without hedging stayed
   common (14/15 before, 12/15 after1, by a keyword count spot-checked by hand), so the "name a
   cause only when a tool result shows it" rule had little effect on that.
6. **F11, an announcement instead of a call,** happened once in the before batch (the 0.05 task,
   no movement at all) and not in the 45 later agent runs; the detector fix has unit tests on the
   recorded reply. One occurrence in 15 runs cannot show a rate change.

## Limits of these results

- Three development tasks on one robot joint, one model, 5 repeats each; intervals are wide and
  the tasks were used to iterate on the guide, so they are not held-out evidence.
- CPU physics; the precision and settling figures are for the Go2 front-right hip under its own
  weight.
- `after3` reran only the agent, because only the agent's guide changed.
