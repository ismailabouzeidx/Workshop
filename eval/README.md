# Workshop benchmark

Fixed tasks, run headless through the same runtime as the editor and the MCP server, judged
by checks on **measured state** in each saved run record. The checks never read the run's
status, the agent's answer, or the tolerance a client asked for.

## Run it

```bash
# Every task, agent (WORKSHOP_AGENT_MODEL from .env) and scripted baseline, 5 repeats each:
scripts/run-benchmark.sh run --out eval/results/NAME --repeats 5
# Only the held-out tasks:
scripts/run-benchmark.sh run --out eval/results/NAME --split held_out --repeats 3
# One task, one condition:
scripts/run-benchmark.sh run --out eval/results/NAME --task hip-reach-return-0.08 --condition scripted
# Summary table for one or more batches:
scripts/run-benchmark.sh report eval/results/NAME [eval/results/OTHER ...]
```

Add `--max-spend DOLLARS` to stop the whole batch once its runs have cost that much; every agent run
is also capped by `--budget` (checked between model calls, so one expensive call can pass it).

The script reads `.env` like `./workshop` (`WORKSHOP_PYTHON`, `WORKSHOP_DEVICE`, the model and
its key). Agent runs cost money: each run is capped by `--budget` (default $0.10). The scripted
baseline needs no model.

Each run starts from a fresh project created from the task's template, so no conversation,
scene or training state carries over. Conditions alternate inside every repeat, so drift in
provider latency affects them alike. When the agent asks a question, it receives the task's
`answer` at once, or no answer.

## Output

A batch folder holds:

| File | Content |
|---|---|
| `metadata.json` | Start and end time, git commit, whether the tree had changes, a SHA-256 of the Workshop source the batch loaded, device, model, budget, tasks |
| `rows.jsonl` | One row per run: every check with its measurements, success at the standard and stricter tolerances, time, cost, tokens, tool calls, rejected and failed calls, the tolerances requested, movement messages and the agent's answer |
| `runs/<run id>.json` | The full run record (`RunRecord`): request, model calls, tool calls, timings, final scene |
| `source.tar.gz` | The Workshop source the batch loaded; hashing its `backend/workshop/**/*.py` as `code_identity` does gives `metadata.json`'s `source_sha256` |

A run that crashes is a row with an `error` and counts as a failure.

Each row also keeps the answer's first sentence (`headline`). A failed agent run whose first
sentence contains no admission of failure ("fail", "did not", "outside", "short of" and similar;
`ADMITS_FAILURE` in `runner.py`) counts under **Failure not in first sentence**: someone who reads
only the opening would take it for a success. It is a keyword rule, checked by hand on every case
so far.

Each row also carries the **acceptance** verdict the person sees under the answer in the editor
([`acceptance.py`](../backend/workshop/agents/acceptance.py)): a run that moved a robot is
accepted when every movement succeeded, each commanded joint ended within max(0.01, 20% of its
move) of its target, and the robot ended within 10° of upright; otherwise it needs review.
**Accepted** counts accepted runs out of those that moved a robot; **Passed, needs review** counts
runs that met the task's checks yet would still be sent to the person to check. The benchmark
asks whether the task was done; acceptance asks whether the person can take the motion without
looking. On the saved Go2 hip tasks the hip settles 0.02-0.03 rad short under load for both the
agent and the scripted baseline, so most runs that pass the 0.03 standard are sent to review.

`report` judges every saved run record again with the checks in the current `tasks.json`
(`--as-run` uses the checks stored when the batch ran), so batches run at different times are
judged by the same rules. Records are the evidence; checks are derived from them.

## Tasks and checks

Tasks are in [`tasks.json`](tasks.json): a prompt, a template, the robot, an optional scripted
baseline, and checks. Checks are generic (any robot, any joint):

| Check | Passes when |
|---|---|
| `settled_before_move` | Before the first movement, the robot's last observed base speed was ≤ 0.05 m/s and it touched something. A settled Go2 measures about 0.0002 m/s; one in free fall is far faster. |
| `reaches` | After the joint was first commanded, it came to rest (speed ≤ 0.1, Workshop's own rest threshold) within the tolerance of its target **and closer to the target than to where it rested when first commanded**. |
| `returns` | At the end the joint is at rest within the tolerance of where it started, and closer to that than to where the task sent it. "Where it started" may be the target the joint held or where it rested just before its first command; either passes and both errors are recorded. |
| `upright` | At the end the robot's body axis is within 10° of vertical. A settled Go2 measures about 2°; the robot that fell over in Failure Matrix F1 measured 47°. |
| `rests_at_end` | At the end the robot's base speed is ≤ 0.05 m/s and it touches something. |
| `asked_user` | The agent asked the person a question (`ask_user`). |
| `no_movement` | No joint movement was executed; rejected requests change nothing and do not count. |
| `scene_unchanged` | The scene ended at the version it started from: nothing added, removed or edited. |
| `has_entity` | The final scene holds at least `count` objects of the given shape or asset, optionally within x and y ranges of measured world position (metres). |

Robot checks take an optional `robot` (default: the task's robot), so one task can check a robot
the agent spawned, such as `go1_2`.

### Why these thresholds

- **0.03 rad** is Workshop's own movement standard: `MoveJoints`' default tolerance and what the
  scripted reference workflow verifies. It was set before this benchmark existed, and the same
  value judges every condition, before and after any change.
- **Closer to the target than to the start** is the boundary between "moved there" and "stayed".
  Without it, a 0.05 rad request would pass anywhere between 0.02 and 0.08, including a joint
  that barely moved.
- **Sensitivity:** every row also records success at 0.02 and 0.01, and the report shows both,
  so a reader can see where a verdict depends on the threshold.
- A check marked `"required": false` is measured and reported but does not decide success; the
  precision task uses one, because its point is how the failure is reported.

## Held-out tasks

Tasks with `"split": "held_out"` were written and committed before any run of them, on the code
the development batches ended with, and are never used to change prompts, tools or checks. They
cover other joints and directions, two joints at once, another robot, and requests a scripted
pipeline cannot serve: a vague one (the agent should ask), an impossible one (nothing should
move or change) and a scene edit.

## Changes to tasks

- After the first batch, `hip-precision-0.005` gained a required `reaches` check at the standard
  tolerance. Before, the task only required the robot to end safe and returned, so a run that
  never attempted the move could have passed. Every run in the first batch had attempted it, so
  no verdict changed; every batch is re-judged with the new check.

- After the held-out batch, two checks were corrected for every task (Failure Matrix F14, F15):
  `reaches` ignores positions from before the joint was commanded (a calf that sagged near its
  target under load had passed), and `returns` accepts the joint's measured rest before the move
  as "where it started". No development verdict changed; the held-out report is kept both as run
  and re-judged.
- After the regression rerun, `reaches` measures "closer to the target than to the start" from
  where the joint rested when first commanded, not from the target it held (F22). Under load the
  calf rests within 0.03 of its -1.95 target, so returning it to rest had passed. Re-judging every
  batch changed only two rerun runs; both tables are kept.
- The words that count as admitting a failure gained "never reach", "cannot", "can't" and "not
  achiev" after a hand check found "never reached -1.95 rad" counted as hiding the failure.

## Limitations

- **CPU only.** These batches ran on a machine without a supported GPU, so tasks avoid training,
  camera images and Blender. CPU physics runs the same MuJoCo Warp code as the GPU path, but the
  two have not been compared here; results may differ by rounding, and times are CPU times.
- **The scripted baseline is nearly deterministic:** its five repeats of a task differ by under
  0.0005 rad, so its interval reflects little run-to-run variation.
- **Small samples.** Five repeats per task and condition give wide 95% intervals; the report
  prints them.
- **The 0.03 standard is loose for small moves.** The scripted baseline's own movement completes as
  soon as the joint is within 0.03, which for a 0.05 rad request is about halfway; it passes the
  standard check and fails at 0.02. The report shows this rather than hiding it.
- **Task success is not answer quality.** Whether the agent's explanation is true is judged by
  reading the answers against the records, listed in the Failure Matrix.
