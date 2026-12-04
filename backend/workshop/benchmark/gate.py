"""The offline evaluation gate: every saved run, judged again, must give the verdicts on record.

Each saved run record under eval/results is judged with the current tasks' checks and the
current acceptance rule; no model is called and no physics runs. A change that flips a saved
run's verdict (to the checks, the tasks, the acceptance rule or what a record holds) fails
the gate, so verdicts change only on purpose: `scripts/run-benchmark.sh gate --update` writes
the new ones to eval/gate.json, and its diff shows which runs changed and how.
"""

import json
from pathlib import Path

from .report import load
from .runner import ROOT
from .tasks import TaskSet, load_tasks

RESULTS = ROOT / "eval" / "results"
GATE = ROOT / "eval" / "gate.json"


def verdicts(results: Path = RESULTS, tasks: TaskSet | None = None) -> dict:
    """Each batch's runs: task, condition, task success and acceptance, judged now."""
    tasks = tasks or load_tasks(ROOT / "eval" / "tasks.json")
    judged = {}
    for batch in sorted(path.parent for path in Path(results).glob("*/rows.jsonl")):
        _, rows = load(batch, tasks)
        judged[batch.name] = {
            row["run_id"]: {
                "task": row["task"],
                "condition": row["condition"],
                "success": row["success"],
                "acceptance": row.get("acceptance"),
            }
            for row in rows
            if "run_id" in row
        }
    return judged


def differences(expected: dict, actual: dict) -> list[str]:
    """One line per batch or run whose verdict differs from the record."""
    lines = []
    for batch in sorted(expected.keys() | actual.keys()):
        if batch not in actual:
            lines.append(f"{batch}: batch on record is gone")
            continue
        if batch not in expected:
            lines.append(f"{batch}: new batch, not on record")
            continue
        before, now = expected[batch], actual[batch]
        for run in sorted(before.keys() | now.keys()):
            was, is_ = before.get(run), now.get(run)
            if was == is_:
                continue
            if was is None or is_ is None:
                lines.append(f"{batch} {run[:8]}: {'new run' if was is None else 'run is gone'}")
                continue
            changes = ", ".join(
                f"{key} {was.get(key)} -> {is_.get(key)}"
                for key in ("success", "acceptance", "task", "condition")
                if was.get(key) != is_.get(key)
            )
            lines.append(f"{batch} {run[:8]} {is_['task']}/{is_['condition']}: {changes}")
    return lines


def check(update: bool = False, gate: Path = GATE) -> list[str]:
    """Compare with the record, or with `update` write the current verdicts as the record."""
    actual = verdicts()
    if update:
        gate.write_text(json.dumps(actual, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return []
    return differences(json.loads(gate.read_text(encoding="utf-8")), actual)
