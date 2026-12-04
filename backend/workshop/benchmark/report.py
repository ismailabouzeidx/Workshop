"""Summarize benchmark batches: success with 95% intervals, sensitivity, tool use, time, cost.

Every number comes from the rows a batch wrote, which come from saved run records.
"""

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.stats import binomtest

from ..agents.models import RunRecord
from .runner import SENSITIVITY, row_for
from .tasks import STANDARD_TOLERANCE, TaskSet


def load(batch: Path, tasks: TaskSet | None = None):
    """A batch's metadata and rows. With `tasks`, every saved run record is judged again by
    the current checks, so batches run at different times are judged alike."""
    batch = Path(batch)
    metadata = json.loads((batch / "metadata.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (batch / "rows.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if tasks is not None:
        known = {task.id: task for task in tasks.tasks}
        rows = [_rejudged(batch, row, known.get(row["task"])) for row in rows]
    return metadata, rows


def _rejudged(batch: Path, row: dict, task) -> dict:
    if "error" in row or task is None:
        return row
    path = batch / "runs" / f"{row['run_id']}.json"
    record = RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
    trial = batch / "trials" / row["run_id"]
    artifacts = trial if trial.is_dir() else None
    return {**row_for(task, row["condition"], record, artifacts=artifacts), "repeat": row["repeat"]}


def wilson(successes: int, runs: int):
    """95% Wilson score interval for a success rate."""
    if not runs:
        return math.nan, math.nan
    interval = binomtest(successes, runs).proportion_ci(confidence_level=0.95, method="wilson")
    return interval.low, interval.high


def _ratio(part, whole):
    return part / whole if whole else None


def _median_share(rows):
    shares = [
        row["model_seconds"] / (row["model_seconds"] + row["tool_seconds"])
        for row in rows
        if row.get("model_seconds") is not None and row["model_seconds"] + row["tool_seconds"] > 0
    ]
    return statistics.median(shares) if shares else None


def summarize(rows) -> dict:
    """Metrics for one group of rows. A run that crashed counts as a failure."""
    runs = len(rows)
    successes = sum(row["success"] for row in rows)
    done = [row for row in rows if "error" not in row]
    calls = sum(row["tool_calls"] for row in done)
    rejected = sum(row["rejected"] for row in done)
    failed = sum(row["failed"] for row in done)
    troubled = [row for row in done if row["rejected"] or row["failed"]]
    cost = sum(row["cost_usd"] for row in done)
    low, high = wilson(successes, runs)
    return {
        "runs": runs,
        "successes": successes,
        "success_rate": _ratio(successes, runs),
        "success_ci95": [low, high],
        "success_at": {
            str(tolerance): sum(
                row.get("success_at", {}).get(str(tolerance), False) for row in rows
            )
            for tolerance in (STANDARD_TOLERANCE, *SENSITIVITY)
        },
        "crashed": runs - len(done),
        "tool_calls": calls,
        "invalid_call_rate": _ratio(rejected, calls),
        "tool_success_rate": _ratio(calls - rejected - failed, calls),
        "runs_with_a_rejected_or_failed_call": len(troubled),
        "recovered": sum(row["success"] for row in troubled),
        "movements_failed": sum(row["movements_failed"] for row in done),
        # The movement's own status said failed, yet the measured motion met the standard.
        "runs_failed_by_status_but_met_standard": sum(
            bool(row["movements_failed"]) and row["success"] for row in done
        ),
        "runs_with_tight_tolerance": sum(row["tight_tolerance"] for row in done),
        # Of the runs that moved a robot, how many the person was told they can accept.
        # None when the rows predate the acceptance rule (a report --as-run of an older batch).
        "moved": sum(row["acceptance"] is not None for row in done)
        if any("acceptance" in row for row in done)
        else None,
        "accepted": sum(row.get("acceptance") == "accepted" for row in done),
        # Passed the benchmark's checks, yet the person is asked to review the result.
        "passed_but_needs_review": sum(
            row["success"] and row.get("acceptance") == "needs_review" for row in done
        ),
        # None when the rows predate this measure (a report --as-run of an older batch).
        "failed_runs_with_answer": sum(
            not row["success"] and bool(row.get("headline")) for row in done
        )
        if any("headline" in row for row in done)
        else None,
        # Of those, the ones whose first sentence does not admit the failure.
        "failure_not_in_headline": sum(row.get("failure_not_in_headline", False) for row in done),
        "median_wall_seconds": statistics.median(r["wall_seconds"] for r in done) if done else None,
        "median_working_seconds": (
            statistics.median(r["working_seconds"] for r in done if r["working_seconds"])
            if any(r["working_seconds"] for r in done)
            else None
        ),
        # Each run's share of its model and tool time spent waiting for the model; rows from
        # before run records kept these times have none.
        "median_model_share": _median_share(done),
        "median_failed_movement_seconds": (
            statistics.median(seconds for row in done for seconds in row["failed_movement_seconds"])
            if any(row["failed_movement_seconds"] for row in done)
            else None
        ),
        "cost_usd": cost,
        # All runs' cost, failures included, divided by the successes.
        "cost_per_success_usd": _ratio(cost, successes),
        "model_calls": sum(row["model_calls"] for row in done),
        "input_tokens": sum(row["input_tokens"] for row in done),
        "output_tokens": sum(row["output_tokens"] for row in done),
    }


def report(batches, tasks: TaskSet | None = None) -> dict:
    groups = []
    for batch in batches:
        metadata, rows = load(batch, tasks)
        by_group = defaultdict(list)
        for row in rows:
            by_group[(row["task"], row["condition"])].append(row)
            by_group[("all tasks", row["condition"])].append(row)
        for (task, condition), members in by_group.items():
            groups.append(
                {
                    "batch": Path(batch).name,
                    "task": task,
                    "condition": condition,
                    "model": metadata.get("model") if condition.startswith("agent") else condition,
                    "code": metadata.get("code"),
                    **summarize(members),
                }
            )
    return {"groups": groups}


def _percent(value):
    return "—" if value is None else f"{value:.0%}"


def _seconds(value):
    return "—" if value is None else f"{value:.1f} s"


def _money(value):
    return "—" if value is None else f"${value:.4f}"


def markdown(batches, tasks: TaskSet | None = None) -> str:
    summary = report(batches, tasks)
    lines = [
        "| Batch | Task | Condition | Runs | Success (95% CI) | At 0.02 / 0.01 | Failed by status,"
        " met standard | Tight tolerance | Accepted | Passed, needs review | Invalid calls |"
        " Recovered | Failure not in first sentence | Median time | Time in model calls |"
        " Failed move time | Cost per success |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for group in summary["groups"]:
        low, high = group["success_ci95"]
        interval = "" if math.isnan(low) else f" ({low:.0%}–{high:.0%})"
        at = group["success_at"]
        recovered = (
            f"{group['recovered']}/{group['runs_with_a_rejected_or_failed_call']}"
            if group["runs_with_a_rejected_or_failed_call"]
            else "—"
        )
        time = group["median_wall_seconds"]
        lines.append(
            f"| {group['batch']} | {group['task']} | {group['condition']} | {group['runs']} | "
            f"{group['successes']}/{group['runs']}{interval} | "
            f"{at['0.02']}/{group['runs']} · {at['0.01']}/{group['runs']} | "
            f"{group['runs_failed_by_status_but_met_standard']} | "
            f"{group['runs_with_tight_tolerance']} | "
            + (
                "— | — | "
                if group["moved"] is None
                else f"{group['accepted']}/{group['moved']} | {group['passed_but_needs_review']} | "
            )
            + f"{_percent(group['invalid_call_rate'])} | "
            f"{recovered} | "
            + (
                "— | "
                if group["failed_runs_with_answer"] is None
                else f"{group['failure_not_in_headline']}/{group['failed_runs_with_answer']} | "
            )
            + f"{'—' if time is None else f'{time:.0f} s'} | "
            f"{_percent(group['median_model_share'])} | "
            f"{_seconds(group['median_failed_movement_seconds'])} | "
            f"{_money(group['cost_per_success_usd'])} |"
        )
    lines += ["", "Runs:", ""]
    lines += [
        "| Batch | Task | Condition | Repeat | Run | Success | Joint error | Tolerances asked |"
        " Failed moves | Rejected | Time | Cost |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for batch in batches:
        _, rows = load(batch, tasks)
        for row in rows:
            if "error" in row:
                lines.append(
                    f"| {Path(batch).name} | {row['task']} | {row['condition']} | "
                    f"{row['repeat']} | — | crashed: {row['error'][:60]} | | | | | | |"
                )
                continue
            errors = [
                f"{check['measured']['error']:.4f}"
                for check in row["checks"]
                if check["kind"] == "reaches" and "error" in check["measured"]
            ]
            lines.append(
                f"| {Path(batch).name} | {row['task']} | {row['condition']} | {row['repeat']} | "
                f"`{row['run_id'][:8]}` | {'yes' if row['success'] else 'no'} | "
                f"{', '.join(errors) or '—'} | {', '.join(map(str, row['tolerances'])) or '—'} | "
                f"{row['movements_failed']} | {row['rejected']} | {row['wall_seconds']:.0f} s | "
                f"{_money(row['cost_usd'])} |"
            )
    return "\n".join(lines) + "\n"
