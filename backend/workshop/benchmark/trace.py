"""One saved run, read as a trace: request, each model decision and the tool calls it made,
what the person was shown, the benchmark's checks, and the measured final state.

Everything comes from the run record; nothing is called and no physics runs. Tool calls the
model made in one reply share its step, in the order they ran.
"""

import json
import os
from pathlib import Path

from ..agents import acceptance
from ..agents.models import RunRecord
from .checks import judge, succeeded
from .runner import ROOT
from .tasks import TaskSet, load_tasks

# Identifiers every movement repeats; the trace names the robot instead.
HIDDEN_ARGUMENTS = frozenset({"scene_id", "scene_version", "episode"})
ARGUMENT_CHARACTERS = 110


def _cell(text) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def arguments(values: dict) -> str:
    """A tool call's arguments, short enough for a table cell."""
    parts = []
    for key, value in values.items():
        if key in HIDDEN_ARGUMENTS:
            continue
        if key == "targets" and isinstance(value, list):
            value = ", ".join(
                f"{t.get('name')}→{t.get('position')}" if isinstance(t, dict) else str(t)
                for t in value
            )
            parts.append(value)
            continue
        parts.append(f"{key}={json.dumps(value) if not isinstance(value, str) else value}")
    text = " ".join(parts)
    return text if len(text) <= ARGUMENT_CHARACTERS else text[: ARGUMENT_CHARACTERS - 1] + "…"


def _call(call) -> str:
    seconds = (call.finished_at - call.started_at).total_seconds()
    text = f"{seconds:.1f} s · {call.input_tokens:,} in / {call.output_tokens:,} out"
    if call.cost_usd:
        text += f" · ${call.cost_usd:.4f}"
    if call.retry:
        text += " · retry"
    return text


def steps(record: RunRecord) -> list[tuple[str, ...]]:
    """(step, model call, stage, tool call, status, result) rows, in the order they happened.
    The stage is the key the checks and the acceptance line name."""
    run = record.run
    stages = list(run.stages)
    rows = []
    if not run.model_calls:  # a scripted run: tools only
        for number, stage in enumerate(stages, 1):
            rows.append((str(number), "scripted", *_tool(stage)))
        return rows
    for number, call in enumerate(run.model_calls, 1):
        taken, stages = stages[: len(call.tool_calls)], stages[len(call.tool_calls) :]
        if call.error:
            rows.append((str(number), _call(call), "", "", "error", _cell(call.error)[:160]))
        elif not taken:
            rows.append((str(number), _call(call), "", "(answer)", call.finish_reason or "", ""))
        for index, stage in enumerate(taken):
            rows.append((str(number) if not index else "", _call(call) if not index else "",
                         *_tool(stage)))  # fmt: skip
    for stage in stages:  # never expected: the record lists more tools than calls made
        rows.append(("", "", *_tool(stage)))
    return rows


def _tool(stage) -> tuple[str, str, str, str]:
    values = stage.arguments
    if values is None and stage.action is not None:  # the scripted check calls no tool
        values = stage.action.request.model_dump(mode="json", include={"targets", "tolerance"})
    call = f"`{stage.title}` {arguments(values or {})}".strip()
    return stage.key, _cell(call), stage.status, _cell(stage.message)


def _request(run) -> str:
    prompt = getattr(run.request, "prompt", None)
    if prompt is not None:
        return f'"{_cell(prompt)}"'
    # The scripted check: a fixed reach of one Go2 hip and its return, no model.
    return f"the scripted `{run.profile}` profile, target {run.request.target} rad"


def _task(path: Path, run_id: str):
    rows = path.parent.parent / "rows.jsonl"
    if not rows.is_file():
        return None, None
    for line in rows.read_text(encoding="utf-8").splitlines():
        if line.strip() and (row := json.loads(line)).get("run_id") == run_id:
            return row.get("task"), row.get("condition")
    return None, None


def final_state(record: RunRecord) -> list[str]:
    """Each moved robot's tilt and, for every joint a movement commanded, where it ended."""
    run, final = record.run, record.final_state
    commanded: dict[str, dict[str, float]] = {}
    for stage in run.stages:
        if stage.action is not None:
            targets = commanded.setdefault(stage.action.request.entity_id, {})
            for target in stage.action.request.targets:
                targets[target.name] = target.position
    entities = {state.id: state for state in final.entities} if final else {}
    lines = []
    for robot, targets in commanded.items():
        state = entities.get(robot)
        if state is None:
            lines.append(f"- `{robot}`: not measured at the end.")
            continue
        joints = {joint.name: joint.position for joint in state.joints}
        lines.append(f"- `{robot}`: tilt {acceptance.tilt_degrees(state):.1f}°.")
        for name, target in targets.items():
            if name in joints:
                lines.append(
                    f"  - {name} at {joints[name]:.4f}, last commanded {target:.4f} "
                    f"(error {abs(joints[name] - target):.4f})."
                )
    return lines


def markdown(path: Path, tasks: TaskSet | None = None, link_from: Path | None = None) -> str:
    """The trace of the run record at `path`, as Markdown; its link is relative to
    `link_from`, the folder of the document it goes in, or else as given."""
    path = Path(path)
    link = Path(os.path.relpath(path.resolve(), link_from)) if link_from else path
    record = RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
    run = record.run
    task_id, condition = _task(path, str(run.id))
    finished = run.finished_at or run.created_at
    title = f"### Run `{str(run.id)[:8]}`"
    if task_id:
        title += f": `{task_id}` ({condition})"
    # Judged again with the current rule, like the checks; the status says only how it ended.
    verdict = acceptance.judge(run, record.final_state)
    lines = [
        title,
        "",
        f"- Request: {_request(run)}",
        f"- Model: {run.model or 'none'} · status `{run.status}` · outcome "
        f"`{acceptance.outcome(run, verdict)}` · {len(run.model_calls)} model "
        f"calls · {len(run.stages)} tool calls · ${run.spent_usd or 0:.4f} · "
        f"{(finished - run.created_at).total_seconds():.1f} s",
        f"- Record: [{path.name}]({link.as_posix()})",
        "",
        "| Step | Model call | Stage | Tool call | Status | Result |",
        "|---|---|---|---|---|---|",
        *(f"| {' | '.join(row)} |" for row in steps(record)),
        "",
    ]
    if run.model_response:
        lines += ["**Answer:**", "", *(f"> {line}" for line in run.model_response.splitlines())]
        lines.append("")
    lines += [f"**Run message:** {_cell(run.message)}", ""]
    if verdict is not None:
        lines += [f"**Acceptance line:** {verdict.line}", ""]
    task = None
    if task_id:
        tasks = tasks or load_tasks(ROOT / "eval" / "tasks.json")
        task = next((t for t in tasks.tasks if t.id == task_id), None)
    if task is not None:
        results = judge(task, record)
        lines += [
            f"**Task checks** (measured state): {'passed' if succeeded(results) else 'failed'}",
            "",
            "| Check | Required | Passed | Detail |",
            "|---|---|---|---|",
            *(
                f"| {r.kind} | {'yes' if r.required else 'no'} | {'yes' if r.passed else 'no'} "
                f"| {_cell(r.detail)} |"
                for r in results
            ),
            "",
        ]
    if state := final_state(record):
        lines += ["**Final state:**", "", *state, ""]
    return "\n".join(lines)
