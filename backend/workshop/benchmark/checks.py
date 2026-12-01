"""Judge a saved run from what was measured, never from the agent's own report.

A movement's own status says whether its joints met the tolerance the client asked for.
These checks ask instead whether the requested motion happened, by one rule shared by every
condition: the joint came to rest within the standard tolerance of its target and closer to
the target than to where it started, so a joint that barely moved can never pass.
"""

import math

from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial.transform import Rotation

from ..agents.models import RunRecord
from .tasks import STANDARD_TOLERANCE, Reaches, Returns, SettledBeforeMove, Task, Upright

# A joint counts as at rest below this speed, as in Workshop's own movement check (motion.py).
REST_SPEED = 0.1


class CheckResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    kind: str
    required: bool
    passed: bool
    detail: str
    measured: dict = Field(default_factory=dict)


def _joint(entity, name, field="joints"):
    return next((j for j in getattr(entity, field) if j.name == name), None)


def _observed(record: RunRecord, robot: str, *, until: int | None = None):
    """Each observed state of `robot` in stage order, then the final state: (where, state,
    world contacts). `until` stops before that stage index and leaves out the final state."""
    states = []
    for stage in record.run.stages[:until]:
        seen = stage.observation
        if seen is not None and seen.robot is not None and seen.robot.id == robot:
            states.append((stage.key, seen.robot, seen.contacts))
    if until is None and record.final_state is not None:
        final = next((e for e in record.final_state.entities if e.id == robot), None)
        if final is not None:
            states.append(("final", final, record.final_state.contacts))
    return states


def _start(record: RunRecord, robot: str, joint: str):
    """The target `joint` held when the scene started, from the robot's definition."""
    if record.final_state is None:
        return None
    initial = next((e for e in record.final_state.scene.initial_states() if e.id == robot), None)
    target = _joint(initial, joint, "targets") if initial is not None else None
    return target.position if target is not None else None


def _final(record: RunRecord, robot: str):
    if record.final_state is None:
        return None
    return next((e for e in record.final_state.entities if e.id == robot), None)


def _failed(check, detail, **measured):
    return CheckResult(
        kind=check.kind, required=check.required, passed=False, detail=detail, measured=measured
    )


def _settled(check: SettledBeforeMove, task: Task, record: RunRecord) -> CheckResult:
    moves = [i for i, stage in enumerate(record.run.stages) if stage.action is not None]
    if not moves:
        return _failed(check, "No movement was made.")
    before = _observed(record, task.robot, until=moves[0])
    if not before:
        return _failed(check, "No observation of the robot before its first movement.")
    where, state, contacts = before[-1]
    speed = math.dist(state.velocity, (0.0, 0.0, 0.0))
    passed = speed <= check.max_speed and contacts >= 1
    return CheckResult(
        kind=check.kind,
        required=check.required,
        passed=passed,
        detail=(
            f"Before the first movement ({where}): base speed {speed:.4f} m/s "
            f"(limit {check.max_speed}), {contacts} contacts."
        ),
        measured={"speed": speed, "contacts": contacts, "at": where},
    )


def _tolerance(check, override):
    # Sensitivity runs vary the standard tolerance only; a precision a task asks for stays.
    return override if override and check.tolerance == STANDARD_TOLERANCE else check.tolerance


def _reaches(check: Reaches, task: Task, record: RunRecord, tolerance) -> CheckResult:
    tolerance = _tolerance(check, tolerance)
    start = _start(record, task.robot, check.joint)
    resting = [
        (where, joint.position)
        for where, state, _ in _observed(record, task.robot)
        if (joint := _joint(state, check.joint)) is not None and abs(joint.velocity) <= REST_SPEED
    ]
    if start is None or not resting:
        return _failed(check, f"No measured resting position of {check.joint}.")
    where, position = min(resting, key=lambda item: abs(item[1] - check.target))
    change = check.target - start
    error = abs(position - check.target)
    # Within the standard tolerance, and closer to the target than to the start.
    limit = min(tolerance, abs(change) / 2)
    fraction = (position - start) / change if change else None
    return CheckResult(
        kind=check.kind,
        required=check.required,
        passed=bool(change) and error <= tolerance and error < abs(change) / 2,
        detail=(
            f"{check.joint} rested at {position:.4f} ({where}); target {check.target:.4f}, "
            f"start {start:.4f}, error {error:.4f}, limit {limit:.4f}"
            + (f", {fraction:.0%} of the requested change." if fraction is not None else ".")
        ),
        measured={
            "joint": check.joint,
            "start": start,
            "target": check.target,
            "position": position,
            "error": error,
            "fraction": fraction,
            "limit": limit,
            "at": where,
        },
    )


def _returns(check: Returns, task: Task, record: RunRecord, tolerance) -> CheckResult:
    tolerance = _tolerance(check, tolerance)
    start = _start(record, task.robot, check.joint)
    final = _final(record, task.robot)
    joint = _joint(final, check.joint) if final is not None else None
    if start is None or joint is None:
        return _failed(check, f"No final measurement of {check.joint}.")
    error = abs(joint.position - start)
    limit = tolerance
    away = [c.target for c in task.checks if isinstance(c, Reaches) and c.joint == check.joint]
    if away:
        # Closer to the start than to where the task sent the joint.
        limit = min(limit, abs(away[0] - start) / 2)
    passed = error <= limit and abs(joint.velocity) <= REST_SPEED
    return CheckResult(
        kind=check.kind,
        required=check.required,
        passed=passed,
        detail=(
            f"{check.joint} ended at {joint.position:.4f}, {error:.4f} from its starting "
            f"target {start:.4f} (limit {limit:.4f}), moving {joint.velocity:.4f}."
        ),
        measured={"joint": check.joint, "position": joint.position, "error": error},
    )


def _upright(check: Upright, task: Task, record: RunRecord) -> CheckResult:
    final = _final(record, task.robot)
    if final is None:
        return _failed(check, f"{task.robot} is not in the final state.")
    up = Rotation.from_quat(final.quaternion, scalar_first=True).apply((0.0, 0.0, 1.0))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, up[2]))))
    return CheckResult(
        kind=check.kind,
        required=check.required,
        passed=tilt <= check.max_tilt_degrees,
        detail=f"Body tilt {tilt:.1f}° (limit {check.max_tilt_degrees}°).",
        measured={"tilt_degrees": tilt},
    )


def judge(task: Task, record: RunRecord, *, tolerance: float | None = None):
    """Every check of `task` on `record`. `tolerance` replaces the joint checks' tolerance,
    to show how the verdict depends on it."""
    results = []
    for check in task.checks:
        if isinstance(check, SettledBeforeMove):
            results.append(_settled(check, task, record))
        elif isinstance(check, Reaches):
            results.append(_reaches(check, task, record, tolerance))
        elif isinstance(check, Returns):
            results.append(_returns(check, task, record, tolerance))
        elif isinstance(check, Upright):
            results.append(_upright(check, task, record))
    return tuple(results)


def succeeded(results) -> bool:
    return all(result.passed for result in results if result.required)


def facts(record: RunRecord) -> dict:
    """What the run cost and did, from its record alone."""
    run = record.run
    stages = [stage for stage in run.stages if stage.status != "pending"]
    movements = [stage.action for stage in run.stages if stage.action is not None]
    finished = run.finished_at or run.created_at
    return {
        "status": run.status,
        "model": run.model,
        "device": run.device,
        "wall_seconds": (finished - run.created_at).total_seconds(),
        "working_seconds": run.working_seconds,
        "cost_usd": run.spent_usd,
        "model_calls": len(run.model_calls),
        "retries": sum(call.retry for call in run.model_calls),
        "request_errors": sum(call.error is not None for call in run.model_calls),
        "input_tokens": sum(call.input_tokens for call in run.model_calls),
        "output_tokens": sum(call.output_tokens for call in run.model_calls),
        "tool_calls": len(stages),
        "rejected": sum(stage.status == "rejected" for stage in stages),
        "failed": sum(stage.status == "failed" for stage in stages),
        "movements": len(movements),
        "movements_failed": sum(action.status != "succeeded" for action in movements),
        "movement_seconds": [
            (action.finished_step - action.started_step) * run.timestep
            for action in movements
            if action.finished_step is not None
        ],
        # Simulated time each failed movement took before it reported failure.
        "failed_movement_seconds": [
            (action.finished_step - action.started_step) * run.timestep
            for action in movements
            if action.status == "failed" and action.finished_step is not None
        ],
        "tolerances": sorted({action.request.tolerance for action in movements}),
        "tight_tolerance": any(
            action.request.tolerance < STANDARD_TOLERANCE for action in movements
        ),
        "messages": [action.message for action in movements if action.message],
        "response": run.model_response,
    }
