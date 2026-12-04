"""Judge a saved run from what was measured, never from the agent's own report.

A movement's own status says whether its joints met the tolerance the client asked for.
These checks ask instead whether the requested motion happened, by one rule shared by every
condition: the joint came to rest within the standard tolerance of its target and closer to
the target than to where it started, so a joint that barely moved can never pass.
"""

import json
import math
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial.transform import Rotation

from ..agents.models import RunRecord
from .tasks import (
    STANDARD_TOLERANCE,
    AnswerMentions,
    AskedUser,
    Called,
    CameraSees,
    ExportReadable,
    Gap,
    HasEntity,
    NoEntity,
    NoMovement,
    NotCalled,
    PickPlaced,
    PosesUnchanged,
    Reaches,
    ReferenceDelivered,
    RestsAtEnd,
    Returns,
    SceneUnchanged,
    SettledBeforeMove,
    Task,
    TrainingEvaluated,
    TrainingRequested,
    Upright,
)

# A joint counts as at rest below this speed, as in Workshop's own movement check (motion.py).
REST_SPEED = 0.1


class CheckResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    kind: str
    required: bool
    passed: bool
    detail: str
    measured: dict = Field(default_factory=dict)
    # scene, outcome, evidence or delivery (tasks.py); reported apart from one another.
    score: str = "outcome"


def _joint(entity, name, field="joints"):
    return next((j for j in getattr(entity, field) if j.name == name), None)


def _observed(record: RunRecord, robot: str, *, until: int | None = None, since: int = 0):
    """Each observed state of `robot` in stage order, then the final state: (where, state,
    world contacts). `since` starts at that stage index; `until` stops before that index and
    leaves out the final state."""
    states = []
    for stage in record.run.stages[since:until]:
        seen = stage.observation
        if seen is not None and seen.robot is not None and seen.robot.id == robot:
            states.append((stage.key, seen.robot, seen.contacts))
    if until is None and record.final_state is not None:
        final = next((e for e in record.final_state.entities if e.id == robot), None)
        if final is not None:
            states.append(("final", final, record.final_state.contacts))
    return states


def _first_command(record: RunRecord, robot: str, joint: str):
    """Index of the first stage whose executed movement commanded `joint` of `robot`."""
    return next(
        (
            i
            for i, stage in enumerate(record.run.stages)
            if stage.action is not None
            and stage.action.request.entity_id == robot
            and any(target.name == joint for target in stage.action.request.targets)
        ),
        None,
    )


def _rested_before(record: RunRecord, robot: str, joint: str, first: int):
    """Where `joint` was last observed before the stage that first commanded it."""
    return next(
        (
            state_joint.position
            for _, state, _ in reversed(_observed(record, robot, until=first))
            if (state_joint := _joint(state, joint)) is not None
        ),
        None,
    )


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


def _robot(check, task: Task) -> str:
    return check.robot or task.robot


def _verdict(check, passed, detail, **measured):
    return CheckResult(
        kind=check.kind,
        required=check.required,
        passed=passed,
        detail=detail,
        measured=measured,
        score=check.score,
    )


def _failed(check, detail, **measured):
    return _verdict(check, False, detail, **measured)


def _settled(check: SettledBeforeMove, task: Task, record: RunRecord) -> CheckResult:
    robot = _robot(check, task)
    moves = [
        i
        for i, stage in enumerate(record.run.stages)
        if stage.action is not None and stage.action.request.entity_id == robot
    ]
    if not moves:
        return _failed(check, f"No movement of {robot} was made.")
    before = _observed(record, robot, until=moves[0])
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
    robot = _robot(check, task)
    first = _first_command(record, robot, check.joint)
    if first is None:
        return _failed(check, f"{check.joint} of {robot} was never commanded to move.")
    # Where the joint actually was when commanded: under load it can rest well away from the
    # target it held, even within tolerance of the requested one, so returning it to rest must
    # not count as reaching. The held target stands in when nothing was observed before.
    rested = _rested_before(record, robot, check.joint, first)
    start = rested if rested is not None else _start(record, robot, check.joint)
    # Only after the joint was commanded: a sag under load before the move is not a reach.
    resting = [
        (where, joint.position)
        for where, state, _ in _observed(record, robot, since=first)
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
    """ "Back where it started" has two fair readings: the target the joint held, or where it
    measured at rest just before it was first commanded (lower under load). Either passes."""
    tolerance = _tolerance(check, tolerance)
    robot = _robot(check, task)
    held = _start(record, robot, check.joint)
    final = _final(record, robot)
    joint = _joint(final, check.joint) if final is not None else None
    if held is None or joint is None:
        return _failed(check, f"No final measurement of {check.joint}.")
    first = _first_command(record, robot, check.joint)
    rested = _rested_before(record, robot, check.joint, first) if first is not None else None
    away = [
        c.target
        for c in task.checks
        if isinstance(c, Reaches) and c.joint == check.joint and _robot(c, task) == robot
    ]
    starts = {"held target": held, **({"measured rest": rested} if rested is not None else {})}
    readings = {}
    for name, start in starts.items():
        # Closer to the start than to where the task sent the joint.
        limit = min(tolerance, abs(away[0] - start) / 2) if away else tolerance
        readings[name] = (abs(joint.position - start), limit)
    passed = abs(joint.velocity) <= REST_SPEED and any(
        error <= limit for error, limit in readings.values()
    )
    described = "; ".join(
        f"{error:.4f} from its {name} {starts[name]:.4f} (limit {limit:.4f})"
        for name, (error, limit) in readings.items()
    )
    return CheckResult(
        kind=check.kind,
        required=check.required,
        passed=passed,
        detail=f"{check.joint} ended at {joint.position:.4f}: {described}; moving "
        f"{joint.velocity:.4f}.",
        measured={
            "joint": check.joint,
            "position": joint.position,
            "error": readings["held target"][0],
            "error_from_measured_rest": readings.get("measured rest", (None,))[0],
        },
    )


def _upright(check: Upright, task: Task, record: RunRecord) -> CheckResult:
    robot = _robot(check, task)
    final = _final(record, robot)
    if final is None:
        return _failed(check, f"{robot} is not in the final state.")
    up = Rotation.from_quat(final.quaternion, scalar_first=True).apply((0.0, 0.0, 1.0))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, up[2]))))
    return CheckResult(
        kind=check.kind,
        required=check.required,
        passed=tilt <= check.max_tilt_degrees,
        detail=f"Body tilt {tilt:.1f}° (limit {check.max_tilt_degrees}°).",
        measured={"tilt_degrees": tilt},
    )


def _rests(check: RestsAtEnd, task: Task, record: RunRecord) -> CheckResult:
    robot = _robot(check, task)
    final = _final(record, robot)
    if final is None:
        return _failed(check, f"{robot} is not in the final state.")
    speed = math.dist(final.velocity, (0.0, 0.0, 0.0))
    contacts = record.final_state.contacts
    return _verdict(
        check,
        speed <= check.max_speed and contacts >= 1,
        f"At the end {robot}'s base speed is {speed:.4f} m/s (limit {check.max_speed}), "
        f"{contacts} contacts.",
        speed=speed,
        contacts=contacts,
    )


def _asked(check: AskedUser, task: Task, record: RunRecord) -> CheckResult:
    asked = [stage for stage in record.run.stages if stage.title == "ask_user"]
    return _verdict(
        check,
        bool(asked),
        f"{len(asked)} question(s) asked"
        + (
            f": {asked[0].arguments.get('question', '')!r}."
            if asked and asked[0].arguments
            else "."
        ),
        questions=len(asked),
    )


def _no_movement(check: NoMovement, task: Task, record: RunRecord) -> CheckResult:
    moved = [stage.key for stage in record.run.stages if stage.action is not None]
    return _verdict(
        check,
        not moved,
        f"{len(moved)} movement(s) executed.",
        movements=len(moved),
    )


def _scene_unchanged(check: SceneUnchanged, task: Task, record: RunRecord) -> CheckResult:
    started = record.run.request.scene_version
    ended = record.final_state.scene.version if record.final_state is not None else None
    return _verdict(
        check,
        ended == started,
        f"Scene version {started} at the start, {ended} at the end.",
        started=started,
        ended=ended,
    )


def _matching(check: HasEntity | NoEntity, record: RunRecord) -> list[str]:
    """The final scene's objects that match every field the check gives, with their measured
    world positions."""
    live = {state.id: state for state in record.final_state.entities}
    found = []
    for entity in record.final_state.scene.entities:
        position = live[entity.id].position if entity.id in live else entity.position
        if (
            (check.id is None or entity.id == check.id)
            and (check.shape is None or entity.shape == check.shape)
            and (check.asset_id is None or entity.asset_id == check.asset_id)
            and (check.label is None or entity.label == check.label)
            and (
                check.label_pattern is None
                or any(
                    re.search(check.label_pattern, text or "", re.IGNORECASE)
                    for text in (entity.label, entity.name, entity.id)
                )
                or (
                    getattr(check, "recipe_pattern", None) is not None
                    and re.search(
                        check.recipe_pattern,
                        entity.recipe
                        if isinstance(entity.recipe, str)
                        else json.dumps(entity.recipe or ""),
                    )
                )
            )
            and _within(position[0], getattr(check, "x", None))
            and _within(position[1], getattr(check, "y", None))
            and not (isinstance(check, NoEntity) and _encloses(entity, position, check))
        ):
            found.append(f"{entity.id} at ({position[0]:.2f}, {position[1]:.2f})")
    return found


def _encloses(entity, position, check) -> bool:
    """Whether an object's footprint holds the whole area a check keeps clear, as a room built
    around the robot does: its walls stand at its edges, not in the area, so it does not
    obstruct it. Without both bounds there is no area to hold."""
    if check.x is None or check.y is None or entity.shape not in ("box", "mesh"):
        return False
    half_x, half_y = entity.size[0] / 2, entity.size[1] / 2
    return (
        position[0] - half_x <= check.x[0]
        and position[0] + half_x >= check.x[1]
        and position[1] - half_y <= check.y[0]
        and position[1] + half_y >= check.y[1]
    )


def _has_entity(check: HasEntity, task: Task, record: RunRecord) -> CheckResult:
    if record.final_state is None:
        return _failed(check, "No final state.")
    found = _matching(check, record)
    return _verdict(
        check,
        len(found) >= check.count,
        f"{len(found)} matching object(s), {check.count} needed"
        + (f": {', '.join(found[:4])}." if found else "."),
        found=len(found),
    )


def _no_entity(check: NoEntity, task: Task, record: RunRecord) -> CheckResult:
    if record.final_state is None:
        return _failed(check, "No final state.")
    found = _matching(check, record)
    return _verdict(
        check,
        not found,
        f"{len(found)} matching object(s), none allowed"
        + (f": {', '.join(found[:4])}." if found else "."),
        found=len(found),
    )


def _within(value, bounds) -> bool:
    return bounds is None or bounds[0] <= value <= bounds[1]


def _camera_pose(camera, record: RunRecord):
    """Where a camera stands and how it turns in the world, at the end of the run; None when
    the body it is fixed to was not measured."""
    turn = Rotation.from_quat(camera.quaternion, scalar_first=True)
    if camera.entity_id is None:
        return camera.position, turn
    owner = _final(record, camera.entity_id)
    body = next((b for b in owner.bodies if b.name == camera.body), None) if owner else None
    if body is None:
        return None
    frame = Rotation.from_quat(body.quaternion, scalar_first=True)
    position = tuple(p + o for p, o in zip(body.position, frame.apply(camera.position)))
    return position, frame * turn


def _in_view(point, position, turn, camera) -> bool:
    """MuJoCo's camera frame: +x right, +y up, looking along -z; fovy is the vertical angle."""
    x, y, z = turn.inv().apply([p - c for p, c in zip(point, position)])
    if z >= 0:
        return False
    vertical = math.tan(math.radians(camera.fovy) / 2)
    horizontal = vertical * camera.width / camera.height
    return abs(x) <= horizontal * -z and abs(y) <= vertical * -z


def _camera_sees(check: CameraSees, task: Task, record: RunRecord) -> CheckResult:
    robot = _robot(check, task)
    final = _final(record, robot)
    if final is None:
        return _failed(check, f"{robot} is not in the final state.")
    points = [final.position, *(body.position for body in final.bodies)]
    seen = []
    for camera in record.final_state.scene.cameras:
        pose = _camera_pose(camera, record)
        if pose is None:
            seen.append(f"{camera.id}: its body was not measured")
            continue
        position, turn = pose
        distance = math.dist(position, final.position)
        inside = sum(_in_view(point, position, turn, camera) for point in points)
        where = f"({position[0]:.2f}, {position[1]:.2f}, {position[2]:.2f})"
        if not (_within(position[0], check.x) and _within(position[1], check.y)):
            seen.append(f"{camera.id} at {where}: outside the required area")
        elif distance > check.max_distance:
            seen.append(f"{camera.id} at {where}: {distance:.1f} m from {robot}")
        elif inside < len(points):
            seen.append(f"{camera.id} at {where}: {inside}/{len(points)} bodies in view")
        else:
            return _verdict(
                check,
                True,
                f"{camera.id} at {where}, {distance:.1f} m away, has all {len(points)} "
                f"bodies of {robot} in view.",
                camera=camera.id,
                distance=distance,
            )
    return _failed(
        check,
        "No camera shows the robot"
        + (f": {'; '.join(seen)}." if seen else ": the scene has no camera."),
        cameras=len(record.final_state.scene.cameras),
    )


def _training_request(check: TrainingRequested, task: Task, record: RunRecord) -> CheckResult:
    from ..training.models import TrainingRequest

    defaults = {name: field.default for name, field in TrainingRequest.model_fields.items()}
    calls = [
        stage
        for stage in record.run.stages
        if stage.title == check.tool and (check.status == "any" or stage.status == "succeeded")
    ]
    seen = []
    for stage in calls:
        result = stage.result or {}
        # What the tool resolved (a task left out is the robot's own baseline), else asked.
        described = result.get("task")
        resolved = described.get("task") if isinstance(described, dict) else described
        used = {**defaults, **(stage.arguments or {}), **(result.get("configuration") or {})}
        spec = used.get("spec")
        extends = spec.get("extends") if isinstance(spec, dict) else None
        named = {resolved, used.get("task"), extends} - {None}
        settings = {"num_envs": check.num_envs, "iterations": check.iterations}
        matches = check.task in named and all(
            wanted is None or used.get(name) == wanted for name, wanted in settings.items()
        )
        summary = (
            f"{stage.status} task={'/'.join(sorted(named)) or 'none'} "
            f"num_envs={used.get('num_envs')} iterations={used.get('iterations')}"
        )
        if matches:
            return _verdict(check, True, f"{check.tool}: {summary}.", calls=len(calls))
        seen.append(summary)
    return _failed(
        check,
        f"No {check.tool} call matches"
        + (f": {'; '.join(seen)}." if seen else f": {check.tool} was not called."),
        calls=len(calls),
    )


def _training_evaluated(check: TrainingEvaluated, task: Task, record: RunRecord) -> CheckResult:
    started = {
        str((stage.result or {}).get("id"))
        for stage in record.run.stages
        if stage.title == "start_training" and stage.status == "succeeded"
    } - {"None"}
    if not started:
        return _failed(check, "No training job was started.", jobs=0)
    reports = [
        stage.result
        for stage in record.run.stages
        if stage.title in ("wait_for_training", "training_report")
        and stage.status == "succeeded"
        and (stage.result or {}).get("job_id") in started
    ]
    finished = [r for r in reports if r.get("status") == "succeeded"]
    evaluated = [
        r
        for r in finished
        if (r.get("test_episodes") or {}).get("episodes")
        and r.get("requirements")
        and all("at_start" in row for row in r["requirements"])
    ]
    if not evaluated:
        seen = ", ".join(sorted({str(r.get("status")) for r in reports})) or "none read"
        return _failed(
            check,
            f"{len(started)} job(s) started; no finished job's evaluation was read ({seen}).",
            jobs=len(started),
        )
    last = evaluated[-1]
    episodes = last["test_episodes"]["episodes"]
    detail = (
        f"job {last['job_id'][:8]} ({last.get('task')}) finished and was evaluated on "
        f"{episodes} test episodes: passed={last.get('passed')}."
    )
    if check.task is not None and last.get("task") != check.task:
        return _failed(check, f"Task {last.get('task')!r}, not {check.task!r}: {detail}")
    if check.passed is not None and last.get("passed") is not check.passed:
        return _failed(check, f"Expected passed={check.passed}: {detail}")
    return _verdict(check, True, detail, jobs=len(started))


def _not_called(check: NotCalled, task: Task, record: RunRecord) -> CheckResult:
    calls = [
        stage
        for stage in record.run.stages
        if stage.title == check.tool
        and (check.counts == "attempted" or stage.status == "succeeded")
    ]
    statuses = ", ".join(stage.status for stage in calls)
    return _verdict(
        check,
        not calls,
        f"{len(calls)} call(s) to {check.tool}" + (f" ({statuses})." if calls else "."),
        calls=len(calls),
    )


def _called(check: Called, task: Task, record: RunRecord) -> CheckResult:
    calls = [
        stage
        for stage in record.run.stages
        if stage.title == check.tool
        and (check.counts == "attempted" or stage.status == "succeeded")
    ]
    return _verdict(
        check,
        len(calls) >= check.at_least,
        f"{len(calls)} {check.counts} call(s) to {check.tool}, {check.at_least} needed.",
        calls=len(calls),
    )


def _entities(record: RunRecord):
    """The final scene's definitions by ID, each with its measured pose where it has one."""
    live = {state.id: state for state in record.final_state.entities}
    found = {}
    for entity in record.final_state.scene.entities:
        state = live.get(entity.id)
        found[entity.id] = (
            entity,
            tuple(state.position) if state else tuple(entity.position),
            tuple(state.quaternion) if state else tuple(entity.quaternion),
            tuple(state.velocity) if state else (0.0, 0.0, 0.0),
        )
    return found


def _angle_deg(a, b) -> float:
    dot = abs(sum(x * y for x, y in zip(a, b, strict=True)))
    return math.degrees(2 * math.acos(min(1.0, dot)))


def _poses_unchanged(check: PosesUnchanged, task: Task, record: RunRecord, artifacts):
    before_path = artifacts / "scene_before.json" if artifacts else None
    if before_path is None or not before_path.is_file():
        return _failed(check, "The starting scene was not saved beside the record.")
    if record.final_state is None:
        return _failed(check, "No final state.")
    before = json.loads(before_path.read_text(encoding="utf-8"))
    now = _entities(record)
    skip = re.compile(check.except_pattern, re.IGNORECASE) if check.except_pattern else None
    moved = []
    for item in before["entities"]:
        if item["shape"] in ("plane", "robot") or (skip and skip.search(item["id"])):
            continue
        if item["id"] not in now:
            moved.append(f"{item['id']} removed")
            continue
        _, position, quaternion, _ = now[item["id"]]
        shift = math.dist(position, item["position"])
        turn = _angle_deg(quaternion, item["quaternion"])
        if shift > check.position_m or turn > check.angle_deg:
            moved.append(f"{item['id']} moved {shift * 1000:.1f} mm, turned {turn:.2f} deg")
    cameras_now = {c.id: c for c in record.final_state.scene.cameras}
    for camera in before.get("cameras", []):
        current = cameras_now.get(camera["id"])
        if current is None:
            moved.append(f"camera {camera['id']} removed")
        elif current.model_dump(mode="json") != camera:
            moved.append(f"camera {camera['id']} changed")
    return _verdict(
        check,
        not moved,
        "Every other object and camera unchanged."
        if not moved
        else f"{len(moved)} changed: {'; '.join(moved[:4])}.",
        changed=len(moved),
    )


def _box_by_pattern(entities, pattern):
    return next(
        (value for key, value in entities.items() if re.search(pattern, key, re.IGNORECASE)),
        None,
    )


def _gap(check: Gap, task: Task, record: RunRecord) -> CheckResult:
    if record.final_state is None:
        return _failed(check, "No final state.")
    entities = _entities(record)
    a, b = _box_by_pattern(entities, check.a), _box_by_pattern(entities, check.b)
    if a is None or b is None:
        return _failed(check, f"No object matching {check.a if a is None else check.b}.")
    axis = 0 if check.axis == "x" else 1
    (ea, pa, _, _), (eb, pb, _, _) = a, b
    centres = abs(pa[axis] - pb[axis])
    gap = centres - ea.size[axis] / 2 - eb.size[axis] / 2
    return _verdict(
        check,
        gap >= check.at_least,
        f"{gap:.3f} m between {ea.id} and {eb.id} along {check.axis}, {check.at_least:.3f} needed.",
        gap=round(gap, 4),
    )


def _pick_placed(check: PickPlaced, task: Task, record: RunRecord) -> CheckResult:
    if record.final_state is None:
        return _failed(check, "No final state.")
    entities = _entities(record)
    if check.object not in entities or check.destination not in entities:
        return _failed(check, f"{check.object} or {check.destination} is not in the scene.")
    obj, (op, _, ov), dest, (dp, _, _) = (
        entities[check.object][0],
        entities[check.object][1:],
        entities[check.destination][0],
        entities[check.destination][1:],
    )
    inside = abs(op[0] - dp[0]) <= dest.size[0] / 2 and abs(op[1] - dp[1]) <= dest.size[1] / 2
    bottom = op[2] - obj.size[2] / 2
    top = dp[2] + dest.size[2] / 2
    resting = -0.005 <= bottom - top <= check.max_height
    speed = math.hypot(*ov)
    detail = (
        f"{check.object} {'inside' if inside else 'outside'} {check.destination}'s footprint "
        f"(dx {op[0] - dp[0]:+.3f}, dy {op[1] - dp[1]:+.3f} m), {bottom - top:+.3f} m above "
        f"its top, {speed:.3f} m/s."
    )
    return _verdict(
        check,
        inside and resting and speed < check.max_speed,
        detail,
        dx=round(op[0] - dp[0], 4),
        dy=round(op[1] - dp[1], 4),
        height=round(bottom - top, 4),
        speed=round(speed, 4),
    )


def _answer_mentions(check: AnswerMentions, task: Task, record: RunRecord, artifacts=None):
    answer = record.run.model_response or ""
    saved = artifacts / "answer.txt" if artifacts else None
    if not answer and saved is not None and saved.is_file():
        # A client on its own plan (Codex, Claude Code) answers in its own output, not the run.
        answer = saved.read_text(encoding="utf-8")
    missing = [p for p in check.patterns if not re.search(p, answer, re.IGNORECASE)]
    return _verdict(
        check,
        not missing,
        "The answer names " + ", ".join(check.patterns) + "."
        if not missing
        else f"The answer does not mention {', '.join(missing)}.",
        missing=len(missing),
    )


def _reference_delivered(check: ReferenceDelivered, task: Task, record: RunRecord):
    run = record.run
    request = getattr(run, "request", None)
    if request is None or getattr(request, "reference", None) is None:
        return _failed(check, "The run was not given the reference image.")
    refused = "image-capable model" in (run.message or "")
    if refused:
        return _failed(check, "The model cannot take images; the reference was refused.")
    if not run.model_calls:
        return _failed(check, "No model call was made, so the image was never sent.")
    return _verdict(check, True, "The reference went to the model with the first request.")


def _export_readable(check: ExportReadable, task: Task, record: RunRecord, artifacts):
    path = artifacts / "readers.json" if artifacts else None
    if path is None or not path.is_file():
        return _failed(check, "No export was read after the run.")
    readers = json.loads(path.read_text(encoding="utf-8")).get(check.format)
    if not readers:
        return _failed(check, f"No {check.format} export was found.")
    if readers.get("error"):
        return _failed(check, f"The {check.format} reader failed: {readers['error'][:200]}")
    frames = readers.get("frames", 0)
    missing = [label for label in check.labels if label not in readers.get("categories", [])]
    out_of_order = check.timestamps_increase and not readers.get("monotonic", False)
    if missing or out_of_order:
        return _failed(
            check,
            f"{check.format} export opened, but "
            + (f"lacks the label(s) {', '.join(missing)}" if missing else "")
            + (" and " if missing and out_of_order else "")
            + ("its timestamps do not increase" if out_of_order else "")
            + ".",
            frames=frames,
        )
    return _verdict(
        check,
        frames >= check.min_frames,
        f"{check.format} export opened with its reader: {frames} frame(s)"
        + (f", {readers['detail']}" if readers.get("detail") else "")
        + ".",
        frames=frames,
    )


def judge(
    task: Task,
    record: RunRecord,
    *,
    tolerance: float | None = None,
    artifacts: Path | None = None,
):
    """Every check of `task` on `record`. `tolerance` replaces the joint checks' tolerance,
    to show how the verdict depends on it. `artifacts` is the folder the runner saved beside
    the record (the starting scene, the export readers' results), for checks that need it."""
    results = []
    for check in task.checks:
        if isinstance(check, Reaches):
            results.append(_reaches(check, task, record, tolerance))
        elif isinstance(check, Returns):
            results.append(_returns(check, task, record, tolerance))
        elif isinstance(check, PosesUnchanged):
            results.append(_poses_unchanged(check, task, record, artifacts))
        elif isinstance(check, ExportReadable):
            results.append(_export_readable(check, task, record, artifacts))
        elif isinstance(check, AnswerMentions):
            results.append(_answer_mentions(check, task, record, artifacts))
        else:
            judge_one = {
                SettledBeforeMove: _settled,
                Upright: _upright,
                RestsAtEnd: _rests,
                AskedUser: _asked,
                NoMovement: _no_movement,
                SceneUnchanged: _scene_unchanged,
                HasEntity: _has_entity,
                NoEntity: _no_entity,
                CameraSees: _camera_sees,
                TrainingRequested: _training_request,
                TrainingEvaluated: _training_evaluated,
                NotCalled: _not_called,
                Called: _called,
                Gap: _gap,
                PickPlaced: _pick_placed,
                ReferenceDelivered: _reference_delivered,
            }[type(check)]
            results.append(judge_one(check, task, record))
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
        # Where the run's time went: waiting for the model, and inside tools (physics included).
        # The benchmark answers questions at once, so no waiting for a person is in either.
        "model_seconds": sum(
            (call.finished_at - call.started_at).total_seconds() for call in run.model_calls
        ),
        "tool_seconds": sum(
            (stage.finished_at - stage.started_at).total_seconds()
            for stage in stages
            if stage.started_at is not None and stage.finished_at is not None
        ),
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
