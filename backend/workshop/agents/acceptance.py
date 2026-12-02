"""When a person can take a run's movements as they are, and when to check them first.

A run that moved a robot is accepted when every movement reported success, every joint a
movement commanded came to rest within max(0.01, 20% of its move) of the target, and every
moved robot ended within 10° of upright. Anything else needs review. Only measurements are
read: never the model's answer, the run's status, or the tolerance a movement asked for.

It judges whether the robot did what it was commanded, not whether the commands were the
right ones for the request: a return to where a joint rested, when the person meant the target
it held, is accepted here and failed by the benchmark's task checks.

Why these numbers: a movement succeeds within its own tolerance, 0.03 joint units unless the
client asks otherwise. On a short move that lets a joint stop far short and still succeed: in
the saved benchmark runs, Go2 hip reaches of 0.05 and 0.08 rad passed while ending 0.02-0.03
rad short, up to 45% of the move. Twenty percent of the move bounds that. A joint carrying load
settles a little short of any target, so a move too small for 20% to cover that needs only come
within 0.01 (0.6°). Beyond 10° of tilt a robot is falling or has fallen; a settled Go2 measures
about 2°.
"""

import math

from scipy.spatial.transform import Rotation

from ..scene import EntityState, Snapshot
from .models import Acceptance, AgentRun

FLOOR = 0.01  # joint units: rad, or m for a sliding joint
SHARE = 0.20  # of the commanded move
MAX_TILT_DEGREES = 10.0
LISTED_REASONS = 3
ACCEPTED = "Accepted:"
REVIEW = "Needs review:"


def limit(move: float) -> float:
    """The largest error a joint may end with after a move of this size."""
    return max(FLOOR, SHARE * abs(move))


def tilt_degrees(state: EntityState) -> float:
    """Angle between the body's up axis and vertical."""
    up = Rotation.from_quat(state.quaternion, scalar_first=True).apply((0.0, 0.0, 1.0))
    return math.degrees(math.acos(max(-1.0, min(1.0, up[2]))))


def _position(state: EntityState | None, name: str, field: str = "joints") -> float | None:
    joint = next((j for j in getattr(state, field) if j.name == name), None) if state else None
    return None if joint is None else joint.position


def judge(run: AgentRun, final: Snapshot | None = None) -> Acceptance | None:
    """The verdict on every movement `run` executed; None when it moved nothing.

    A joint's move is measured from where it was last observed before the movement, or from
    the target it held when the scene started if it was never observed. After the movement it
    is measured where the movement's own stage observed it. Uprightness is judged on `final`,
    the world the run left, or else on the last observation of the robot.
    """
    initial = {state.id: state for state in final.scene.initial_states()} if final else {}
    latest: dict[str, EntityState] = {}
    moved: list[str] = []
    reasons: list[str] = []
    movements = 0
    for stage in run.stages:
        seen = stage.observation.robot if stage.observation else None
        action = stage.action
        if action is not None:
            movements += 1
            robot = action.request.entity_id
            before = latest.get(robot)
            after = seen if seen is not None and seen.id == robot else None
            if robot not in moved:
                moved.append(robot)
            if action.status != "succeeded":
                reasons.append(f"a movement of {robot} ended {action.status}")
            for target in action.request.targets:
                reasons.extend(_joint(robot, target, before, after, initial.get(robot)))
        if seen is not None:
            latest[seen.id] = seen
    if not movements:
        return None
    ended = {state.id: state for state in final.entities} if final else latest
    for robot in moved:
        state = ended.get(robot)
        if state is None:
            reasons.append(f"{robot} was not measured at the end")
        elif (tilt := tilt_degrees(state)) > MAX_TILT_DEGREES:
            reasons.append(f"{robot} ended tilted {tilt:.0f}° (limit {MAX_TILT_DEGREES:.0f}°)")
    if reasons:
        listed = "; ".join(reasons[:LISTED_REASONS])
        more = len(reasons) - LISTED_REASONS
        line = f"{REVIEW} {listed}" + (f"; and {more} more." if more > 0 else ".")
        status = "needs_review"
    else:
        plural = "s" if movements != 1 else ""
        line = (
            f"{ACCEPTED} {movements} movement{plural} ended within 20% of each move "
            f"(or {FLOOR:g}) of the target, and the robot is upright."
        )
        status = "accepted"
    return Acceptance(status=status, movements=movements, reasons=tuple(reasons), line=line)


def _joint(robot, target, before, after, initial) -> list[str]:
    position = _position(after, target.name)
    if position is None:
        return [f"{target.name} of {robot} was not measured after its movement"]
    start = _position(before, target.name)
    if start is None:
        start = _position(initial, target.name, "targets")
    move = abs(target.position - start) if start is not None else 0.0
    error = abs(position - target.position)
    allowed = limit(move)
    if error <= allowed:
        return []
    share = f", {error / move:.0%} of its {move:.3f} move" if move else ""
    return [
        f"{target.name} ended {error:.3f} from its {target.position:.3f} target{share} "
        f"(accepted up to {allowed:.3f})"
    ]
