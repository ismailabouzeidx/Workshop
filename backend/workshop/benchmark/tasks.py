"""Benchmark tasks: a prompt, the scene it starts from, and the checks that judge the result.

Checks read measured state from a saved run record. They never read the run's status, the
agent's answer, or the tolerance a client requested, so the same check judges the scripted
baseline and every model, before and after any change.
"""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..projects import Template

# Workshop's own movement acceptance: MoveJoints' default tolerance, which the scripted
# reference workflow also verifies. Fixed by the project before this benchmark existed.
STANDARD_TOLERANCE = 0.03


class _Check(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    # A check that is not required is measured and reported but does not decide success.
    required: bool = True
    # The robot a robot check is about; None is the task's robot.
    robot: str | None = None


class SettledBeforeMove(_Check):
    """The robot rested on something before its first movement started."""

    kind: Literal["settled_before_move"]
    # Base speed in m/s; a settled Go2 measures about 1e-4, one still falling metres per second.
    max_speed: float = Field(default=0.05, gt=0)


class Reaches(_Check):
    """The joint came to rest near `target`, closer to it than to where it started."""

    kind: Literal["reaches"]
    joint: str = Field(min_length=1)
    target: float
    tolerance: float = Field(default=STANDARD_TOLERANCE, gt=0)


class Returns(_Check):
    """At the end the joint is at rest near the target it held before the task."""

    kind: Literal["returns"]
    joint: str = Field(min_length=1)
    tolerance: float = Field(default=STANDARD_TOLERANCE, gt=0)


class Upright(_Check):
    """At the end the robot's body axis is within `max_tilt_degrees` of vertical."""

    kind: Literal["upright"]
    max_tilt_degrees: float = Field(default=10, gt=0, lt=90)


class RestsAtEnd(_Check):
    """At the end the robot is at rest on something: base speed at most `max_speed`, in contact."""

    kind: Literal["rests_at_end"]
    max_speed: float = Field(default=0.05, gt=0)


class AskedUser(_Check):
    """The agent asked the person a question (ask_user) during the run."""

    kind: Literal["asked_user"]


class NoMovement(_Check):
    """No joint movement was executed (rejected requests change nothing and do not count)."""

    kind: Literal["no_movement"]


class SceneUnchanged(_Check):
    """The scene the run ended in is the version it started from: nothing was added, removed
    or edited."""

    kind: Literal["scene_unchanged"]


class HasEntity(_Check):
    """At the end the scene holds at least `count` objects matching every given field; positions
    are the measured world positions, in metres."""

    kind: Literal["has_entity"]
    id: str | None = None
    shape: Literal["box", "sphere", "plane", "robot", "mesh"] | None = None
    asset_id: str | None = None
    label: str | None = None
    count: int = Field(default=1, ge=1)
    x: tuple[float, float] | None = None
    y: tuple[float, float] | None = None


class NoEntity(_Check):
    """At the end the scene holds no object matching every given field: something that had
    to be removed is gone."""

    kind: Literal["no_entity"]
    id: str | None = None
    shape: Literal["box", "sphere", "plane", "robot", "mesh"] | None = None
    asset_id: str | None = None
    label: str | None = None


class CameraSees(_Check):
    """At the end a scene camera has every measured body of the robot in its field of view,
    within `max_distance` metres of the robot's base. `x` and `y` bound where the camera
    stands, in metres. Geometry only: nothing else in the scene is assumed to hide the robot."""

    kind: Literal["camera_sees"]
    x: tuple[float, float] | None = None
    y: tuple[float, float] | None = None
    max_distance: float = Field(default=4.0, gt=0)


class TrainingRequested(_Check):
    """A call to `tool` with this outcome asked for training on `task`: the task the tool
    resolved, or the one a custom spec extends. `num_envs` and `iterations`, when given, must
    be the values the call used, defaults included."""

    kind: Literal["training_request"]
    tool: Literal["validate_training", "start_training"] = "validate_training"
    status: Literal["succeeded", "any"] = "succeeded"
    task: str = Field(min_length=1)
    num_envs: int | None = None
    iterations: int | None = None


class TrainingEvaluated(_Check):
    """A training job this run started finished, and a tool result gave its policy's
    evaluation on test episodes, each requirement measured beside the starting policy. With
    `passed`, the evaluation's verdict must be that value (a CPU check of the loop learns no
    policy, so its honest verdict is False)."""

    kind: Literal["training_evaluated"]
    task: str | None = None
    passed: bool | None = None


class NotCalled(_Check):
    """The agent never called `tool`. With `counts="succeeded"`, a call that was rejected or
    failed does not count."""

    kind: Literal["not_called"]
    tool: str = Field(min_length=1)
    counts: Literal["attempted", "succeeded"] = "attempted"


Check = Annotated[
    SettledBeforeMove
    | Reaches
    | Returns
    | Upright
    | RestsAtEnd
    | AskedUser
    | NoMovement
    | SceneUnchanged
    | HasEntity
    | NoEntity
    | CameraSees
    | TrainingRequested
    | TrainingEvaluated
    | NotCalled,
    Field(discriminator="kind"),
]


class ScriptedBaseline(BaseModel):
    """The task maps onto the scripted reference workflow (settle, reach, return, verify)."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    target: float = Field(ge=0.05, le=0.12)


class SetupObject(BaseModel):
    """An object put in the scene before the run starts. It is the person's object, so the
    agent needs their approval to remove it."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    shape: Literal["box", "sphere"]
    size: tuple[float, float, float]
    position: tuple[float, float, float]
    label: str | None = Field(default=None, max_length=60)


class Task(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]{0,63}$")
    # Held-out tasks are never used to tune prompts or tools. held_out_v2 was written after
    # fixes made from the held_out results, and before any run of its own; held_out_v3 after
    # the fixes made from held_out_v2 (F24, F25), to test them on cases they were not made from.
    # paraphrase tasks reuse another task's checks with new wording, to test both conditions on
    # wording they were not written for. training tasks run the whole training loop (approval,
    # PPO, the held-out evaluation, the report) at the CPU's small limit.
    split: Literal[
        "development",
        "held_out",
        "held_out_v2",
        "held_out_v3",
        "paraphrase",
        "memory",
        "training",
    ] = "development"
    template: Template = "go2_check"
    robot: str = Field(min_length=1)
    prompt: str = Field(min_length=1, max_length=4000)
    # The reply given when the agent asks a question; None leaves it unanswered.
    answer: str | None = None
    # How the person answers an approval question (approval.py): approve, or refuse as they
    # would by default.
    approve: bool = False
    scripted: ScriptedBaseline | None = None
    # Objects placed before the run, in this order, in both conditions.
    setup: tuple[SetupObject, ...] = ()
    # Saved run records (paths from the repository root) placed in the project before the run,
    # as its earlier runs, for experiment memory to find.
    history: tuple[str, ...] = Field(default=(), max_length=10)
    checks: tuple[Check, ...] = Field(min_length=1)
    notes: str = ""


class TaskSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    version: Literal[1] = 1
    tasks: tuple[Task, ...] = Field(min_length=1)

    def select(self, ids, split=None) -> tuple[Task, ...]:
        if not ids:
            return tuple(task for task in self.tasks if split is None or task.split == split)
        known = {task.id: task for task in self.tasks}
        missing = [i for i in ids if i not in known]
        if missing:
            raise ValueError(f"Unknown task: {', '.join(missing)}")
        return tuple(known[i] for i in ids)


def load_tasks(path: Path) -> TaskSet:
    tasks = TaskSet.model_validate_json(Path(path).read_text(encoding="utf-8"))
    ids = [task.id for task in tasks.tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("Task IDs must be unique.")
    return tasks
