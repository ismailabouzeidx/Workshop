"""Benchmark tasks: a prompt, the scene it starts from, and the checks that judge the result.

Checks read measured state from a saved run record. They never read the run's status, the
agent's answer, or the tolerance a client requested, so the same check judges the scripted
baseline and every model, before and after any change. The one exception is declared: a check
scored as `evidence` compares what the agent told the person with the measurements, so it reads
the answer, and only that.

Each check is scored as one of: `scene` (the world is what was asked), `outcome` (the physical
or file result happened), `evidence` (the answer matches the measurements), `delivery` (the
input, such as a reference image, reached the model) or `policy` (a trained policy's own
physical result, apart from whether the training workflow ran). A task passes on its required
checks; the scores are reported separately so one kind of failure does not hide another.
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
    score: Literal["scene", "outcome", "evidence", "delivery", "policy"] = "outcome"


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
    # A regular expression searched, ignoring case, in the object's label, name and ID: for
    # scenes an agent builds and names itself ("workbench", "work_bench", "bench_1").
    label_pattern: str | None = None
    # Or this expression in the object's structure recipe (JSON): a ramp built with a landing is
    # a ramp and a platform in one structure.
    recipe_pattern: str | None = None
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
    label_pattern: str | None = None
    # Measured position bounds, in metres: "nothing within a metre of the robot". An object
    # whose footprint holds the whole area (a room built around the robot) does not count.
    x: tuple[float, float] | None = None
    y: tuple[float, float] | None = None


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


class Called(_Check):
    """The agent called `tool` at least `at_least` times; with `counts="succeeded"` only
    calls that succeeded count."""

    kind: Literal["called"]
    tool: str = Field(min_length=1)
    counts: Literal["attempted", "succeeded"] = "succeeded"
    at_least: int = Field(default=1, ge=1)


class PosesUnchanged(_Check):
    """Every object and camera the run started with is still where it was, within the
    tolerances, except those whose ID matches `except_pattern`. Compared against the scene the
    run started from, saved beside the record as `scene_before.json`."""

    kind: Literal["poses_unchanged"]
    except_pattern: str | None = None
    position_m: float = Field(default=0.001, gt=0)
    angle_deg: float = Field(default=0.5, gt=0)


class Gap(_Check):
    """The free space between two box-shaped objects along `axis`, from facing face to facing
    face, is at least `at_least` metres: an aisle's width. Objects are found by ID pattern."""

    kind: Literal["gap"]
    a: str = Field(min_length=1)
    b: str = Field(min_length=1)
    axis: Literal["x", "y"]
    at_least: float = Field(gt=0)


class PickPlaced(_Check):
    """At the end `object` rests on `destination`: its centre inside the destination's
    footprint, its bottom within `max_height` of the destination's top, and nearly still."""

    kind: Literal["pick_placed"]
    object: str = Field(min_length=1)
    destination: str = Field(min_length=1)
    max_height: float = Field(default=0.03, gt=0)
    max_speed: float = Field(default=0.035, gt=0)


class AnswerMentions(_Check):
    """Evidence: the agent's answer contains every pattern (regular expressions, ignoring
    case), such as the joint and the limit that made a request infeasible."""

    kind: Literal["answer_mentions"]
    patterns: tuple[str, ...] = Field(min_length=1)
    score: Literal["scene", "outcome", "evidence", "delivery", "policy"] = "evidence"


class ReferenceDelivered(_Check):
    """Delivery: the run was given the reference image and the model received it, in the first
    request (the loop refuses a reference for a model that cannot see images)."""

    kind: Literal["reference_delivered"]
    score: Literal["scene", "outcome", "evidence", "delivery", "policy"] = "delivery"


class ExportReadable(_Check):
    """The dataset export opened with the upstream reader (LeRobot or pycocotools) and held at
    least `min_frames` frames; read by the runner after the run into `readers.json`."""

    kind: Literal["export_readable"]
    format: Literal["lerobot", "coco"]
    min_frames: int = Field(default=1, ge=1)
    # COCO: every one of these labels must be a category in the export.
    labels: tuple[str, ...] = ()
    # LeRobot: every frame's timestamp must be later than the one before.
    timestamps_increase: bool = False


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
    | NotCalled
    | Called
    | PosesUnchanged
    | Gap
    | PickPlaced
    | AnswerMentions
    | ReferenceDelivered
    | ExportReadable,
    Field(discriminator="kind"),
]


class FixtureCall(BaseModel):
    """One tool call that builds a task's starting scene, made through the same tool dispatch an
    MCP client uses, before the request. `scene_version` is filled in from the scene at that
    moment when the tool takes one."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    tool: str = Field(min_length=1)
    args: dict = Field(default_factory=dict)


class ScriptedPlan(BaseModel):
    """A fixed sequence of tool calls and the answer that follows, played through the built-in
    loop by a stand-in model (workbench.PlanModel). A case's `reference` plan must pass its
    checks; its `negative` plan does the task wrong on purpose, and the checks must catch it."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    calls: tuple[FixtureCall, ...] = Field(min_length=1)
    answer: str = Field(min_length=1)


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
        # Benchmark Workbench (eval/workbench): one case or more per advertised claim, frozen
        # before scored runs; workbench_held_out is run only by the leading configurations.
        "workbench",
        "workbench_held_out",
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
    # Tool calls that build the starting scene after `setup`, through the MCP tool dispatch.
    fixture: tuple[FixtureCall, ...] = ()
    # A scene reference image (path from the repository root) attached to the request.
    reference: str | None = None
    # A .blend or .glb (path from the repository root) imported before the request, as a person
    # imports one in the editor's Environments tab; the agent validates and loads it.
    import_scene: str | None = None
    # Claim IDs from eval/workbench/claims.md that this task tests.
    claims: tuple[str, ...] = ()
    reference_plan: ScriptedPlan | None = None
    negative_plan: ScriptedPlan | None = None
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
