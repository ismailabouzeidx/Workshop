"""The training task contract: what a policy controls, senses and is rewarded for.

A task spec is plain JSON. Each term names one of mjlab's own reward, observation,
termination, event or metric functions from the catalog (catalog.py) with its
parameters, or gives a math expression over named quantities (expressions.py).
compile.py turns a spec into mjlab's environment configuration for a robot and
scene; nothing in a spec runs as code. Strings such as "{base}" or "{feet}" stand
for the robot's own parts (bodies.py), so one spec fits robots that name them
differently.

Null never means anything but "not given", so a spec can extend another with a JSON
merge patch (templates.py) in which null removes an entry.
"""

import hashlib
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NAME = r"^[a-z][a-z0-9_]{0,47}$"
Name = Annotated[str, Field(pattern=NAME)]
Range = tuple[float, float]
Pattern = str | tuple[str, ...]


class Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Term(Spec):
    """One mjlab function from the catalog, or a Workshop expression."""

    term: str | None = Field(
        default=None, max_length=96, description="Catalog name, e.g. 'velocity.upright'."
    )
    expression: str | None = Field(
        default=None,
        max_length=2000,
        description="Math over named quantities, e.g. 'exp(-square(base.height - 0.35) / 0.01)'.",
    )
    params: dict[str, Any] = Field(
        default_factory=dict, description="The catalog function's parameters by name."
    )

    @model_validator(mode="after")
    def one_source(self):
        if (self.term is None) == (self.expression is None):
            raise ValueError("Give either a catalog term or an expression.")
        if self.expression is not None and self.params:
            raise ValueError("Expressions take no params; write the values into them.")
        return self


class Reward(Term):
    weight: float = Field(ge=-1e4, le=1e4)


class Observation(Term):
    noise: float | Range | None = Field(
        default=None, description="Uniform noise added in training: ±noise, or [low, high]."
    )
    scale: float | None = None
    clip: Range | None = None
    history: int = Field(default=0, ge=0, le=64)


class ObservationGroup(Spec):
    terms: dict[Name, Observation] = Field(min_length=1)
    noise: bool = Field(default=False, description="Whether this group's terms get their noise.")
    history: int | None = Field(default=None, ge=1, le=64)


class Termination(Term):
    time_out: bool = Field(
        default=False, description="A time limit, not a failure: the episode is truncated."
    )


class Event(Term):
    mode: Literal["startup", "reset", "interval"] = "reset"
    interval_seconds: Range | None = None

    @model_validator(mode="after")
    def interval(self):
        if (self.mode == "interval") != (self.interval_seconds is not None):
            raise ValueError("Interval events, and only they, need interval_seconds.")
        return self


class Metric(Term):
    reduce: Literal["mean", "last"] = "mean"


class Change(Spec):
    """A term's settings while a curriculum stage holds."""

    weight: float | None = Field(default=None, ge=-1e4, le=1e4, description="A reward's weight.")
    params: dict[str, Any] = Field(
        default_factory=dict, description="A catalog term's parameters to set, by name."
    )


class Stage(Spec):
    """One step of a curriculum from easy to hard: what it sets differently from the task."""

    rewards: dict[Name, Change] = Field(default_factory=dict)
    terminations: dict[Name, Change] = Field(default_factory=dict)
    events: dict[Name, Change] = Field(default_factory=dict)

    @model_validator(mode="after")
    def changes(self):
        if not (self.rewards or self.terminations or self.events):
            raise ValueError("A stage changes at least one reward, termination or event.")
        if any(c.weight is not None for c in (*self.terminations.values(), *self.events.values())):
            raise ValueError("Only rewards have a weight to change.")
        return self


class Curriculum(Term):
    """How training changes as it runs; evaluation tests the task itself. Either an mjlab
    curriculum term, which moves robots to harder or easier terrain patches, widens
    commands or reschedules a reward or termination by training step; or `stages` from
    easy to hard with a `success` test: training starts on the first stage, moves on
    once most episodes succeed, and after the last trains the task itself."""

    success: str | None = Field(
        default=None,
        max_length=2000,
        description="Whether an episode succeeded, read on its final state, e.g. "
        "'object.ball.pos.x > 4'.",
    )
    stages: tuple[Stage, ...] = Field(
        default=(),
        max_length=20,
        description="Settings from easiest to hardest; the task's own settings follow the last.",
    )
    advance: float = Field(
        default=0.8,
        gt=0,
        le=1,
        description="The share of recent episodes that must succeed to move to the next stage.",
    )

    @model_validator(mode="after")
    def one_source(self):
        if self.expression is not None:
            raise ValueError(
                "Curricula change training as it runs; use a catalog term, or success with stages."
            )
        if (self.term is None) == (self.success is None):
            raise ValueError("Give a catalog curriculum term, or a success test with stages.")
        if (self.success is None) != (not self.stages):
            raise ValueError(
                "success and stages go together: stages from easiest to hardest, and the "
                "test of an episode that moves training to the next."
            )
        if self.success is not None and self.params:
            raise ValueError("A success curriculum takes no params; its stages hold the settings.")
        return self


class Match(Spec):
    """Robot parts a contact sensor watches; patterns are regular expressions."""

    mode: Literal["geom", "body", "subtree"] = "geom"
    pattern: Pattern
    exclude: tuple[str, ...] = ()


class ContactSensor(Spec):
    type: Literal["contact"]
    robot: Match
    against: Name = Field(
        default="terrain",
        description="Count contact with 'terrain', with 'anything', or with one of the "
        "task's objects by name.",
    )
    fields: tuple[Literal["found", "force", "torque", "dist", "pos", "normal", "tangent"], ...] = (
        "found",
        "force",
    )
    reduce: Literal["none", "mindist", "maxforce", "netforce"] = "maxforce"
    slots: int = Field(default=1, ge=1, le=16)
    air_time: bool = False
    history: int = Field(default=0, ge=0, le=64)


class Grid(Spec):
    type: Literal["grid"]
    size: Range = (1.0, 1.0)
    resolution: float = Field(default=0.1, gt=0)


class Ring(Spec):
    radius: float = Field(gt=0)
    samples: int = Field(ge=1, le=64)


class Rings(Spec):
    type: Literal["rings"]
    rings: tuple[Ring, ...] = Field(min_length=1)
    center: bool = True


class Frame(Spec):
    """Where rays start: a body or site of the robot."""

    kind: Literal["body", "site"]
    name: str


class HeightSensor(Spec):
    """Terrain height under each frame, reduced over that frame's rays."""

    type: Literal["terrain_height"]
    frames: tuple[Frame, ...] = Field(min_length=1, max_length=16)
    pattern: Annotated[Grid | Rings, Field(discriminator="type")]
    alignment: Literal["base", "yaw", "world"] = "yaw"
    max_distance: float = Field(default=10.0, gt=0)
    reduction: Literal["min", "max", "mean"] = "min"


class ScanSensor(Spec):
    """Distances to the terrain along a pattern of rays cast from one frame."""

    type: Literal["ray_scan"]
    frame: Frame
    pattern: Annotated[Grid | Rings, Field(discriminator="type")]
    alignment: Literal["base", "yaw", "world"] = "yaw"
    max_distance: float = Field(default=10.0, gt=0)


class SensorMount(Spec):
    """Pose in a robot link's local frame, in meters and wxyz quaternion order."""

    link: str = Field(min_length=1)
    position: tuple[float, float, float] = (0, 0, 0)
    quaternion: tuple[float, float, float, float] = (1, 0, 0, 0)
    radius: float = Field(default=0.01, gt=0, description="Radius of the spherical sensor site.")

    @model_validator(mode="after")
    def rotation(self):
        if sum(x * x for x in self.quaternion) < 1e-12:
            raise ValueError("A sensor mount needs a nonzero quaternion.")
        return self


class LidarSensor(Spec):
    """One full revolution in the mount's XY plane, counterclockwise from +X."""

    type: Literal["lidar"]
    mount: SensorMount
    beams: int = Field(default=360, ge=1, le=4096)
    max_distance: float = Field(default=10.0, gt=0)


# Built-in MJCF sensor elements implemented by the pinned MuJoCo Warp backend.
NativeSensorType = Literal[
    "touch",
    "accelerometer",
    "velocimeter",
    "gyro",
    "force",
    "torque",
    "magnetometer",
    "camprojection",
    "rangefinder",
    "jointpos",
    "jointvel",
    "tendonpos",
    "tendonvel",
    "actuatorpos",
    "actuatorvel",
    "actuatorfrc",
    "jointactuatorfrc",
    "tendonactuatorfrc",
    "ballquat",
    "ballangvel",
    "jointlimitpos",
    "jointlimitvel",
    "jointlimitfrc",
    "tendonlimitpos",
    "tendonlimitvel",
    "tendonlimitfrc",
    "framepos",
    "framequat",
    "framexaxis",
    "frameyaxis",
    "framezaxis",
    "framelinvel",
    "frameangvel",
    "framelinacc",
    "frameangacc",
    "subtreecom",
    "subtreelinvel",
    "subtreeangmom",
    "insidesite",
    "distance",
    "normal",
    "fromto",
    "contact",
    "e_potential",
    "e_kinetic",
    "clock",
    "tactile",
]


class NativeSensor(Spec):
    """A MuJoCo sensor on the training robot, using its native MJCF attributes."""

    type: Literal["mujoco"]
    sensor_type: NativeSensorType
    mount: SensorMount | None = None
    attributes: dict[
        Annotated[str, Field(pattern=r"^[a-z][a-z0-9]*$")],
        str | bool | int | float | tuple[float, ...],
    ] = Field(default_factory=dict, description="MJCF attributes such as joint, site or cutoff.")


Sensor = Annotated[
    ContactSensor | HeightSensor | ScanSensor | LidarSensor | NativeSensor,
    Field(discriminator="type"),
]


class VelocityCommand(Spec):
    """Desired base velocity, resampled every few seconds."""

    type: Literal["velocity"]
    forward: Range = (0.0, 0.0)
    lateral: Range = (0.0, 0.0)
    turn: Range = (0.0, 0.0)
    heading: Range | None = Field(
        default=None, description="Steer toward a sampled heading instead of a turn rate."
    )
    heading_stiffness: float = 1.0
    resample_seconds: Range = (3.0, 8.0)
    standing_fraction: float = Field(default=0.0, ge=0, le=1)
    heading_fraction: float = Field(default=1.0, ge=0, le=1)
    world_fraction: float = Field(default=0.0, ge=0, le=1)
    forward_fraction: float = Field(default=0.0, ge=0, le=1)
    start_moving: float = Field(default=0.0, ge=0, le=1)


class Place(Spec):
    """Ranges to draw a position from: x and y from the robot's start, z above the ground,
    or above the table or counter an arm is bolted to."""

    x: Range = (0.4, 0.4)
    y: Range = (0.0, 0.0)
    z: Range = (0.2, 0.2)
    yaw: Range = Field(default=(0.0, 0.0), description="Only an object's start turns.")


class SceneTarget(Spec):
    entity: str = Field(min_length=1, max_length=128, description="ID of a static scene fixture.")
    offset: tuple[float, float, float] = Field(
        default=(0.0, 0.0, 0.0), description="Target point in meters in the fixture's local frame."
    )


class PlaceCommand(Spec):
    """Bring a task object to a target (mjlab's lifting command): at every resample a
    target is drawn from `target` and, when `start` is given, the object is put down
    somewhere in `start`. command.<name> is the target, measured from the robot's start."""

    type: Literal["place"]
    object: Name
    target: Place = Field(default_factory=Place)
    scene_target: SceneTarget | None = Field(
        default=None, description="Use a point on a scene fixture instead of the target ranges."
    )
    start: Place | None = None
    randomize_scene_start: bool = Field(
        default=False,
        description="Apply start ranges to a bound prop. The default keeps its saved pose.",
    )
    resample_seconds: Range = (8.0, 12.0)
    success: float = Field(
        default=0.05, gt=0, le=1, description="Meters from the target that count as there."
    )


Command = Annotated[VelocityCommand | PlaceCommand, Field(discriminator="type")]


Length = Annotated[float, Field(gt=0, le=10)]


class TaskObject(Spec):
    """A movable object the task adds to every environment. Its shape and size are its
    physics; a catalog model gives it a real look, and for shape "mesh" the model's
    convex parts collide as well."""

    shape: Literal["box", "sphere", "mesh"]
    size: tuple[Length, Length, Length] | None = Field(
        default=None,
        description="Full box dimensions in meters; a sphere's radius first. A mesh "
        "takes its model's own size.",
    )
    model: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_]{1,80}$",
        description="A catalog model id from search_assets (fetch_asset it first): a mesh "
        "object takes its shape, size and convex parts; a box or sphere wears its look.",
    )
    scale: float = Field(default=1.0, gt=0, le=10, description="Scales a mesh's model.")
    mass: float = Field(gt=0, le=100)
    position: tuple[float, float, float] = Field(
        description="x and y from the robot's starting point; z is the height of its middle "
        "above what it stands on (the floor, or for an arm the table or counter under it), "
        "so half its height rests it there, unlike place_model, which stands things by "
        "their base."
    )
    color: str = Field(default="#d08a3a", pattern=r"^#[0-9a-fA-F]{6}$")
    tilt: tuple[float, float] = Field(
        default=(0.0, 0.0),
        description="Degrees the object is turned about x, then y, as it rests: (90, 0) lays "
        "a fruit or a bottle that stands on its end on its side. Resets keep the tilt and turn "
        "it only about the vertical.",
    )
    rolling: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Rolling resistance: the share of the object's weight that holds back "
        "rolling, about 0.01 on a hard floor and 0.1 or more on grass. Without it a "
        "pushed ball rolls on forever.",
    )

    @model_validator(mode="after")
    def shaped(self):
        if self.shape == "mesh" and self.model is None:
            raise ValueError("A mesh object needs a model to take its shape from.")
        if self.shape != "mesh" and self.size is None:
            raise ValueError("Box and sphere objects need a size.")
        return self


class Control(Spec):
    """Actions set joint position targets around the robot's default pose."""

    type: Literal["joint_position"] = "joint_position"
    joints: tuple[str, ...] = (".*",)
    scale: float | dict[str, float] | Literal["motor"] = Field(
        default="motor",
        description="'motor': one unit of action asks for a quarter of each motor's limit.",
    )
    soft_limits: float = Field(default=0.9, gt=0, le=1)


class SourceControl(Spec):
    """One normalized policy output per original MJCF actuator, in source order."""

    type: Literal["source_actuator"]
    torque_scale: Literal["full", "inertia"] = Field(
        default="full",
        description="Inertia scales direct torque commands so one action at the home pose "
        "changes joint speed by at most 1 rad/s or 0.1 m/s over a policy step per motor.",
    )


class Physics(Spec):
    timestep: float = Field(default=0.005, gt=0, le=0.05)
    decimation: int = Field(default=4, ge=1, le=50)
    iterations: int = Field(default=10, ge=1, le=1000)
    line_search_iterations: int = Field(default=20, ge=1, le=1000)
    cone: Literal["pyramidal", "elliptic"] = "elliptic"
    impratio: float = Field(default=100.0, ge=1)
    disable: tuple[str, ...] = ("multiccd", "nativeccd")
    ccd_iterations: int = Field(default=50, ge=1, le=10000)
    contacts: int = Field(default=64, ge=1, le=100000)
    constraints: int = Field(default=256, ge=1, le=100000)
    contact_matches: int = Field(default=64, ge=1, le=100000)


class Measure(Spec):
    """A number measured in held-out evaluation: an expression's value in each
    environment, aggregated over the measured steps, then averaged over environments."""

    title: str = Field(min_length=1, max_length=80)
    expression: str = Field(min_length=1, max_length=2000)
    over: Literal["mean", "final", "change", "rise", "ever"] = Field(
        default="mean",
        description="mean: average after the warm-up; final: the last value; change: last "
        "minus first; rise: highest minus first; ever: share of environments in which it "
        "held at some step before any failure.",
    )
    across: Literal["min", "max"] | None = Field(
        default=None,
        description="For an expression with a value per part, such as each foot: aggregate "
        "each part over the steps, then keep the lowest ('min') or highest ('max'). An "
        "average over the feet would let a robot limp on one foot.",
    )
    unit: str = Field(default="", max_length=16)


# A requirement bound: a number, or a body plan role such as "{crouch_height}".
Bound = float | Annotated[str, Field(pattern=r"^\{\w+\}$")]
BOUNDS = ("above", "at_least", "below", "at_most")


class Requirement(Spec):
    """A pass condition on one measure, or on 'survival': the share of environments
    that never failed."""

    measure: Name
    above: Bound | None = None
    at_least: Bound | None = None
    below: Bound | None = None
    at_most: Bound | None = None

    def resolved(self, roles):
        """This requirement with role bounds as the robot's own numbers."""
        from .catalog import substitute

        return self.model_copy(
            update={
                name: float(substitute(bound, roles))
                for name in BOUNDS
                if isinstance(bound := getattr(self, name), str)
            }
        )

    @model_validator(mode="after")
    def bounded(self):
        if (self.above, self.at_least, self.below, self.at_most) == (None,) * 4:
            raise ValueError("Bound a requirement with above, at_least, below or at_most.")
        return self

    def holds(self, value):
        return value is not None and (
            (self.above is None or value > self.above)
            and (self.at_least is None or value >= self.at_least)
            and (self.below is None or value < self.below)
            and (self.at_most is None or value <= self.at_most)
        )

    def words(self, title, unit=""):
        """This requirement in words, in its measure's unit, such as "Ascent ≥ 2 steps"."""
        return " and ".join(
            f"{title} {sign} {bound if isinstance(bound, str) else f'{bound:g}'}"
            + (f" {unit}" if unit else "")
            for sign, bound in (
                (">", self.above),
                ("≥", self.at_least),
                ("<", self.below),
                ("≤", self.at_most),
            )
            if bound is not None
        )


class Evaluation(Spec):
    """Held-out episodes from rest: how they differ from training ones, what is
    measured, and what passing requires. The untrained policy is measured the same way."""

    environments: int = Field(default=8, ge=1, le=64)
    seconds: float = Field(default=20.0, gt=0, le=120, description="Measured time from rest.")
    warmup_seconds: float = Field(default=2.0, ge=0, description="Left out of 'mean' measures.")
    episode_seconds: float = Field(default=30.0, gt=0, le=600)
    events: dict[Name, Event] = Field(
        default_factory=dict, description="Events added or replaced for evaluation."
    )
    skip_events: tuple[Name, ...] = Field(default=(), description="Events not run in evaluation.")
    commands: dict[Name, Command] = Field(
        default_factory=dict, description="Commands replaced for evaluation."
    )
    measures: dict[Name, Measure] = Field(default_factory=dict)
    requirements: tuple[Requirement, ...] = Field(
        min_length=1, description="All must hold for the task to pass."
    )

    @model_validator(mode="after")
    def judged(self):
        if self.warmup_seconds >= self.seconds:
            raise ValueError("The warm-up must end before the measured time does.")
        if "survival" in self.measures:
            raise ValueError("Workshop measures 'survival' itself; name the measure differently.")
        known = {"survival", *self.measures}
        for requirement in self.requirements:
            if requirement.measure not in known:
                raise ValueError(
                    f"A requirement names measure {requirement.measure!r}; the task measures "
                    f"{', '.join(sorted(known))}."
                )
        return self


class TaskSpec(Spec):
    schema_version: Literal[1] = 1
    id: str = Field(pattern=r"^[a-z][a-z0-9-]{0,47}$")
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    robots: tuple[str, ...] = Field(
        default=(), description="Body plans this task fits, e.g. 'quadruped'; empty for any."
    )
    worlds: tuple[Literal["flat", "rough", "stairs", "hurdles", "generated"], ...] = Field(
        default=("flat",), min_length=1, description="Training worlds this task suits."
    )
    control: Control | SourceControl = Field(default_factory=Control)
    sensors: dict[Name, Sensor] = Field(default_factory=dict)
    objects: dict[Name, TaskObject] = Field(default_factory=dict, max_length=8)
    scene_objects: dict[Name, Annotated[str, Field(min_length=1, max_length=128)]] = Field(
        default_factory=dict,
        max_length=8,
        description="Task object name to movable scene entity ID. Uses its saved pose, "
        "geometry, mass and friction in place of any template object with that name.",
    )
    commands: dict[Name, Command] = Field(default_factory=dict)
    observations: dict[Name, ObservationGroup]
    rewards: dict[Name, Reward] = Field(min_length=1)
    terminations: dict[Name, Termination] = Field(min_length=1)
    events: dict[Name, Event] = Field(default_factory=dict)
    metrics: dict[Name, Metric] = Field(default_factory=dict)
    curriculum: dict[Name, Curriculum] = Field(default_factory=dict)
    episode_seconds: float = Field(gt=0, le=600)
    physics: Physics = Field(default_factory=Physics)
    evaluation: Evaluation

    @property
    def object_names(self):
        return tuple(dict.fromkeys((*self.objects, *self.scene_objects)))

    @property
    def sha256(self):
        """Digest of what the spec states, recorded with each job trained on it. Defaults
        are left out, so a field added to the schema later keeps old digests valid."""
        return hashlib.sha256(self.model_dump_json(exclude_defaults=True).encode()).hexdigest()

    @model_validator(mode="before")
    @classmethod
    def misplaced(cls, data):
        # What passing needs is easily written at the top level; say where it goes.
        if isinstance(data, dict):
            stray = [k for k in data if k in Evaluation.model_fields and k not in cls.model_fields]
            if stray:
                where = " and ".join(f"evaluation.{k}" for k in stray)
                raise ValueError(f"Write {' and '.join(stray)} inside evaluation, as {where}.")
        return data

    @model_validator(mode="after")
    def complete(self):
        if "actor" not in self.observations:
            raise ValueError("The policy reads the 'actor' observation group; define it.")
        if not any(t.time_out for t in self.terminations.values()):
            raise ValueError("Add a time_out termination so episodes end.")
        names = set(self.object_names)
        if len(names) > 8 or len(set(self.scene_objects.values())) != len(self.scene_objects):
            raise ValueError("Use up to eight task objects and bind each scene entity only once.")
        taken = {"robot", "terrain", "anything", *self.sensors} & names
        if taken:
            raise ValueError(f"Objects need names of their own, not {sorted(taken)}.")
        for name, sensor in self.sensors.items():
            if isinstance(sensor, LidarSensor) and name in {"robot", "terrain"}:
                raise ValueError(f"LiDAR {name!r} needs a name distinct from the scene entities.")
            against = getattr(sensor, "against", "terrain")
            if against not in {"terrain", "anything", *names}:
                raise ValueError(
                    f"Sensor {name!r} counts contact with {against!r}; name 'terrain', "
                    f"'anything' or a task object: {', '.join(self.object_names) or 'none'}."
                )
        unknown = set(self.evaluation.commands) - set(self.commands)
        if unknown:
            raise ValueError(f"Evaluation replaces commands the task lacks: {sorted(unknown)}.")
        for name, command in (*self.commands.items(), *self.evaluation.commands.items()):
            if isinstance(command, PlaceCommand) and command.object not in names:
                raise ValueError(
                    f"Command {name!r} places object {command.object!r}; the task's objects: "
                    f"{', '.join(self.object_names) or 'none'}."
                )
        return self
