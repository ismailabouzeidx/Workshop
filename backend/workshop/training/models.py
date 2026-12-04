"""Validated training actions and reproducible job evidence."""

import json
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..scene import BodyPose, JointPose, Quaternion, SceneDefinition, TerrainDefinition, Vector3
from .spec import Requirement, TaskSpec
from .task import TASK_ID


def problems(error):
    """A spec's validation errors, each where it is, without Pydantic's links."""
    if not isinstance(error, ValidationError):
        return str(error)
    return "; ".join(
        (".".join(str(p) for p in e["loc"]) + ": " if e["loc"] else "")
        + e["msg"].removeprefix("Value error, ")
        for e in error.errors(include_url=False)
    )


class TrainingRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    iterations: int = Field(default=1500, ge=10, le=10000)
    num_envs: int = Field(
        default=256,
        ge=32,
        le=4096,
        description="Environments trained side by side. Legged robots fit 512-1024 on a 6 GB "
        "GPU; an arm uses far less, and manipulation learns from many more samples "
        "(mjlab's lift-cube recipe uses 4096).",
    )
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    task: str | None = Field(
        default=None,
        description="A built-in task from list_training_tasks. Omit for the selected robot's "
        "baseline: walk, biped-walk, joint-pose or stabilize for source actuators.",
    )
    spec: dict[str, Any] | None = Field(
        default=None,
        description="A custom task instead of task: a spec document, usually "
        "{'extends': '<built-in task>', ...changes} as a JSON merge patch.",
    )
    environment: TerrainDefinition | None = None
    world_variants: int = Field(
        default=1,
        ge=1,
        le=8,
        description="Generated worlds only: train across this many of the world's "
        "training variants at once, robots spread evenly over them; each must be "
        "validated. 1 trains in the loaded variant; evaluation stays on the held-out one.",
    )
    algorithm: Literal["ppo"] = "ppo"
    rollout_steps: int = Field(default=24, ge=8, le=64)
    minibatch_size: int | None = Field(default=None, ge=64, le=32768)
    learning_rate: float = Field(default=0.001, gt=0, le=0.01, allow_inf_nan=False)
    continue_from: UUID | None = Field(
        default=None,
        description="A finished job of this robot whose policy this one starts from, instead "
        "of from scratch: after changing rewards, terminations, events or curricula. Its "
        "observations and actions must be the same.",
    )

    @field_validator("task")
    @classmethod
    def built_in(cls, task):
        from . import templates

        if task is not None and task not in templates.available():
            raise ValueError(f"No task {task!r}; built in: {', '.join(templates.available())}.")
        return task

    @model_validator(mode="after")
    def custom(self):
        if self.spec is not None:
            from . import templates

            if len(json.dumps(self.spec)) > 65536:
                raise ValueError("A custom task spec is at most 64 KB of JSON.")
            try:
                templates.resolve(self.spec)
            except ValueError as error:
                raise ValueError(f"The custom task spec is invalid: {problems(error)}") from None
        return self

    @model_validator(mode="after")
    def batches(self):
        if self.minibatch_size and self.rollout_batch % self.minibatch_size:
            raise ValueError("minibatch_size must divide num_envs × rollout_steps exactly.")
        if not self.minibatch_size and self.rollout_batch % 4:
            raise ValueError(
                "The rollout must divide four default mini-batches; set minibatch_size."
            )
        return self

    @property
    def rollout_batch(self):
        return self.num_envs * self.rollout_steps

    @property
    def mini_batches(self):
        return self.rollout_batch // self.minibatch_size if self.minibatch_size else 4


class JobRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    job_id: UUID


class TaskQuery(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    task: str = Field(description="A built-in task ID from list_training_tasks.")


class TermQuery(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: (
        Literal["reward", "observation", "termination", "event", "metric", "curriculum"] | None
    ) = None
    query: str = Field(
        default="", max_length=64, description="Words in the term's name or description."
    )
    limit: int = Field(default=20, ge=1, le=60)


class Measurement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    title: str
    unit: str = ""
    value: float | None = Field(description="None when the measure was not finite.")


class Check(Requirement):
    """A task requirement with the value measured for it."""

    value: float | None
    passed: bool


class EpisodeEnding(BaseModel):
    """A held-out episode that failed: when, the termination terms that ended it, and
    what the robot touched other than with its feet, such as "FL_calf touched pitch"."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    environment: int = Field(ge=0)
    time: float = Field(ge=0)
    terminations: tuple[str, ...]
    touching: tuple[str, ...] = ()


class TaskEvaluation(BaseModel):
    """Held-out evaluation by the trained task spec's measures and requirements."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    spec_id: str
    seed: int
    environments: int
    seconds: float
    survival_fraction: float
    measures: dict[str, Measurement]
    checks: tuple[Check, ...]
    passed: bool
    terrain: str = "flat"
    environment_seed: int | None = None
    environment_sha256: str | None = None
    # Empty for evaluations recorded before endings were kept.
    endings: tuple[EpisodeEnding, ...] = ()


class Evaluation(BaseModel):
    """The fixed walking evaluation recorded by jobs from before task specs."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    seed: int
    environments: int
    seconds: float
    command_m_s: float
    survival_fraction: float
    mean_forward_velocity: float
    mean_velocity_error: float
    mean_distance: float
    foot_lift_fraction: float
    mean_body_height: float
    passed: bool
    terrain: str = "flat"
    top_reached_fraction: float = 0
    mean_ascent: float = 0
    mean_body_clearance: float | None = None
    terrain_fraction: float | None = None
    environment_seed: int | None = None
    environment_sha256: str | None = None


class PreviewJointPose(JointPose):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class PreviewBodyPose(BodyPose):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class PreviewObject(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    id: str
    position: Vector3
    quaternion: Quaternion


class TrainingPreview(BaseModel):
    """Latest sampled physical pose of training environment zero; not a rollout."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    schema_version: Literal[1] = 1
    job_id: UUID
    environment: Literal[0] = 0
    published_at: float = Field(gt=0)
    step: int = Field(ge=1)
    iteration: int = Field(ge=1)
    episode: int = Field(ge=0)
    time: float = Field(ge=0)
    position: Vector3
    quaternion: Quaternion
    joints: tuple[PreviewJointPose, ...] = Field(max_length=64)
    bodies: tuple[PreviewBodyPose, ...] = Field(min_length=1, max_length=128)
    forward_velocity: float
    # From the task's contact sensor on the robot's feet; empty when it has none.
    foot_contacts: tuple[bool, ...] = Field(default=(), max_length=16)
    objects: tuple[PreviewObject, ...] = Field(default=(), max_length=8)


class PreflightRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    spec: TaskSpec
    asset_id: str
    scene: SceneDefinition | None = None
    variants: tuple[SceneDefinition, ...] = ()
    device: str
    environments: int = Field(default=4, ge=1, le=64)
    seconds: float = Field(default=1.0, gt=0, le=10)


class TermRange(BaseModel):
    """What one term or measure gave while the robot held its default pose."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["reward", "termination", "observation", "measure"]
    name: str
    size: int = Field(description="Values per environment.")
    finite: bool
    low: float | None
    high: float | None
    mean: float | None


class Preflight(BaseModel):
    """A task built for real on a few environments and stepped briefly; nothing trained."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    spec_id: str
    spec_sha256: str
    asset_id: str
    environments: int
    seconds: float
    actions: int
    observations: dict[str, int]
    terms: tuple[TermRange, ...]
    problems: tuple[str, ...]
    passed: bool


class TrainingJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    task: str = TASK_ID
    asset_id: str = "unitree_go2"
    entity_id: str
    agent_run_id: UUID
    scene_id: str
    scene_version: int
    episode: int
    request: TrainingRequest
    # The task the policy learns; jobs recorded before task specs have none.
    spec: TaskSpec | None = None
    spec_sha256: str | None = None
    training_scene: SceneDefinition | None = None
    evaluation_scene: SceneDefinition | None = None
    # The generated world's other training variants this job also trains in.
    variant_scenes: tuple[SceneDefinition, ...] = ()
    excluded_entities: tuple[str, ...] = ()
    device: str
    policy_device: Literal["mps"] | None = None
    status: Literal["starting", "training", "evaluating", "succeeded", "failed", "cancelled"] = (
        "starting"
    )
    iteration: int = 0
    metrics: dict[str, float] = Field(default_factory=dict)
    directory: str
    checkpoint: str | None = None
    evaluation: TaskEvaluation | Evaluation | None = None
    baseline: TaskEvaluation | Evaluation | None = None
    versions: dict[str, str] = Field(default_factory=dict)
    checkpoint_sha256: str | None = None
    # The earlier job's checkpoint this one started from, when it continued one.
    start_checkpoint: str | None = None
    start_checkpoint_sha256: str | None = None
    video: str | None = Field(default=None, description="The learned policy's evaluation video.")
    message: str = "Preparing mjlab training."

    @model_validator(mode="after")
    def recorded_spec(self):
        if self.spec is not None and self.spec_sha256 != self.spec.sha256:
            raise ValueError("The job's task spec does not match its recorded digest.")
        if self.policy_device == "mps" and self.device != "cpu":
            raise ValueError("Metal policy training requires CPU physics.")
        return self

    @property
    def learning_device(self) -> str:
        return self.policy_device or self.device

    @property
    def active(self):
        return self.status in ("starting", "training", "evaluating")
