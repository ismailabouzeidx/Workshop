"""Portable task requests and bounded execution evidence."""

from datetime import UTC, datetime
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..actions import ActionExecution
from ..scene import EntityState, SceneReference

RunStatus = Literal["running", "succeeded", "completed", "failed", "cancelled"]
STAGES = (
    ("observe", "Inspect environment"),
    ("settle", "Let the robot settle"),
    ("reach", "Reach joint target"),
    ("return", "Return to starting target"),
    ("verify", "Verify physical results"),
)


class JointCapability(BaseModel):
    model_config = ConfigDict(frozen=True)
    name: str
    lower: float
    upper: float


class RobotCapabilities(BaseModel):
    model_config = ConfigDict(frozen=True)
    entity_id: str
    tools: tuple[str, ...]
    joints: tuple[JointCapability, ...]


class TaskIdentity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    scene_id: UUID
    scene_version: int = Field(ge=0)
    episode: int = Field(ge=0)
    entity_id: str = Field(min_length=1, max_length=128)


class RunRequest(TaskIdentity):
    # This verified profile deliberately advertises one small Go2 motion.
    target: float = Field(default=0.08, ge=0.05, le=0.12, allow_inf_nan=False)


class LanguageRequest(TaskIdentity):
    prompt: str = Field(min_length=1, max_length=4000)
    reference: SceneReference | None = Field(default=None, exclude_if=lambda ref: ref is None)
    # Set in Model setup; the agent trains and retries until a task passes or this
    # much GPU time has gone into its attempts.
    training_hours: float = Field(default=3.0, gt=0, le=48, allow_inf_nan=False)
    # Model spend this task may use, in US dollars as the provider reports each call's
    # cost; None is no limit. The agent plans its scene drafts to finish within it.
    budget_usd: float | None = Field(default=None, gt=0, le=1000, allow_inf_nan=False)

    @field_validator("prompt", mode="before")
    @classmethod
    def trim_prompt(cls, value):
        return value.strip() if isinstance(value, str) else value


class TrainingWait(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    job_id: UUID
    minutes: float | None = Field(
        default=None,
        gt=0,
        le=600,
        allow_inf_nan=False,
        description="Return after this long with a progress report, to judge early whether "
        "it is learning; omit to wait until the job finishes.",
    )


class SimulateRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    seconds: float = Field(ge=0.1, le=5, allow_inf_nan=False)


class DiscoverRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    group: Literal["core", "world", "robots", "cameras", "datasets", "training", "assets"] = "core"


class SelectRobotRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    entity_id: str


class CaptureRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    camera_id: str


class DiscoveredTool(BaseModel):
    model_config = ConfigDict(frozen=True)
    name: str
    description: str
    input_schema: dict


class ToolDiscovery(BaseModel):
    model_config = ConfigDict(frozen=True)
    entity_id: str
    scene_id: UUID
    scene_version: int
    episode: int
    units: str
    capabilities: RobotCapabilities
    tools: tuple[DiscoveredTool, ...]
    movement_adapter: str
    groups: tuple[str, ...] = (
        "core",
        "world",
        "robots",
        "cameras",
        "datasets",
        "training",
    )


class Observation(BaseModel):
    model_config = ConfigDict(frozen=True)
    step: int
    time: float
    contacts: int  # World count, not a foot-contact classification.
    robot: EntityState | None


class AskUser(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    question: str = Field(
        min_length=1, max_length=400, description="One short question the person can answer."
    )
    options: tuple[str, ...] = Field(
        default=(),
        max_length=4,
        description="Up to four concrete answers offered as buttons; the person may type another.",
    )

    @field_validator("options")
    @classmethod
    def short(cls, options):
        if any(not 1 <= len(option.strip()) <= 120 for option in options):
            raise ValueError("Each option needs 1-120 characters.")
        return tuple(option.strip() for option in options)


class PendingQuestion(BaseModel):
    """A question the agent is waiting on; the Agent panel shows it with its options."""

    model_config = ConfigDict(frozen=True)
    text: str
    options: tuple[str, ...] = ()


class Stage(BaseModel):
    model_config = ConfigDict(frozen=True)
    key: str
    title: str
    # Rejected calls changed nothing; their reason is returned to the model.
    status: Literal["pending", "running", "succeeded", "failed", "rejected", "cancelled"] = (
        "pending"
    )
    message: str = ""
    observation: Observation | None = None
    action: ActionExecution | None = None
    arguments: dict | None = None
    result: dict | None = None


class AgentRun(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    profile: Literal["go2_joint_check", "language"] = "go2_joint_check"
    request: RunRequest | LanguageRequest
    current_identity: TaskIdentity | None = None
    model: str | None = None
    model_response: str = ""
    question: PendingQuestion | None = None
    backend: str
    device: str
    timestep: float
    capabilities: RobotCapabilities
    status: RunStatus = "running"
    stages: tuple[Stage, ...] = Field(
        default_factory=lambda: tuple(Stage(key=key, title=title) for key, title in STAGES)
    )
    message: str = ""
    # Model spend so far, in US dollars, from the provider's reported cost per call.
    spent_usd: float = 0.0

    @property
    def active(self) -> bool:
        return self.status == "running"
