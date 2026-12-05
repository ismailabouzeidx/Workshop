"""Portable task requests and bounded execution evidence."""

from datetime import UTC, datetime
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..actions import ActionExecution
from ..scene import EntityState, SceneReference, Snapshot

RunStatus = Literal["running", "succeeded", "completed", "failed", "cancelled"]
# What a finished run's measurements say (acceptance.outcome). The status only says how the run
# ended: "completed" when the model stopped, whatever became of the task (Failure Matrix F3).
Outcome = Literal["accepted", "needs_review", "movements_failed", "unchecked"]
StageStatus = Literal["pending", "running", "succeeded", "failed", "rejected", "cancelled"]
FINISHED_STAGES = frozenset({"succeeded", "failed", "rejected", "cancelled"})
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


class PlaybackRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    playing: bool


class DiscoverRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    group: Literal[
        "core", "objects", "world", "robots", "cameras", "datasets", "training", "assets"
    ] = "core"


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
    status: StageStatus = "pending"
    message: str = ""
    observation: Observation | None = None
    action: ActionExecution | None = None
    arguments: dict | None = None
    result: dict | None = None
    # Wall-clock time the stage started running and reached a final status.
    started_at: datetime | None = None
    finished_at: datetime | None = None


class ModelCall(BaseModel):
    """One model reply in a run's trace: its latency, usage, cost and the tools it chose.

    Usage comes from LangChain's provider-neutral `usage_metadata`; cost is the provider's
    own report (OpenRouter's usage.cost), absent for local models.
    """

    model_config = ConfigDict(frozen=True)
    # "agent" chooses tools; "critic" judges Blender scene photos.
    role: Literal["agent", "critic"] = "agent"
    started_at: datetime
    finished_at: datetime
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    # Tools the reply asked for, in order; empty for a text reply.
    tool_calls: tuple[str, ...] = ()
    finish_reason: str | None = None
    # Asked again after an empty, unusable or announce-only reply.
    retry: bool = False
    # The request failed (provider or network error); no reply came back.
    error: str | None = None


class Acceptance(BaseModel):
    """Whether a person can take a run's movements as they are; judged in acceptance.py."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    status: Literal["accepted", "needs_review"]
    movements: int = Field(ge=1)
    reasons: tuple[str, ...] = ()
    line: str


class AgentRun(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    profile: Literal["go2_joint_check", "language"] = "go2_joint_check"
    request: RunRequest | LanguageRequest
    current_identity: TaskIdentity | None = None
    model: str | None = None
    model_response: str = ""
    # While running, the reply the model is writing (or its last, while that reply's tools
    # run) and the reasoning it streams before it, as they arrive; the Agent panel shows
    # them. The tail only, and cleared when the run ends: model_response is the answer.
    live_reply: str = ""
    live_thinking: str = ""
    # All the reasoning the model streamed during the run, a blank line between its
    # replies; kept with the record (its tail) so the turn can show its thinking later.
    thinking: str = ""
    # An outside agent's run (over MCP): who drives it, and whether request.prompt is the
    # person's own words yet. Its run opens with a note that it connected until the editor
    # sent the message or the agent relays the request it works on (tell_user).
    client: str | None = None
    prompt_known: bool = True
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
    model_calls: tuple[ModelCall, ...] = ()
    # Earlier conversation sent to the model with this request (role and content per
    # message), so a record shows everything the model was given.
    context: tuple[dict[str, str], ...] = ()
    finished_at: datetime | None = None
    # The run's own time, without waits for answers, training or Blender jobs.
    working_seconds: float | None = None
    # Set when the run moved a robot: accepted, or what to check (acceptance.py).
    acceptance: Acceptance | None = None
    # Set when the run finishes, from measurements only (acceptance.outcome). Records saved
    # before it existed have none; acceptance.recorded_outcome derives theirs.
    outcome: Outcome | None = None

    @property
    def active(self) -> bool:
        return self.status == "running"


class RunRecord(BaseModel):
    """A finished run as saved in the project's `.workshop/runs/<run id>.json`.

    It links the request, each model decision and tool call, and the world it left, so
    metrics and checkers read the same file a person can inspect.
    """

    model_config = ConfigDict(frozen=True)
    version: Literal[1] = 1
    run: AgentRun
    # The environment's snapshot after the run's cleanup; None if it could not be read.
    final_state: Snapshot | None = None
