"""Portable task requests and bounded execution evidence."""

from datetime import UTC, datetime
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..actions import ActionExecution
from ..scene import EntityState

RunStatus = Literal["running", "succeeded", "failed", "cancelled"]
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


class RunRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    scene_id: UUID
    scene_version: int = Field(ge=0)
    episode: int = Field(ge=0)
    entity_id: str = Field(min_length=1, max_length=128)
    # This verified profile deliberately advertises one small Go2 motion.
    target: float = Field(default=0.08, ge=0.05, le=0.12, allow_inf_nan=False)


class Observation(BaseModel):
    model_config = ConfigDict(frozen=True)
    step: int
    time: float
    contacts: int  # World count, not a foot-contact classification.
    robot: EntityState


class Stage(BaseModel):
    model_config = ConfigDict(frozen=True)
    key: str
    title: str
    status: Literal["pending", "running", "succeeded", "failed", "cancelled"] = "pending"
    message: str = ""
    observation: Observation | None = None
    action: ActionExecution | None = None


class AgentRun(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    profile: Literal["go2_joint_check"] = "go2_joint_check"
    request: RunRequest
    backend: str
    device: str
    timestep: float
    capabilities: RobotCapabilities
    status: RunStatus = "running"
    stages: tuple[Stage, ...] = Field(
        default_factory=lambda: tuple(Stage(key=key, title=title) for key, title in STAGES)
    )
    message: str = ""

    @property
    def active(self) -> bool:
        return self.status == "running"
