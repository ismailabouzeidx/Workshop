"""Robot action requests and execution evidence, independent of UI and tensors."""

from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ActionRejected(ValueError):
    """A rejected request, distinct from a failure inside the physics adapter."""


class JointTarget(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    position: float = Field(allow_inf_nan=False)  # Radians, absolute joint position.


class MoveJoints(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_id: str = Field(min_length=1, max_length=128)
    scene_id: UUID
    scene_version: int = Field(ge=0)
    episode: int = Field(ge=0)
    targets: tuple[JointTarget, ...] = Field(min_length=1, max_length=32)
    minimum_duration: float = Field(default=1, ge=0.1, le=10, allow_inf_nan=False)
    timeout: float = Field(default=5, ge=0.5, le=30, allow_inf_nan=False)
    tolerance: float = Field(default=0.03, ge=0.005, le=0.1, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_targets(self):
        if len({target.name for target in self.targets}) != len(self.targets):
            raise ValueError("Joint targets must have unique names.")
        if self.minimum_duration >= self.timeout:
            raise ValueError("Timeout must exceed the minimum movement duration.")
        return self


class CancelAction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action_id: UUID


class ActionExecution(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID = Field(default_factory=uuid4)
    request: MoveJoints
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"] = "queued"
    started_step: int
    finished_step: int | None = None
    trajectory_duration: float
    message: str | None = None

    @property
    def active(self) -> bool:
        return self.status in ("queued", "running")
