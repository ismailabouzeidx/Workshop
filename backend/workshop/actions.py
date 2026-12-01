"""Robot action requests and execution evidence, independent of UI and tensors."""

import math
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
    expected_step: int | None = Field(default=None, ge=0)
    targets: tuple[JointTarget, ...] = Field(min_length=1, max_length=32)
    straight_path: bool = Field(
        default=False, description="Synchronize all axes to one joint-space line."
    )
    minimum_duration: float = Field(default=1, ge=0.1, le=10, allow_inf_nan=False)
    timeout: float = Field(default=5, ge=0.5, le=30, allow_inf_nan=False)
    tolerance: float = Field(
        default=0.03,
        ge=0.005,
        le=0.1,
        allow_inf_nan=False,
        description=(
            "Accepted position error per joint, in joint units. Keep the default unless the "
            "user asks for a precision: a joint carrying load settles slightly short of its "
            "target. The result reports every joint's measured position either way."
        ),
    )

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


class ArmPose(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    object: str = Field(min_length=1, max_length=80)
    offset: tuple[float, float, float] = Field(
        description="Fingertip goal in the object's local frame, in meters."
    )
    yaw: float = Field(
        default=0, ge=-360, le=360, description="World yaw of the downward gripper, degrees."
    )

    quaternion: tuple[float, float, float, float] | None = Field(
        default=None,
        description="Optional world gripper orientation w,x,y,z. Omit yaw when specifying this.",
    )

    @model_validator(mode="after")
    def orientation(self):
        if self.quaternion is not None and (
            "yaw" in self.model_fields_set or not 0.999 <= math.hypot(*self.quaternion) <= 1.001
        ):
            raise ValueError("Use one unit wxyz quaternion or a downward-grasp yaw.")
        return self


class PickPlace(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    object: str = Field(min_length=1, max_length=80)
    destination: str = Field(min_length=1, max_length=80)
    grasp_offset: tuple[float, float, float] = Field(
        description="Fingertip center at grasp, local to the movable item in meters."
    )
    release_offset: tuple[float, float, float] = Field(
        description="Fingertip center at release, local to the receiving surface in meters."
    )
    yaw: float = Field(default=0, ge=-360, le=360)
    clearance: float = Field(default=0.13, ge=0.05, le=0.35)
