"""Validated training actions and reproducible job evidence."""

from datetime import UTC, datetime
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from .task import TASK_ID


class TrainingRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    iterations: int = Field(default=1500, ge=10, le=3000)
    num_envs: int = Field(default=256, ge=32, le=512)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)


class JobRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    job_id: UUID


class Evaluation(BaseModel):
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


class TrainingJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    task: Literal["Workshop-Go2-Walk-v1"] = TASK_ID
    asset_id: Literal["unitree_go2"] = "unitree_go2"
    entity_id: str
    agent_run_id: UUID
    scene_id: str
    scene_version: int
    episode: int
    request: TrainingRequest
    device: str
    status: Literal["starting", "training", "evaluating", "succeeded", "failed", "cancelled"] = (
        "starting"
    )
    iteration: int = 0
    metrics: dict[str, float] = Field(default_factory=dict)
    directory: str
    checkpoint: str | None = None
    evaluation: Evaluation | None = None
    baseline: Evaluation | None = None
    versions: dict[str, str] = Field(default_factory=dict)
    checkpoint_sha256: str | None = None
    message: str = "Preparing mjlab training."

    @property
    def active(self):
        return self.status in ("starting", "training", "evaluating")
