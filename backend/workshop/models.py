from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class EnvironmentInfo(BaseModel):
  id: str
  label: str
  robot: str = "Unitree G1"
  family: str
  backend: str


class MjlabTaskInfo(BaseModel):
  id: str
  label: str
  category: str
  terrain: str
  robot: str = "Unitree G1"
  family: str
  backend: str
  episode_length_s: float
  physics_dt_s: float
  decimation: int
  policy_hz: float
  managers: dict[str, list[str]] = Field(default_factory=dict)
  experiment_name: str
  default_max_iterations: int
  default_num_steps_per_env: int
  save_interval: int
  training_supported: bool = True


class TrainingDraft(BaseModel):
  num_envs: int = 4096
  max_iterations: int = 30_000
  learning_rate: float = 1.0e-3
  seed: int = 42
  video: bool = True
  run_name: str = "workshop"
  status: Literal["draft", "validated"] = "draft"


class TrainingReadiness(BaseModel):
  ready: bool
  task_id: str
  command: str
  checks: list[str] = Field(default_factory=list)
  warnings: list[str] = Field(default_factory=list)


class MjlabWorkspaceState(BaseModel):
  task: MjlabTaskInfo | None = None
  training: TrainingDraft = Field(default_factory=TrainingDraft)
  readiness: TrainingReadiness | None = None


class CheckpointInfo(BaseModel):
  id: str
  name: str
  run_name: str
  step: int
  modified_at: datetime
  size_bytes: int
  environment_id: str | None = None


class RolloutStats(BaseModel):
  duration_s: float
  survived_s: float
  falls: int
  mean_reward: float
  total_reward: float
  commanded_velocity_mps: float
  achieved_velocity_mps: float
  velocity_tracking_error_mps: float
  lateral_velocity_rms_mps: float
  torso_tilt_mean_deg: float
  torso_tilt_max_deg: float
  minimum_base_height_m: float
  steps: int
  reward_components: dict[str, float] = Field(default_factory=dict)


class RolloutResult(BaseModel):
  id: str
  created_at: datetime
  environment_id: str
  checkpoint_id: str
  checkpoint_name: str
  status: Literal["complete", "failed"]
  backend: str
  seed: int
  video_url: str | None = None
  stats: RolloutStats
  warnings: list[str] = Field(default_factory=list)


class WorkshopState(BaseModel):
  backend: str
  mjlab_available: bool
  workspace_mode: Literal["mjlab"] = "mjlab"
  agent_backend: str
  agent_model: str | None = None
  agent_configured: bool = False
  environment_id: str | None = None
  checkpoint_id: str | None = None
  checkpoint_name: str | None = None
  simulation_status: Literal["idle", "ready", "running"] = "idle"
  latest_rollout: RolloutResult | None = None
  workspace: MjlabWorkspaceState = Field(default_factory=MjlabWorkspaceState)


class ToolEvent(BaseModel):
  id: str
  tool: str
  status: Literal["queued", "running", "complete", "error"]
  summary: str
  duration_ms: int | None = None


class ChatRequest(BaseModel):
  message: str = Field(min_length=1, max_length=4_000)


class ChatResponse(BaseModel):
  message: str
  tools: list[ToolEvent] = Field(default_factory=list)
  rollout: RolloutResult | None = None
  state: WorkshopState


class ToolRequest(BaseModel):
  arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResponse(BaseModel):
  result: Any
  event: ToolEvent
