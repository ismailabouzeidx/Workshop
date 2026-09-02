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


class SceneObject(BaseModel):
  id: str
  name: str
  kind: Literal["robot", "primitive", "stairs"]
  position: list[float]
  yaw_deg: float = 0.0
  color: str | None = None
  shape: str | None = None
  dimensions: list[float] | None = None
  dynamic: bool = False
  details: dict[str, Any] = Field(default_factory=dict)


class SceneState(BaseModel):
  backend: Literal["mujoco", "memory"]
  available: bool
  viewer_running: bool = False
  playing: bool = False
  simulation_time_s: float = 0.0
  revision: int = 0
  objects: list[SceneObject] = Field(default_factory=list)
  last_error: str | None = None


class WorkshopState(BaseModel):
  backend: str
  mjlab_available: bool
  agent_backend: str
  agent_model: str | None = None
  agent_configured: bool = False
  environment_id: str | None = None
  checkpoint_id: str | None = None
  checkpoint_name: str | None = None
  simulation_status: Literal["idle", "ready", "running"] = "idle"
  latest_rollout: RolloutResult | None = None
  scene: SceneState | None = None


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
