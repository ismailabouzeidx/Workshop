from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import (
  CheckpointInfo,
  EnvironmentInfo,
  MjlabTaskInfo,
  MjlabWorkspaceState,
  RolloutResult,
  RolloutStats,
  TrainingDraft,
  TrainingReadiness,
  WorkshopState,
)
G1_ENVIRONMENTS = (
  "Mjlab-Tracking-Flat-Unitree-G1",
  "Mjlab-Tracking-Flat-Unitree-G1-No-State-Estimation",
  "Mjlab-Velocity-Flat-Unitree-G1",
  "Mjlab-Velocity-HighStairs-Unitree-G1",
  "Mjlab-Velocity-HighStairsBev-Unitree-G1",
  "Mjlab-Velocity-RealisticStairs-Unitree-G1",
  "Mjlab-Velocity-RealisticStairsRobust-Unitree-G1",
  "Mjlab-Velocity-Rough-Unitree-G1",
  "Mjlab-Velocity-Stairs-Unitree-G1",
  "Mjlab-Velocity-SteepStairs-Unitree-G1",
)


class ToolError(RuntimeError):
  """A safe, user-presentable simulator tool failure."""


@dataclass(frozen=True)
class _CheckpointRecord:
  info: CheckpointInfo
  path: Path


def _environment_family(environment_id: str) -> str:
  if "Tracking" in environment_id:
    return "motion tracking"
  if "RealisticStairs" in environment_id:
    return "realistic stair locomotion"
  if "HighStairs" in environment_id:
    return "high-stair locomotion"
  if "SteepStairs" in environment_id:
    return "steep-stair locomotion"
  if "Stairs" in environment_id:
    return "stair locomotion"
  if "Rough" in environment_id:
    return "rough-terrain locomotion"
  return "flat-ground locomotion"


def _environment_label(environment_id: str) -> str:
  label = environment_id.removeprefix("Mjlab-").replace("-Unitree-G1", "")
  return label.replace("-", " · ")


def _task_terrain(environment_id: str) -> str:
  return (
    environment_id.removeprefix("Mjlab-")
    .replace("-Unitree-G1-No-State-Estimation", "")
    .replace("-Unitree-G1", "")
    .split("-", 1)[-1]
    .replace("Bev", " BEV")
    .replace("-", " ")
  )


def _demo_task(environment_id: str) -> MjlabTaskInfo:
  category = "Tracking" if "Tracking" in environment_id else "Velocity"
  terrain = _task_terrain(environment_id)
  tracking = category == "Tracking"
  rough = any(value in environment_id for value in ("Stairs", "Rough"))
  managers = {
    "observations": ["actor", "critic"],
    "actions": ["joint_position"],
    "rewards": (
      ["motion_body_pos", "motion_body_ori", "action_rate_l2", "joint_limit"]
      if tracking
      else ["track_linear_velocity", "track_angular_velocity", "upright", "action_rate_l2"]
    ),
    "terminations": ["time_out", "fell_over"] + (["terrain_bounds"] if rough else []),
    "events": ["reset_scene", "reset_robot", "randomize_actuators"],
    "commands": ["motion" if tracking else "twist"],
    "curriculum": [] if tracking else ["terrain_levels"],
    "metrics": [] if tracking else ["velocity_tracking"],
  }
  return MjlabTaskInfo(
    id=environment_id,
    label=f"{category} · {terrain}",
    category=category,
    terrain=terrain,
    family=_environment_family(environment_id),
    backend="demo",
    episode_length_s=10.0 if tracking else 20.0,
    physics_dt_s=0.005,
    decimation=4,
    policy_hz=50.0,
    managers=managers,
    experiment_name="g1_tracking" if tracking else "g1_velocity",
    default_max_iterations=30_000,
    default_num_steps_per_env=24,
    save_interval=500 if tracking else 50,
  )


class WorkshopRuntime:
  """Stateful, evaluation-only boundary around an mjlab subprocess.

  The web agent never receives filesystem or shell access. It can only invoke the
  methods on this class through the registered tool schemas.
  """

  def __init__(
    self,
    *,
    backend_mode: str | None = None,
    mjlab_root: str | Path | None = None,
    data_dir: str | Path | None = None,
  ) -> None:
    self.project_root = Path(__file__).resolve().parents[2]
    configured_root = mjlab_root or os.getenv("WORKSHOP_MJLAB_ROOT", "/home/ismo/mjlab")
    self.mjlab_root = Path(configured_root).expanduser().resolve()
    configured_python = os.getenv("WORKSHOP_MJLAB_PYTHON")
    self.mjlab_python = (
      Path(configured_python).expanduser().resolve()
      if configured_python
      else self.mjlab_root / ".venv" / "bin" / "python"
    )
    requested_mode = (backend_mode or os.getenv("WORKSHOP_BACKEND", "auto")).lower()
    detected = self.mjlab_root.is_dir() and self.mjlab_python.is_file()
    self.backend = "mjlab" if requested_mode == "mjlab" or (requested_mode == "auto" and detected) else "demo"
    if self.backend == "mjlab" and not detected:
      raise ToolError(
        "The mjlab backend was requested, but WORKSHOP_MJLAB_ROOT or "
        "WORKSHOP_MJLAB_PYTHON is not usable."
      )

    self.data_dir = Path(data_dir or os.getenv("WORKSHOP_DATA_DIR", self.project_root / "outputs")).resolve()
    self.rollouts_dir = self.data_dir / "rollouts"
    self.rollouts_dir.mkdir(parents=True, exist_ok=True)
    self._lock = threading.RLock()
    self._environment_cache: list[EnvironmentInfo] | None = None
    self._task_cache: list[MjlabTaskInfo] | None = None
    self._checkpoint_index: dict[str, _CheckpointRecord] = {}
    self._selected_task: MjlabTaskInfo | None = None
    self._selected_environment: EnvironmentInfo | None = None
    self._selected_checkpoint: _CheckpointRecord | None = None
    self._training_draft = TrainingDraft()
    self._training_readiness: TrainingReadiness | None = None
    self._simulation_status = "idle"
    self._latest_rollout: RolloutResult | None = self._load_latest_rollout()
  @property
  def mjlab_available(self) -> bool:
    return self.mjlab_root.is_dir() and self.mjlab_python.is_file()

  def state(
    self,
    agent_backend: str = "openai",
    agent_model: str | None = None,
    agent_configured: bool = False,
  ) -> WorkshopState:
    with self._lock:
      return WorkshopState(
        backend=self.backend,
        mjlab_available=self.mjlab_available,
        agent_backend=agent_backend,
        agent_model=agent_model,
        agent_configured=agent_configured,
        environment_id=self._selected_environment.id if self._selected_environment else None,
        checkpoint_id=self._selected_checkpoint.info.id if self._selected_checkpoint else None,
        checkpoint_name=self._selected_checkpoint.info.name if self._selected_checkpoint else None,
        simulation_status=self._simulation_status,
        latest_rollout=self._latest_rollout,
        workspace=MjlabWorkspaceState(
          task=self._selected_task,
          training=self._training_draft,
          readiness=self._training_readiness,
        ),
      )

  def close(self) -> None:
    pass

  def list_environments(self) -> list[EnvironmentInfo]:
    with self._lock:
      if self._environment_cache is not None:
        return self._environment_cache
      ids = [task.id for task in self.list_mjlab_tasks()]
      self._environment_cache = [
        EnvironmentInfo(
          id=environment_id,
          label=_environment_label(environment_id),
          family=_environment_family(environment_id),
          backend=self.backend,
        )
        for environment_id in ids
        if "Unitree-G1" in environment_id
      ]
      return self._environment_cache

  def list_mjlab_tasks(self) -> list[MjlabTaskInfo]:
    with self._lock:
      if self._task_cache is not None:
        return self._task_cache
      self._task_cache = (
        self._discover_mjlab_tasks()
        if self.backend == "mjlab"
        else [_demo_task(environment_id) for environment_id in G1_ENVIRONMENTS]
      )
      return self._task_cache

  def select_mjlab_task(self, task_id: str) -> MjlabTaskInfo:
    with self._lock:
      task = next((item for item in self.list_mjlab_tasks() if item.id == task_id), None)
      if task is None:
        matches = [item for item in self.list_mjlab_tasks() if task_id.lower() in item.id.lower()]
        if len(matches) == 1:
          task = matches[0]
      if task is None:
        raise ToolError(f"Unknown or unsupported mjlab G1 task: {task_id}")
      self._selected_task = task
      self._selected_environment = EnvironmentInfo(
        id=task.id,
        label=task.label,
        robot=task.robot,
        family=task.family,
        backend=task.backend,
      )
      self._selected_checkpoint = None
      self._simulation_status = "ready"
      self._training_draft = TrainingDraft(max_iterations=task.default_max_iterations)
      self._training_readiness = None
      return task

  def inspect_mjlab_workspace(self) -> MjlabWorkspaceState:
    with self._lock:
      return MjlabWorkspaceState(
        task=self._selected_task,
        training=self._training_draft,
        readiness=self._training_readiness,
      )

  def configure_training_draft(
    self,
    num_envs: int,
    max_iterations: int,
    learning_rate: float,
    seed: int,
    video: bool,
    run_name: str,
  ) -> TrainingDraft:
    with self._lock:
      if self._selected_task is None:
        raise ToolError("Select an mjlab task before configuring training.")
      if not 1 <= num_envs <= 16_384:
        raise ToolError("num_envs must be between 1 and 16384.")
      if not 1 <= max_iterations <= 1_000_000:
        raise ToolError("max_iterations must be between 1 and 1000000.")
      if not 1.0e-6 <= learning_rate <= 1.0:
        raise ToolError("learning_rate must be between 0.000001 and 1.0.")
      if not 0 <= seed <= 2_147_483_647:
        raise ToolError("seed must be between 0 and 2147483647.")
      clean_name = re.sub(r"[^a-zA-Z0-9._-]+", "-", run_name.strip()).strip("-._")
      if not clean_name or len(clean_name) > 64:
        raise ToolError("run_name must contain 1-64 letters, numbers, dots, dashes, or underscores.")
      self._training_draft = TrainingDraft(
        num_envs=num_envs,
        max_iterations=max_iterations,
        learning_rate=learning_rate,
        seed=seed,
        video=video,
        run_name=clean_name,
      )
      self._training_readiness = None
      return self._training_draft

  def validate_training_draft(self) -> TrainingReadiness:
    with self._lock:
      if self._selected_task is None:
        raise ToolError("Select an mjlab task before validating training.")
      task = self._selected_task
      draft = self._training_draft
      checks = [
        f"Registered task: {task.id}",
        f"Manager graph: {sum(len(terms) for terms in task.managers.values())} configured terms",
        f"Parallel worlds: {draft.num_envs}",
        f"RSL-RL iterations: {draft.max_iterations}",
      ]
      warnings: list[str] = []
      if task.category == "Tracking":
        warnings.append("Motion tracking requires a registry name or local motion file at launch.")
      if self.backend != "mjlab":
        warnings.append("The demo backend can validate the plan but cannot launch real mjlab training.")
      video_flag = " --video True" if draft.video else ""
      command = (
        f"uv run train {task.id} "
        f"--env.scene.num-envs {draft.num_envs} "
        f"--agent.max-iterations {draft.max_iterations} "
        f"--agent.algorithm.learning-rate {draft.learning_rate:g} "
        f"--agent.seed {draft.seed} "
        f"--agent.run-name {draft.run_name}{video_flag}"
      )
      ready = self.backend == "mjlab" and task.training_supported
      self._training_draft = draft.model_copy(update={"status": "validated"})
      self._training_readiness = TrainingReadiness(
        ready=ready,
        task_id=task.id,
        command=command,
        checks=checks,
        warnings=warnings,
      )
      return self._training_readiness

  def load_environment(self, environment_id: str) -> EnvironmentInfo:
    task = self.select_mjlab_task(environment_id)
    return EnvironmentInfo(
      id=task.id,
      label=task.label,
      robot=task.robot,
      family=task.family,
      backend=task.backend,
    )

  def reset_environment(self, seed: int = 42) -> dict[str, Any]:
    with self._lock:
      if self._selected_environment is None:
        raise ToolError("Load an environment before resetting it.")
      if not 0 <= seed <= 2_147_483_647:
        raise ToolError("Seed must be between 0 and 2147483647.")
      self._simulation_status = "ready"
      return {
        "environment_id": self._selected_environment.id,
        "seed": seed,
        "status": "reset_pending_rollout",
        "note": "Each bounded rollout starts from a fresh mjlab reset with this seed.",
      }

  def start_simulation(self) -> dict[str, str]:
    with self._lock:
      if self._selected_environment is None:
        raise ToolError("Load an environment before starting simulation.")
      self._simulation_status = "running"
      return {"status": "running", "environment_id": self._selected_environment.id}

  def stop_simulation(self) -> dict[str, str]:
    with self._lock:
      self._simulation_status = "ready" if self._selected_environment else "idle"
      return {"status": self._simulation_status}

  def inspect_simulation_state(self) -> dict[str, Any]:
    state = self.state().model_dump(mode="json")
    state.pop("agent_backend", None)
    state.pop("agent_model", None)
    state.pop("agent_configured", None)
    return state

  def list_checkpoints(self, limit: int = 40) -> list[CheckpointInfo]:
    if not 1 <= limit <= 250:
      raise ToolError("Checkpoint limit must be between 1 and 250.")
    with self._lock:
      if self.backend == "demo":
        now = datetime.now(timezone.utc)
        info = CheckpointInfo(
          id="demo_g1_policy_v1",
          name="demo_g1_policy_v1",
          run_name="workshop_demo",
          step=42000,
          modified_at=now,
          size_bytes=0,
          environment_id="Mjlab-Velocity-Flat-Unitree-G1",
        )
        self._checkpoint_index = {info.id: _CheckpointRecord(info=info, path=Path("demo://policy"))}
        return [info]

      records: list[_CheckpointRecord] = []
      for root in self._checkpoint_roots():
        if not root.is_dir():
          continue
        candidates = set(root.rglob("model_*.pt"))
        candidates.update(root.rglob("checkpoint_*.pt"))
        for path in candidates:
          try:
            stat = path.stat()
          except OSError:
            continue
          run_name = path.parent.name
          step_match = re.search(r"(\d+)(?=\.pt$)", path.name)
          checkpoint_id = "ckpt_" + hashlib.sha256(str(path).encode()).hexdigest()[:14]
          info = CheckpointInfo(
            id=checkpoint_id,
            name=path.name,
            run_name=run_name,
            step=int(step_match.group(1)) if step_match else 0,
            modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
            size_bytes=stat.st_size,
            environment_id=self._infer_checkpoint_environment(path),
          )
          records.append(_CheckpointRecord(info=info, path=path.resolve()))

      records.sort(key=lambda item: (item.info.modified_at, item.info.step), reverse=True)
      max_index = int(os.getenv("WORKSHOP_CHECKPOINT_INDEX_LIMIT", "1000"))
      self._checkpoint_index = {record.info.id: record for record in records[:max_index]}
      return [record.info for record in records[:limit]]

  def load_checkpoint(self, checkpoint: str = "latest") -> CheckpointInfo:
    with self._lock:
      checkpoints = self.list_checkpoints(limit=250)
      if not checkpoints:
        raise ToolError("No policy checkpoints were found in the configured checkpoint roots.")

      if checkpoint.lower() == "latest":
        selected = None
        if self._selected_environment:
          selected = next(
            (item for item in checkpoints if item.environment_id == self._selected_environment.id),
            None,
          )
        selected = selected or checkpoints[0]
      else:
        matches = [
          item
          for item in checkpoints
          if item.id == checkpoint or item.name == checkpoint or item.run_name == checkpoint
        ]
        if not matches:
          raise ToolError(f"Checkpoint not found in the allowlisted roots: {checkpoint}")
        selected = matches[0]

      record = self._checkpoint_index[selected.id]
      if self._selected_environment and selected.environment_id:
        selected_family = "Tracking" if "Tracking" in self._selected_environment.id else "Velocity"
        checkpoint_family = "Tracking" if "Tracking" in selected.environment_id else "Velocity"
        if selected_family != checkpoint_family:
          raise ToolError(
            f"Checkpoint {selected.name} is for {checkpoint_family.lower()} tasks, "
            f"not the loaded {selected_family.lower()} environment."
          )
      self._selected_checkpoint = record
      return selected

  def run_rollout(self, duration_s: float = 10.0, render_video: bool = True, seed: int = 42) -> RolloutResult:
    if not 0.5 <= duration_s <= 60.0:
      raise ToolError("Rollout duration must be between 0.5 and 60 seconds.")
    if not 0 <= seed <= 2_147_483_647:
      raise ToolError("Seed must be between 0 and 2147483647.")

    with self._lock:
      if self._selected_environment is None:
        raise ToolError("Load an environment before running a rollout.")
      if self._selected_checkpoint is None:
        raise ToolError("Load a policy checkpoint before running a rollout.")
      if self._simulation_status != "running":
        raise ToolError("Start the simulation before running a rollout.")

      rollout_id = uuid.uuid4().hex
      rollout_dir = self.rollouts_dir / rollout_id
      rollout_dir.mkdir(parents=True, exist_ok=False)
      try:
        if self.backend == "mjlab":
          result = self._run_mjlab_rollout(rollout_id, rollout_dir, duration_s, render_video, seed)
        else:
          result = self._run_demo_rollout(rollout_id, rollout_dir, duration_s, render_video, seed)
      except Exception:
        self._simulation_status = "ready"
        raise

      self._latest_rollout = result
      self._simulation_status = "ready"
      self._write_rollout_record(result, rollout_dir)
      return result

  def retrieve_rollout_result(self, rollout_id: str = "latest") -> RolloutResult:
    with self._lock:
      if rollout_id == "latest" and self._latest_rollout is not None:
        return self._latest_rollout
      record_path = self.rollouts_dir / rollout_id / "result.json"
      if not record_path.is_file():
        raise ToolError(f"Rollout result not found: {rollout_id}")
      return RolloutResult.model_validate_json(record_path.read_text())

  def get_episode_statistics(self, rollout_id: str = "latest") -> RolloutStats:
    return self.retrieve_rollout_result(rollout_id).stats

  def get_video_path(self, rollout_id: str) -> Path:
    result = self.retrieve_rollout_result(rollout_id)
    if result.video_url is None:
      raise ToolError(f"Rollout {result.id} has no rendered video.")
    path = self.rollouts_dir / result.id / "rollout.mp4"
    if not path.is_file():
      raise ToolError(f"Video file for rollout {result.id} is missing.")
    return path

  def _discover_mjlab_tasks(self) -> list[MjlabTaskInfo]:
    output_path = self.data_dir / f"tasks-{uuid.uuid4().hex}.json"
    command = [
      str(self.mjlab_python),
      str(Path(__file__).with_name("mjlab_worker.py")),
      "describe-tasks",
      "--output",
      str(output_path),
    ]
    try:
      process = subprocess.run(
        command,
        cwd=self.mjlab_root,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
      )
      if process.returncode != 0 or not output_path.is_file():
        detail = (process.stderr or process.stdout).strip().splitlines()[-1:] or ["unknown error"]
        raise ToolError(f"mjlab task discovery failed: {detail[0]}")
      payload = json.loads(output_path.read_text())
      return [MjlabTaskInfo.model_validate(item) for item in payload["tasks"]]
    finally:
      output_path.unlink(missing_ok=True)

  def _discover_mjlab_environments(self) -> list[str]:
    output_path = self.data_dir / f"envs-{uuid.uuid4().hex}.json"
    command = [
      str(self.mjlab_python),
      str(Path(__file__).with_name("mjlab_worker.py")),
      "list-environments",
      "--output",
      str(output_path),
    ]
    try:
      process = subprocess.run(
        command,
        cwd=self.mjlab_root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
      )
      if process.returncode != 0 or not output_path.is_file():
        detail = (process.stderr or process.stdout).strip().splitlines()[-1:] or ["unknown error"]
        raise ToolError(f"mjlab environment discovery failed: {detail[0]}")
      payload = json.loads(output_path.read_text())
      return list(payload["environments"])
    finally:
      output_path.unlink(missing_ok=True)

  def _checkpoint_roots(self) -> list[Path]:
    configured = os.getenv("WORKSHOP_CHECKPOINT_ROOTS")
    if configured:
      return [Path(value).expanduser().resolve() for value in configured.split(os.pathsep) if value]
    return [self.mjlab_root / "logs" / "rsl_rl"]

  def _infer_checkpoint_environment(self, path: Path) -> str | None:
    text = " ".join(part.lower().replace("-", "_") for part in path.parts[-4:])
    if "tracking" in text:
      return "Mjlab-Tracking-Flat-Unitree-G1"
    if "realistic_stairs_robust" in text:
      return "Mjlab-Velocity-RealisticStairsRobust-Unitree-G1"
    if "realistic_stairs" in text:
      return "Mjlab-Velocity-RealisticStairs-Unitree-G1"
    if "high_stairs_bev" in text:
      return "Mjlab-Velocity-HighStairsBev-Unitree-G1"
    if "steep_stairs" in text:
      return "Mjlab-Velocity-SteepStairs-Unitree-G1"
    if "high_stairs" in text:
      return "Mjlab-Velocity-HighStairs-Unitree-G1"
    if "rough" in text:
      return "Mjlab-Velocity-Rough-Unitree-G1"
    if "stairs" in text:
      return "Mjlab-Velocity-Stairs-Unitree-G1"
    if "flat" in text:
      return "Mjlab-Velocity-Flat-Unitree-G1"

    env_path = path.parent / "params" / "env.yaml"
    try:
      env_text = env_path.read_text(errors="ignore").lower()
    except OSError:
      return None
    if "terrain_type: plane" in env_text:
      return "Mjlab-Velocity-Flat-Unitree-G1"
    if "realistic_stairs" in env_text and "robust" in env_text:
      return "Mjlab-Velocity-RealisticStairsRobust-Unitree-G1"
    if "realistic_stairs" in env_text:
      return "Mjlab-Velocity-RealisticStairs-Unitree-G1"
    if "very_steep_stairs" in env_text:
      return "Mjlab-Velocity-SteepStairs-Unitree-G1"
    if "challenge_stairs" in env_text:
      return "Mjlab-Velocity-HighStairs-Unitree-G1"
    if "easy_stairs" in env_text:
      return "Mjlab-Velocity-Stairs-Unitree-G1"
    if "terrain_type: generator" in env_text:
      return "Mjlab-Velocity-Rough-Unitree-G1"
    return None

  def _run_mjlab_rollout(
    self,
    rollout_id: str,
    rollout_dir: Path,
    duration_s: float,
    render_video: bool,
    seed: int,
  ) -> RolloutResult:
    assert self._selected_environment and self._selected_checkpoint
    worker_output = rollout_dir / "worker-result.json"
    video_path = rollout_dir / "rollout.mp4"
    command = [
      str(self.mjlab_python),
      str(Path(__file__).with_name("mjlab_worker.py")),
      "run-rollout",
      "--environment",
      self._selected_environment.id,
      "--checkpoint",
      str(self._selected_checkpoint.path),
      "--duration",
      str(duration_s),
      "--seed",
      str(seed),
      "--output",
      str(worker_output),
      "--video",
      str(video_path),
    ]
    if not render_video:
      command.append("--no-render")
    environment = os.environ.copy()
    environment.setdefault("MUJOCO_GL", "egl")
    environment.setdefault("PYTHONUNBUFFERED", "1")
    device = os.getenv("WORKSHOP_MJLAB_DEVICE")
    if device:
      command.extend(["--device", device])
    timeout = max(180, int(duration_s * 30 + 120))
    process = subprocess.run(
      command,
      cwd=self.mjlab_root,
      env=environment,
      capture_output=True,
      text=True,
      timeout=timeout,
      check=False,
    )
    if process.returncode != 0 or not worker_output.is_file():
      output = (process.stderr or process.stdout).strip().splitlines()
      detail = output[-1] if output else f"worker exited with code {process.returncode}"
      raise ToolError(f"mjlab rollout failed: {detail}")
    payload = json.loads(worker_output.read_text())
    worker_output.unlink(missing_ok=True)
    warnings = list(payload.get("warnings", []))
    has_video = render_video and video_path.is_file() and video_path.stat().st_size > 0
    if render_video and not has_video:
      warnings.append("Rollout completed, but offscreen rendering did not produce a video.")
    return RolloutResult(
      id=rollout_id,
      created_at=datetime.now(timezone.utc),
      environment_id=self._selected_environment.id,
      checkpoint_id=self._selected_checkpoint.info.id,
      checkpoint_name=self._selected_checkpoint.info.name,
      status="complete",
      backend="mjlab",
      seed=seed,
      video_url=f"/api/rollouts/{rollout_id}/video" if has_video else None,
      stats=RolloutStats.model_validate(payload["stats"]),
      warnings=warnings,
    )

  def _run_demo_rollout(
    self,
    rollout_id: str,
    rollout_dir: Path,
    duration_s: float,
    render_video: bool,
    seed: int,
  ) -> RolloutResult:
    assert self._selected_environment and self._selected_checkpoint
    phase = (seed % 31) / 31 * math.tau
    commanded = 0.8
    achieved = 0.73 + 0.015 * math.sin(phase)
    lateral = 0.13 + 0.015 * math.cos(phase)
    tracking_error = abs(commanded - achieved)
    steps = int(round(duration_s * 50))
    stats = RolloutStats(
      duration_s=round(duration_s, 3),
      survived_s=round(duration_s, 3),
      falls=0,
      mean_reward=1.42,
      total_reward=round(1.42 * duration_s, 3),
      commanded_velocity_mps=commanded,
      achieved_velocity_mps=round(achieved, 3),
      velocity_tracking_error_mps=round(tracking_error, 3),
      lateral_velocity_rms_mps=round(lateral, 3),
      torso_tilt_mean_deg=4.8,
      torso_tilt_max_deg=8.6,
      minimum_base_height_m=0.76,
      steps=steps,
      reward_components={
        "track_linear_velocity": 1.21,
        "upright": 0.38,
        "action_rate": -0.17,
      },
    )
    warnings = ["Demo backend: metrics are deterministic integration fixtures, not a physical simulation."]
    video_path = rollout_dir / "rollout.mp4"
    if render_video:
      try:
        self._render_demo_video(video_path, duration_s, phase)
      except Exception as error:  # Rendering is optional; preserve the stats result.
        warnings.append(f"Demo video rendering failed: {error}")
    has_video = video_path.is_file() and video_path.stat().st_size > 0
    return RolloutResult(
      id=rollout_id,
      created_at=datetime.now(timezone.utc),
      environment_id=self._selected_environment.id,
      checkpoint_id=self._selected_checkpoint.info.id,
      checkpoint_name=self._selected_checkpoint.info.name,
      status="complete",
      backend="demo",
      seed=seed,
      video_url=f"/api/rollouts/{rollout_id}/video" if has_video else None,
      stats=stats,
      warnings=warnings,
    )

  @staticmethod
  def _render_demo_video(path: Path, duration_s: float, phase: float) -> None:
    import cv2
    import numpy as np

    width, height, fps = 640, 360, 24
    writer = cv2.VideoWriter(
      str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
      raise RuntimeError("the MP4 encoder is unavailable")
    frame_count = max(1, int(duration_s * fps))
    try:
      for index in range(frame_count):
        t = index / fps
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (27, 38, 31)
        horizon = 232
        for x in range(-width, width * 2, 48):
          cv2.line(frame, (width // 2, horizon), (x, height), (53, 76, 61), 1)
        for y in range(horizon, height, 24):
          cv2.line(frame, (0, y), (width, y), (53, 76, 61), 1)
        center_x = int(width * 0.5 + 10 * math.sin(t * 5 + phase))
        center_y = 171 + int(3 * math.sin(t * 10 + phase))
        color = (175, 199, 181)
        cv2.circle(frame, (center_x, center_y - 62), 10, color, -1)
        cv2.line(frame, (center_x, center_y - 50), (center_x, center_y + 8), color, 10)
        arm = int(18 * math.sin(t * 7 + phase))
        cv2.line(frame, (center_x, center_y - 38), (center_x - 28, center_y - 5 + arm), color, 7)
        cv2.line(frame, (center_x, center_y - 38), (center_x + 28, center_y - 5 - arm), color, 7)
        stride = int(15 * math.sin(t * 7 + phase))
        cv2.line(frame, (center_x - 4, center_y + 7), (center_x - 16 + stride, center_y + 62), color, 9)
        cv2.line(frame, (center_x + 4, center_y + 7), (center_x + 16 - stride, center_y + 62), color, 9)
        cv2.putText(frame, "WORKSHOP DEMO ROLLOUT", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, .45, (142, 164, 149), 1, cv2.LINE_AA)
        cv2.putText(frame, f"t = {t:04.1f}s", (548, 28), cv2.FONT_HERSHEY_SIMPLEX, .38, (142, 164, 149), 1, cv2.LINE_AA)
        writer.write(frame)
    finally:
      writer.release()

  def _write_rollout_record(self, result: RolloutResult, rollout_dir: Path) -> None:
    (rollout_dir / "result.json").write_text(result.model_dump_json(indent=2))
    (self.rollouts_dir / "latest.json").write_text(result.model_dump_json(indent=2))

  def _load_latest_rollout(self) -> RolloutResult | None:
    path = self.rollouts_dir / "latest.json"
    if not path.is_file():
      return None
    try:
      return RolloutResult.model_validate_json(path.read_text())
    except Exception:
      return None
