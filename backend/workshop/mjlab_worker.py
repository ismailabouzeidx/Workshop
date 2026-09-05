"""Isolated mjlab worker used by Workshop's structured simulator tools.

This module intentionally has no web or agent code. It is launched with the
mjlab virtual environment so the lightweight API process does not need to load
CUDA, MuJoCo Warp, or policy checkpoints itself.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path


def _write_json(path: str, payload: dict) -> None:
  output = Path(path)
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(payload, indent=2))


def list_environments(output: str) -> None:
  import mjlab.tasks  # noqa: F401 - import populates the task registry
  from mjlab.tasks.registry import list_tasks

  _write_json(output, {"environments": list_tasks()})


def _task_parts(task_id: str) -> tuple[str, str, str]:
  parts = task_id.removeprefix("Mjlab-").split("-")
  category = parts[0] if parts else "Task"
  robot_start = next((index for index, part in enumerate(parts) if part == "Unitree"), len(parts))
  terrain = " ".join(parts[1:robot_start]).replace("Bev", " BEV") or "Custom"
  robot = " ".join(parts[robot_start:]) or "Unknown"
  return category, terrain, robot


def describe_tasks(output: str) -> None:
  import mjlab.tasks  # noqa: F401 - import populates the task registry
  from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

  tasks = []
  manager_names = (
    "observations",
    "actions",
    "rewards",
    "terminations",
    "events",
    "commands",
    "curriculum",
    "metrics",
  )
  for task_id in list_tasks():
    if "Unitree-G1" not in task_id:
      continue
    env_cfg = load_env_cfg(task_id)
    rl_cfg = load_rl_cfg(task_id)
    category, terrain, robot = _task_parts(task_id)
    timestep = float(env_cfg.sim.mujoco.timestep)
    policy_dt = timestep * int(env_cfg.decimation)
    tasks.append(
      {
        "id": task_id,
        "label": f"{category} · {terrain}",
        "category": category,
        "terrain": terrain,
        "robot": robot,
        "family": f"{terrain.lower()} {category.lower()}",
        "backend": "mjlab",
        "episode_length_s": float(env_cfg.episode_length_s),
        "physics_dt_s": timestep,
        "decimation": int(env_cfg.decimation),
        "policy_hz": round(1.0 / policy_dt, 3),
        "managers": {
          name: list(getattr(env_cfg, name).keys()) for name in manager_names
        },
        "experiment_name": str(rl_cfg.experiment_name),
        "default_max_iterations": int(rl_cfg.max_iterations),
        "default_num_steps_per_env": int(rl_cfg.num_steps_per_env),
        "save_interval": int(rl_cfg.save_interval),
        "training_supported": True,
      }
    )
  _write_json(output, {"tasks": tasks})


def _mean(values: list[float]) -> float:
  return sum(values) / len(values) if values else 0.0


def run_rollout(args: argparse.Namespace) -> None:
  import mediapy as media
  import numpy as np
  import torch

  import mjlab.tasks  # noqa: F401 - import populates the task registry
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.utils.torch import configure_torch_backends

  configure_torch_backends()
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  env_cfg = load_env_cfg(args.environment, play=True)
  agent_cfg = load_rl_cfg(args.environment)
  env_cfg.scene.num_envs = 1
  env_cfg.seed = args.seed
  env_cfg.viewer.height = args.height
  env_cfg.viewer.width = args.width

  raw_env = None
  frames: list[np.ndarray] = []
  warnings: list[str] = []
  try:
    render_mode = None if args.no_render else "rgb_array"
    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.environment) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(
      args.checkpoint,
      load_cfg={"actor": True},
      strict=True,
      map_location=device,
    )
    policy = runner.get_inference_policy(device=device)

    observations = env.get_observations()
    step_dt = float(raw_env.step_dt)
    num_steps = max(1, math.ceil(args.duration / step_dt))
    target_fps = min(args.fps, 1.0 / step_dt)
    render_every = max(1, round(1.0 / (step_dt * target_fps)))

    rewards: list[float] = []
    commanded_speeds: list[float] = []
    achieved_speeds: list[float] = []
    tracking_errors: list[float] = []
    lateral_velocities: list[float] = []
    torso_tilts: list[float] = []
    base_heights: list[float] = []
    reward_components: dict[str, list[float]] = {}
    falls = 0
    first_fall_step: int | None = None

    with torch.inference_mode():
      for step in range(num_steps):
        actions = policy(observations)
        observations, reward, dones, extras = env.step(actions)

        reward_value = float(reward[0].detach().cpu())
        rewards.append(reward_value)
        timeout = bool(extras.get("time_outs", torch.zeros_like(dones))[0].detach().cpu())
        done = bool(dones[0].detach().cpu())
        if done and not timeout:
          falls += 1
          if first_fall_step is None:
            first_fall_step = step + 1

        robot = raw_env.scene["robot"]
        command = raw_env.command_manager.get_command("twist")[0]
        actual = robot.data.root_link_lin_vel_b[0]
        commanded_xy = command[:2]
        actual_xy = actual[:2]
        commanded_speeds.append(float(torch.linalg.vector_norm(commanded_xy).detach().cpu()))
        achieved_speeds.append(float(torch.linalg.vector_norm(actual_xy).detach().cpu()))
        tracking_errors.append(float(torch.linalg.vector_norm(commanded_xy - actual_xy).detach().cpu()))
        lateral_velocities.append(float(actual[1].detach().cpu()))
        gravity_z = float(torch.clamp(robot.data.projected_gravity_b[0, 2], -1.0, 1.0).detach().cpu())
        torso_tilts.append(math.degrees(math.acos(-gravity_z)))
        base_heights.append(float(robot.data.root_link_pos_w[0, 2].detach().cpu()))

        for name, values in raw_env.reward_manager.get_active_iterable_terms(0):
          reward_components.setdefault(name, []).append(float(values[0]))

        if not args.no_render and (step % render_every == 0 or step == num_steps - 1):
          try:
            frame = raw_env.render()
            if frame is not None:
              array = np.asarray(frame)
              if array.ndim == 4:
                array = array[0]
              frames.append(array.astype(np.uint8, copy=False))
          except Exception as error:
            warnings.append(f"Offscreen rendering stopped early: {error}")
            args.no_render = True

    actual_duration = num_steps * step_dt
    survived_s = actual_duration if first_fall_step is None else first_fall_step * step_dt
    lateral_rms = math.sqrt(_mean([value * value for value in lateral_velocities]))
    stats = {
      "duration_s": round(actual_duration, 4),
      "survived_s": round(survived_s, 4),
      "falls": falls,
      "mean_reward": round(_mean(rewards) / step_dt, 5),
      "total_reward": round(sum(rewards), 5),
      "commanded_velocity_mps": round(_mean(commanded_speeds), 5),
      "achieved_velocity_mps": round(_mean(achieved_speeds), 5),
      "velocity_tracking_error_mps": round(_mean(tracking_errors), 5),
      "lateral_velocity_rms_mps": round(lateral_rms, 5),
      "torso_tilt_mean_deg": round(_mean(torso_tilts), 4),
      "torso_tilt_max_deg": round(max(torso_tilts, default=0.0), 4),
      "minimum_base_height_m": round(min(base_heights, default=0.0), 5),
      "steps": num_steps,
      "reward_components": {
        name: round(_mean(values), 5) for name, values in reward_components.items()
      },
    }

    if frames and not args.no_render:
      video_path = Path(args.video)
      video_path.parent.mkdir(parents=True, exist_ok=True)
      media.write_video(str(video_path), frames, fps=target_fps)

    _write_json(args.output, {"stats": stats, "warnings": warnings, "device": device})
  finally:
    if raw_env is not None:
      raw_env.close()


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Workshop mjlab worker")
  commands = parser.add_subparsers(dest="operation", required=True)

  list_command = commands.add_parser("list-environments")
  list_command.add_argument("--output", required=True)

  describe_command = commands.add_parser("describe-tasks")
  describe_command.add_argument("--output", required=True)

  rollout = commands.add_parser("run-rollout")
  rollout.add_argument("--environment", required=True)
  rollout.add_argument("--checkpoint", required=True)
  rollout.add_argument("--duration", type=float, required=True)
  rollout.add_argument("--seed", type=int, default=42)
  rollout.add_argument("--output", required=True)
  rollout.add_argument("--video", required=True)
  rollout.add_argument("--device")
  rollout.add_argument("--width", type=int, default=640)
  rollout.add_argument("--height", type=int, default=360)
  rollout.add_argument("--fps", type=float, default=30.0)
  rollout.add_argument("--no-render", action="store_true")
  return parser


def main() -> None:
  args = build_parser().parse_args()
  if args.operation == "list-environments":
    list_environments(args.output)
  elif args.operation == "describe-tasks":
    describe_tasks(args.output)
  else:
    run_rollout(args)


if __name__ == "__main__":
  main()
