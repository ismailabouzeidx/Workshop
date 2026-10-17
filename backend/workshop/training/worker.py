"""Headless subprocess adapter for mjlab environments and RSL-RL training."""

import argparse
import hashlib
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from .files import write_json
from .models import Evaluation, TrainingJob
from .task import environment_cfg, runner_cfg


def evaluate(checkpoint, directory, device, *, seed, capture=False, job=None):
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

    scene = (job.evaluation_scene or job.training_scene) if job else None
    cfg = environment_cfg(
        8,
        evaluation=True,
        seed=seed,
        **({"asset_id": job.asset_id, "scene": scene} if job else {}),
    )
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=device))
    try:
        runner = MjlabOnPolicyRunner(
            env, runner_cfg(seed=seed, request=job.request if job else None), device=device
        )
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device)
        obs, _ = env.reset()
        robot = env.unwrapped.scene["robot"]
        initial = robot.data.root_link_pos_w.clone()
        alive = torch.ones(8, dtype=torch.bool, device=device)
        reached = torch.zeros(8, dtype=torch.bool, device=device)
        max_height = initial[:, 2].clone()
        goal = None
        if job and job.request.task == "stairs":
            from ..terrain import terrain_goal

            goal = torch.tensor(terrain_goal(job.training_scene.terrain), device=device)
        velocities, errors, lifts, heights = [], [], [], []
        clearances, terrain_samples = [], []
        rough = scene and (scene.terrain.kind == "rough" or scene.source_environment is not None)
        frames = []
        # Failed episodes stay failed even though mjlab automatically resets them.
        # Evaluate from rest for 20 seconds; only the first episode counts.
        with torch.inference_mode():
            for step in range(1000):
                obs, _, done, _ = env.step(policy(obs))
                alive &= ~done.bool()
                velocity = robot.data.root_link_lin_vel_b[:, 0]
                if not torch.isfinite(velocity).all():
                    raise RuntimeError("Non-finite evaluation state.")
                velocities.append(velocity.clone())
                heights.append(robot.data.root_link_pos_w[:, 2].clone())
                if rough:
                    # Read mjlab's actual terrain rays; world Z alone is not
                    # body clearance on a height field. Use the nearest valid
                    # ray under the root and report time inside the rough patch.
                    root = robot.data.root_link_pos_w
                    scan = env.unwrapped.scene["terrain_scan"].data
                    distances = (scan.hit_pos_w[:, :, :2] - root[:, None, :2]).square().sum(-1)
                    nearest = distances.masked_fill(scan.distances < 0, float("inf")).argmin(1)
                    ground_z = scan.hit_pos_w[:, :, 2].gather(1, nearest[:, None]).squeeze(1)
                    clearances.append((root[:, 2] - ground_z).clone())
                    if scene.source_environment:
                        low, high = scene.source_environment.bounds
                        inside = (
                            (root[:, 0] >= low[0])
                            & (root[:, 0] <= high[0])
                            & (root[:, 1] >= low[1])
                            & (root[:, 1] <= high[1])
                        )
                    else:
                        inside = (root[:, :2].abs() < scene.terrain.size / 2).all(1)
                    terrain_samples.append(inside.float())
                max_height = torch.maximum(max_height, robot.data.root_link_pos_w[:, 2])
                errors.append((velocity - 0.5).abs())
                contact = env.unwrapped.scene["feet_ground_contact"].data.found
                lifts.append((~contact.bool()).float().mean())
                if goal is not None:
                    root = robot.data.root_link_pos_w
                    supported = contact.bool().reshape(8, -1).sum(dim=1) >= 2
                    on_top = ((root[:, :2] - goal[:2]).abs() < 0.6).all(dim=1)
                    clearance = root[:, 2] - goal[2]
                    reached |= alive & supported & on_top & (clearance >= 0.23) & (clearance <= 0.5)
                if capture and step % 2 == 0:
                    frames.append(
                        {
                            "time": (step + 1) * env.unwrapped.step_dt,
                            "position": robot.data.root_link_pos_w[0].tolist(),
                            "quaternion": robot.data.root_link_quat_w[0].tolist(),
                            "joints": [
                                {"name": name, "position": float(pos), "velocity": float(vel)}
                                for name, pos, vel in zip(
                                    robot.joint_names,
                                    robot.data.joint_pos[0],
                                    robot.data.joint_vel[0],
                                    strict=True,
                                )
                            ],
                            "bodies": [
                                {"name": name, "position": pose[:3], "quaternion": pose[3:]}
                                for name, pose in zip(
                                    robot.body_names,
                                    robot.data.body_link_pose_w[0].tolist(),
                                    strict=True,
                                )
                            ],
                            "episode_failed": not bool(alive[0]),
                        }
                    )
        # Survival is a separate requirement: reset/fallen episodes cannot pass
        # merely by receiving a high average velocity after a reset.
        survival = float(alive.float().mean())
        velocity = float(torch.stack(velocities)[100:].mean())
        error = float(torch.stack(errors)[100:].mean())
        distance = float((robot.data.root_link_pos_w[:, 0] - initial[:, 0]).mean())
        lift = float(torch.stack(lifts)[100:].mean())
        height = float(torch.stack(heights)[100:].mean())
        ascent = float((max_height - initial[:, 2]).mean())
        top_fraction = float(reached.float().mean())
        clearance = float(torch.stack(clearances)[100:].mean()) if clearances else None
        terrain_fraction = (
            float(torch.stack(terrain_samples)[100:].mean()) if terrain_samples else None
        )
        gate = (
            survival >= 0.875
            and error < 0.2
            and distance > 6
            and 0.1 < lift < 0.8
            and (clearance if clearance is not None else height) >= 0.23
        )
        if rough:
            gate = gate and terrain_fraction >= 0.5
        if goal is not None:
            gate = (
                survival >= 0.875
                and top_fraction >= 0.875
                and ascent >= job.training_scene.terrain.step_height * 2
                and distance > 2
            )
        result = Evaluation(
            seed=seed,
            environments=8,
            seconds=1000 * env.unwrapped.step_dt,
            command_m_s=0.5,
            survival_fraction=survival,
            mean_forward_velocity=velocity,
            mean_velocity_error=error,
            mean_distance=distance,
            foot_lift_fraction=lift,
            mean_body_height=height,
            passed=gate,
            terrain="generated"
            if scene and scene.source_environment
            else scene.terrain.kind
            if scene
            else "flat",
            environment_seed=scene.source_environment.seed
            if scene and scene.source_environment
            else None,
            environment_sha256=scene.source_environment.content_sha256
            if scene and scene.source_environment
            else None,
            top_reached_fraction=top_fraction,
            mean_ascent=ascent,
            mean_body_clearance=clearance,
            terrain_fraction=terrain_fraction,
        )
        if capture:
            write_json(
                directory / "rollout.json", {"evaluation": result.model_dump(), "frames": frames}
            )
        return result
    finally:
        env.close()


def run(job):
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers import RecorderTermCfg
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.utils.os import dump_yaml
    from mjlab.utils.torch import configure_torch_backends

    from .preview import TrainingPreviewRecorder

    directory = Path(job.directory)
    configure_torch_backends()
    torch.set_num_threads(4)
    cfg = environment_cfg(
        job.request.num_envs, seed=job.request.seed, asset_id=job.asset_id, scene=job.training_scene
    )
    agent = runner_cfg(job.request.iterations, job.request.seed, request=job.request)
    cfg.recorders["training_preview"] = RecorderTermCfg(
        func=TrainingPreviewRecorder,
        params={
            "path": str(directory / "preview.json"),
            "job_id": str(job.id),
            "steps_per_iteration": agent["num_steps_per_env"],
        },
    )
    dump_yaml(directory / "params" / "env.yaml", asdict(cfg))
    dump_yaml(directory / "params" / "agent.yaml", agent)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=job.device))
    try:
        runner = MjlabOnPolicyRunner(env, agent, str(directory), job.device)
        runner.save(str(directory / "initial.pt"))
        write_json(directory / "phase.json", {"status": "training"})
        runner.learn(job.request.iterations, init_at_random_ep_len=True)
        checkpoint = directory / "policy.pt"
        runner.save(str(checkpoint))
        if runner.logger.writer:
            runner.logger.writer.flush()
            runner.logger.writer.close()
    finally:
        env.close()
    # Releasing the vectorized training world before evaluation bounds GPU memory.
    del runner, env
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    write_json(directory / "phase.json", {"status": "evaluating", "checkpoint": str(checkpoint)})
    baseline = evaluate(
        directory / "initial.pt", directory, job.device, seed=job.request.seed + 1000, job=job
    )
    learned = evaluate(
        checkpoint, directory, job.device, seed=job.request.seed + 1000, capture=True, job=job
    )
    write_json(
        directory / "result.json",
        {
            "checkpoint": str(checkpoint),
            "baseline": baseline.model_dump(),
            "evaluation": learned.model_dump(),
            "checkpoint_sha256": hashlib.file_digest(checkpoint.open("rb"), "sha256").hexdigest(),
            "versions": {
                package: version(package)
                for package in (
                    "mjlab",
                    "rsl-rl-lib",
                    "torch",
                    "mujoco",
                    "mujoco-warp",
                    "warp-lang",
                )
            },
        },
    )


def main():
    # A learning worker must not keep using the GPU after its application dies.
    # Linux is the supported training platform; normal shutdown also reaps it.
    import ctypes
    import os
    import signal
    import sys

    if sys.platform == "linux":
        parent = os.getppid()
        if ctypes.CDLL(None).prctl(1, signal.SIGTERM) != 0 or os.getppid() != parent:
            raise RuntimeError("Could not establish training worker parent lifetime.")
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    job = TrainingJob.model_validate_json(args.manifest.read_text())
    run(job)


if __name__ == "__main__":
    from workshop.runtime_install import activate

    activate()  # The downloaded physics runtime, with its .pth files.
    main()
