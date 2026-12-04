"""Headless subprocess adapter for mjlab environments and RSL-RL training."""

import argparse
import hashlib
import json
import logging
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from .bodies import plan
from .compile import compile_task, environment, fitted, measures
from .evaluation import Meter, Touching
from .files import write_json
from .models import Check, EpisodeEnding, Measurement, TaskEvaluation, TrainingJob
from .task import runner_cfg
from .video import render


def evaluate(job, checkpoint, *, seed, capture=False):
    import torch
    from mjlab.managers import RecorderTermCfg
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

    directory, device = Path(job.directory), job.device
    spec = fitted(job.spec, plan(job.asset_id))
    scene = job.evaluation_scene or job.training_scene
    environments = spec.evaluation.environments
    cfg = compile_task(
        spec,
        asset_id=job.asset_id,
        num_envs=environments,
        seed=seed,
        scene=scene,
        evaluation=True,
    )
    programs, described = measures(spec, scene)
    # What each failing robot touched, read by the recorder as mjlab resets it.
    cfg.recorders["touching"] = RecorderTermCfg(
        func=Touching, params={"feet": plan(job.asset_id).feet}
    )
    env = RslRlVecEnvWrapper(environment(cfg, device))
    try:
        runner = MjlabOnPolicyRunner(env, runner_cfg(seed=seed, request=job.request), device=device)
        runner.load(str(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device)
        obs, _ = env.reset()
        world = env.unwrapped
        robot = world.scene["robot"]
        touching = Touching.of[world].found
        meter = Meter(spec, programs, world, described)
        meter.start()
        manager = world.termination_manager
        failures = [n for n in manager.active_terms if not manager.get_term_cfg(n).time_out]
        steps = round(spec.evaluation.seconds / world.step_dt)
        # About 50 frames a second, every control step at mjlab's usual 50 Hz: sampling
        # any slower would hide a policy that vibrates at half the control rate.
        every = max(1, round(0.02 / world.step_dt))
        frames = []
        # Evaluate from rest. Failed episodes stay failed even though mjlab
        # automatically resets them.
        with torch.inference_mode():
            for step in range(steps):
                obs, _, _, _ = env.step(policy(obs))
                state = torch.cat((robot.data.root_link_pos_w, robot.data.root_link_lin_vel_b))
                if not torch.isfinite(state).all():
                    raise RuntimeError("Non-finite evaluation state.")
                failing = {n: manager.get_term(n) for n in failures}
                meter.step(step, manager.terminated, failing, touching)
                if capture and step % every == 0:
                    frames.append(
                        {
                            "time": (step + 1) * world.step_dt,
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
                            "objects": [
                                {
                                    "id": name,
                                    "position": world.scene[name].data.root_link_pos_w[0].tolist(),
                                    "quaternion": world.scene[name]
                                    .data.root_link_quat_w[0]
                                    .tolist(),
                                }
                                for name in spec.object_names
                            ],
                            "episode_failed": not bool(meter.alive[0]),
                        }
                    )
        values = meter.results()
        roles = plan(job.asset_id).roles
        checks = tuple(
            Check(
                **requirement.model_dump(),
                value=values[requirement.measure],
                passed=requirement.holds(values[requirement.measure]),
            )
            for requirement in (r.resolved(roles) for r in spec.evaluation.requirements)
        )
        source = scene.source_environment if scene else None
        result = TaskEvaluation(
            spec_id=spec.id,
            seed=seed,
            environments=environments,
            seconds=steps * world.step_dt,
            survival_fraction=values["survival"],
            measures={
                name: Measurement(title=measure.title, unit=measure.unit, value=values[name])
                for name, measure in spec.evaluation.measures.items()
            },
            checks=checks,
            passed=all(check.passed for check in checks),
            terrain="generated" if source else scene.terrain.kind if scene else "flat",
            environment_seed=source.seed if source else None,
            environment_sha256=source.content_sha256 if source else None,
            endings=tuple(EpisodeEnding(**ending) for ending in meter.endings),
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
    from mjlab.managers import RecorderTermCfg
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.utils.os import dump_yaml
    from mjlab.utils.torch import configure_torch_backends

    from .preview import TrainingPreviewRecorder

    directory = Path(job.directory)
    if job.spec is None:
        raise ValueError("This job predates task specs and cannot be trained again.")
    if job.learning_device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch Metal (MPS) is unavailable in the training worker.")
    if job.device.startswith("cuda:"):
        configure_torch_backends()
    torch.set_num_threads(4)
    cfg = compile_task(
        job.spec,
        asset_id=job.asset_id,
        num_envs=job.request.num_envs,
        seed=job.request.seed,
        scene=job.training_scene,
        variants=job.variant_scenes,
    )
    agent = runner_cfg(job.request.iterations, job.request.seed, request=job.request)
    feet = next(
        (
            name
            for name, sensor in job.spec.sensors.items()
            if sensor.type == "contact" and sensor.robot.pattern == "{feet}"
        ),
        None,
    )
    cfg.recorders["training_preview"] = RecorderTermCfg(
        func=TrainingPreviewRecorder,
        params={
            "path": str(directory / "preview.json"),
            "job_id": str(job.id),
            "steps_per_iteration": agent["num_steps_per_env"],
            "feet": feet,
            "objects": list(job.spec.object_names),
        },
    )
    dump_yaml(directory / "params" / "env.yaml", asdict(cfg))
    dump_yaml(directory / "params" / "agent.yaml", agent)
    env = RslRlVecEnvWrapper(environment(cfg, job.device))
    try:
        # RSL-RL transfers actions to the environment device and rollouts to the learner.
        runner = MjlabOnPolicyRunner(env, agent, str(directory), job.learning_device)
        if job.start_checkpoint:
            # The earlier job's networks, optimizer and normalization. This job counts its
            # own iterations, and its baseline is the policy it starts from.
            runner.load(job.start_checkpoint, map_location="cpu")
            runner.current_learning_iteration = 0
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
    if job.learning_device == "mps":
        torch.mps.empty_cache()
    elif job.learning_device.startswith("cuda:"):
        torch.cuda.empty_cache()
    write_json(directory / "phase.json", {"status": "evaluating", "checkpoint": str(checkpoint)})
    baseline = evaluate(job, directory / "initial.pt", seed=job.request.seed + 1000)
    learned = evaluate(job, checkpoint, seed=job.request.seed + 1000, capture=True)
    # The recorded rollout, filmed with the editor's look. A job whose training and
    # evaluation succeeded does not fail for want of a video.
    frames = json.loads((directory / "rollout.json").read_text())["frames"]
    try:
        fps = round(1 / (frames[1]["time"] - frames[0]["time"]))
        video = str(render(job, frames, job.spec.title, fps))
    except Exception:
        logging.exception("The evaluation video could not be rendered.")
        video = None
    write_json(
        directory / "result.json",
        {
            "checkpoint": str(checkpoint),
            "baseline": baseline.model_dump(),
            "evaluation": learned.model_dump(),
            "checkpoint_sha256": hashlib.file_digest(checkpoint.open("rb"), "sha256").hexdigest(),
            "video": video,
            "spec_sha256": job.spec_sha256,
            "versions": {
                package: version(package)
                for package in (
                    "mjlab",
                    "rsl-rl-lib",
                    "torch",
                    "mujoco-core",
                    "mujoco-studio",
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
