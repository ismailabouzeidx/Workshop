"""mjlab recorder adapter: sample one world, publish only its latest pose."""

import logging
import threading
import time
from pathlib import Path

import torch
from mjlab.managers.recorder_manager import RecorderTerm

from .files import write_json
from .models import TrainingPreview


class LatestPreviewWriter:
    """One replaceable sample keeps disk I/O and growing queues off physics."""

    def __init__(self, path):
        self.path = path
        self._condition = threading.Condition()
        self._pending = None
        self._closed = False
        self._thread = threading.Thread(target=self._write, name="training-preview", daemon=True)
        self._thread.start()

    def submit(self, sample):
        with self._condition:
            if not self._closed:
                self._pending = sample
                self._condition.notify()

    def _write(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None or self._closed)
                sample, self._pending = self._pending, None
                if sample is None:
                    return
            try:
                write_json(self.path, sample.model_dump(mode="json"))
            except OSError:
                logging.exception("Training preview could not be published.")

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify()
        self._thread.join(timeout=2)


class TrainingPreviewRecorder(RecorderTerm):
    """Use mjlab's post-step/reset hooks without changing its learning loop."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._job_id = cfg.params["job_id"]
        self._steps_per_iteration = cfg.params["steps_per_iteration"]
        self._feet = cfg.params.get("feet")
        self._objects = tuple(cfg.params.get("objects", ()))
        self._writer = LatestPreviewWriter(Path(cfg.params["path"]))
        self._next_sample = 0.0
        self._episode = torch.full((), -1, dtype=torch.int64, device=env.device)

    def record_post_reset(self, env_ids):
        self._episode += (env_ids == 0).any()

    def record_post_step(self):
        now = time.monotonic()
        if now < self._next_sample:
            return
        self._next_sample = now + 0.1
        env = self._env
        robot = env.scene["robot"]
        feet = (
            env.scene[self._feet].data.found[0].flatten()
            if self._feet
            else robot.data.joint_pos.new_zeros(0)
        )
        # Copy one environment, never the complete batch or GPU tensors to Qt.
        root, positions, velocities, bodies, velocity, contacts, episode = (
            torch.cat(
                (
                    robot.data.root_link_pose_w[0],
                    robot.data.joint_pos[0],
                    robot.data.joint_vel[0],
                    robot.data.body_link_pose_w[0].flatten(),
                    robot.data.root_link_lin_vel_b[0, :1],
                    feet.float(),
                    self._episode.reshape(1),
                )
            )
            .cpu()
            .split(
                (
                    7,
                    robot.num_joints,
                    robot.num_joints,
                    robot.num_bodies * 7,
                    1,
                    feet.numel(),
                    1,
                )
            )
        )
        root = root.tolist()
        poses = (
            torch.stack([env.scene[name].data.root_link_pose_w[0] for name in self._objects])
            .cpu()
            .tolist()
            if self._objects
            else []
        )
        step = env.common_step_counter
        self._writer.submit(
            TrainingPreview(
                job_id=self._job_id,
                published_at=time.time(),
                step=step,
                iteration=(step - 1) // self._steps_per_iteration + 1,
                episode=int(episode.item()),
                time=step * env.step_dt,
                position=root[:3],
                quaternion=root[3:],
                joints=tuple(
                    {"name": name, "position": pos, "velocity": vel}
                    for name, pos, vel in zip(
                        robot.joint_names, positions.tolist(), velocities.tolist(), strict=True
                    )
                ),
                bodies=tuple(
                    {"name": name, "position": pose[:3], "quaternion": pose[3:]}
                    for name, pose in zip(
                        robot.body_names, bodies.reshape(-1, 7).tolist(), strict=True
                    )
                ),
                forward_velocity=float(velocity.item()),
                foot_contacts=tuple(bool(value) for value in contacts.tolist()),
                objects=tuple(
                    {"id": name, "position": pose[:3], "quaternion": pose[3:]}
                    for name, pose in zip(self._objects, poses, strict=True)
                ),
            )
        )

    def close(self):
        self._writer.close()
