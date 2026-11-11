"""mjlab recorder adapter: sample one world, publish its latest pose and recent motion."""

import logging
import threading
import time
from collections import deque
from pathlib import Path

import torch
from mjlab.managers.recorder_manager import RecorderTerm

from .files import write_json
from .models import TrainingPreview
from .video import BURST, CLOSE_UP_SECONDS, RECENT, RECENT_SECONDS, spread

# The recent motion written for a picture of training in progress: at most this many
# samples, this often. As often, every step of one simulated second for a close-up.
RECENT_SAMPLES = 48
RECENT_EVERY = 10.0


class LatestPreviewWriter:
    """One replaceable sample keeps disk I/O and growing queues off physics. The writer
    thread also keeps the last RECENT_SECONDS of samples and writes them beside it, and
    writes each close-up burst of consecutive steps it is handed."""

    def __init__(self, path):
        self.path = path
        self.recent_path = Path(path).with_name(RECENT)
        self.burst_path = Path(path).with_name(BURST)
        self._recent = deque()
        self._recent_written = 0.0
        self._condition = threading.Condition()
        self._pending = None
        self._burst = None
        self._closed = False
        self._thread = threading.Thread(target=self._write, name="training-preview", daemon=True)
        self._thread.start()

    def submit(self, sample):
        with self._condition:
            if not self._closed:
                self._pending = sample
                self._condition.notify()

    def submit_burst(self, samples):
        with self._condition:
            if not self._closed:
                self._burst = samples
                self._condition.notify()

    def _write(self):
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._pending is not None or self._burst is not None or self._closed
                )
                sample, self._pending = self._pending, None
                burst, self._burst = self._burst, None
                if sample is None and burst is None:
                    return
            try:
                if sample is not None:
                    write_json(self.path, sample.model_dump(mode="json"))
                    self._keep(sample)
                if burst is not None:
                    write_json(
                        self.burst_path, {"samples": [s.model_dump(mode="json") for s in burst]}
                    )
            except OSError:
                logging.exception("Training preview could not be published.")

    def _keep(self, sample):
        self._recent.append(sample)
        while self._recent[0].time < sample.time - RECENT_SECONDS:
            self._recent.popleft()
        now = time.monotonic()
        if now - self._recent_written >= RECENT_EVERY:
            self._recent_written = now
            kept = spread(self._recent, RECENT_SAMPLES)
            write_json(self.recent_path, {"samples": [s.model_dump(mode="json") for s in kept]})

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
        self._next_burst = 0.0
        self._burst = None
        self._burst_steps = max(2, round(CLOSE_UP_SECONDS / env.step_dt))
        self._episode = torch.full((), -1, dtype=torch.int64, device=env.device)

    def record_post_reset(self, env_ids):
        self._episode += (env_ids == 0).any()

    def record_post_step(self):
        now = time.monotonic()
        sample = None
        if self._burst is None and now >= self._next_burst:
            self._next_burst = now + RECENT_EVERY
            self._burst = []
        if self._burst is not None:
            sample = self._sample()
            self._burst.append(sample)
            if len(self._burst) >= self._burst_steps:
                self._writer.submit_burst(self._burst)
                self._burst = None
        if now >= self._next_sample:
            self._next_sample = now + 0.1
            self._writer.submit(sample or self._sample())

    def _sample(self):
        """Environment 0 as it is now."""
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
        return TrainingPreview(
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
                for name, pose in zip(robot.body_names, bodies.reshape(-1, 7).tolist(), strict=True)
            ),
            forward_velocity=float(velocity.item()),
            foot_contacts=tuple(bool(value) for value in contacts.tolist()),
            objects=tuple(
                {"id": name, "position": pose[:3], "quaternion": pose[3:]}
                for name, pose in zip(self._objects, poses, strict=True)
            ),
        )

    def close(self):
        self._writer.close()
