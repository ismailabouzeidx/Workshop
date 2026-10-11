"""Native learning-job progress and replay of measured evaluation poses."""

import json
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..robots import robot_definition
from ..scene import BodyPose, EntityDefinition, EntityState, JointPose, SceneDefinition, Snapshot
from .viewport import SceneView


class EvaluationReplay(QDialog):
    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Go2 policy evaluation — Workshop")
        self.resize(1050, 720)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        data = json.loads((Path(job.directory) / "rollout.json").read_text())
        self.frames = data["frames"]
        if not self.frames or len(self.frames) > 5000:
            raise ValueError("Invalid evaluation rollout.")
        self.scene = SceneDefinition(
            entities=(
                EntityDefinition(
                    id="ground",
                    name="Ground",
                    shape="plane",
                    size=(60, 60, 0),
                    position=(0, 0, 0),
                    color="#444444",
                ),
                robot_definition("unitree_go2", "go2_1", (0, 0, 0.3)),
            )
        )
        self.index = 0
        self.job = job
        layout = QVBoxLayout(self)
        label = QLabel(
            "Recorded physical evaluation · 0.5 m/s forward command · "
            + ("walking gate passed" if job.evaluation.passed else "walking gate did not pass")
        )
        label.setWordWrap(True)
        layout.addWidget(label)
        self.view = SceneView(self._snapshot(self.frames[0]))
        self.view.set_selection("go2_1")
        self.view.frame_selection()
        layout.addWidget(self.view, 1)
        controls = QHBoxLayout()
        self.play = QPushButton("Pause replay")
        self.play.clicked.connect(self._toggle)
        controls.addWidget(self.play)
        restart = QPushButton("Restart")
        restart.clicked.connect(self._restart)
        controls.addWidget(restart)
        self.follow = QCheckBox("Follow robot")
        self.follow.setChecked(True)
        controls.addWidget(self.follow)
        self.time = QLabel()
        controls.addWidget(self.time, 1)
        layout.addLayout(controls)
        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    def _snapshot(self, frame):
        return Snapshot(
            scene=self.scene,
            ready=True,
            status="paused",
            device=self.job.device,
            time=frame["time"],
            timestep=0.005,
            entities=(
                self.scene.initial_states()[0],
                EntityState(
                    id="go2_1",
                    position=frame["position"],
                    quaternion=frame["quaternion"],
                    joints=tuple(JointPose.model_validate(j) for j in frame["joints"]),
                    bodies=tuple(BodyPose.model_validate(b) for b in frame["bodies"]),
                ),
            ),
        )

    def _tick(self):
        frame = self.frames[self.index]
        self.view.apply_snapshot(self._snapshot(frame))
        if self.follow.isChecked():
            self.view.camera.lookat[:] = frame["position"]
        self.time.setText(
            f"{frame['time']:.2f} / 20.00 s"
            + (" · episode failed" if frame["episode_failed"] else "")
        )
        self.index += 1
        if self.index >= len(self.frames):
            self.timer.stop()
            self.play.setText("Play replay")

    def _restart(self):
        self.index = 0
        self.timer.start()
        self.play.setText("Pause replay")

    def _toggle(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play.setText("Play replay")
        else:
            if self.index >= len(self.frames):
                self.index = 0
            self.timer.start()
            self.play.setText("Pause replay")

    def closeEvent(self, event):
        self.timer.stop()
        self.view.release()
        super().closeEvent(event)


class TrainingPanel(QWidget):
    def __init__(self, service, parent=None):
        super().__init__(parent)
        self.service = service
        self._last = None
        self._replay = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 14, 0, 0)
        self.jobs = QComboBox()
        self.jobs.setAccessibleName("Training jobs")
        self.jobs.currentIndexChanged.connect(self.refresh)
        layout.addWidget(self.jobs)
        self.summary = QLabel("Prompt the agent to train a Go2 walking policy.")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        buttons = QHBoxLayout()
        self.cancel = QPushButton("Cancel training")
        self.cancel.clicked.connect(self._cancel)
        buttons.addWidget(self.cancel)
        self.replay = QPushButton("View evaluation")
        self.replay.clicked.connect(self._show_replay)
        buttons.addWidget(self.replay)
        layout.addLayout(buttons)
        self.evidence = QTextEdit()
        self.evidence.setReadOnly(True)
        self.evidence.setAccessibleName("Training evaluation evidence")
        layout.addWidget(self.evidence, 1)
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    def refresh(self):
        jobs = self.service.jobs()
        if tuple(self.jobs.itemData(i) for i in range(self.jobs.count())) != tuple(
            j.id for j in jobs
        ):
            selected = self.jobs.currentData()
            with QSignalBlocker(self.jobs):
                self.jobs.clear()
                for job in jobs:
                    self.jobs.addItem(f"Go2 walk · {str(job.id)[:8]}", job.id)
                self.jobs.setCurrentIndex(max(0, self.jobs.findData(selected)))
        job = self.service.get(self.jobs.currentData()) if self.jobs.currentData() else None
        self.cancel.setEnabled(bool(job and job.active))
        self.replay.setEnabled(
            bool(job and job.evaluation and (Path(job.directory) / "rollout.json").is_file())
        )
        if job == self._last:
            return
        self._last = job
        if job is None:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            return
        phase = "Finished" if job.status == "succeeded" else job.status.capitalize()
        self.summary.setText(f"{phase} · {job.message}")
        self.progress.setRange(0, job.request.iterations)
        self.progress.setValue(job.iteration)
        self.progress.setFormat(f"{job.iteration} / {job.request.iterations} iterations")
        lines = [
            "Go2 · Flat-ground walking",
            f"{job.request.num_envs} environments · Seed {job.request.seed}",
            f"Job {job.id}",
            "",
        ]
        if job.metrics:
            lines.append("Learning metrics")
            for key in (
                "Train/mean_reward",
                "Train/mean_episode_length",
                "Loss/value_function",
                "Policy/mean_noise_std",
            ):
                if key in job.metrics:
                    title = key.rsplit("/", 1)[-1].replace("_", " ").capitalize()
                    lines.append(f"{title}: {job.metrics[key]:.3f}")
            lines.append("")
        if job.evaluation:
            result = job.evaluation
            survivors = round(result.survival_fraction * result.environments)
            lines.extend(
                [
                    "Walking evaluation · " + ("Passed" if result.passed else "Did not pass"),
                    f"Command: {result.command_m_s:.2f} m/s forward",
                    f"Measured velocity: {result.mean_forward_velocity:.3f} m/s",
                    f"Velocity error: {result.mean_velocity_error:.3f} m/s",
                    f"Upright for 20 s: {survivors} / {result.environments}",
                    f"Mean distance: {result.mean_distance:.2f} m",
                    f"Feet in swing: {result.foot_lift_fraction:.0%}",
                    f"Mean body height: {result.mean_body_height:.3f} m",
                    "",
                ]
            )
            if job.baseline:
                lines.append(f"Untrained baseline: {job.baseline.mean_forward_velocity:.3f} m/s")
        lines.extend(["", "Run files", job.directory])
        if job.checkpoint:
            lines.extend(["", "Checkpoint", job.checkpoint])
        self.evidence.setPlainText("\n".join(lines))

    def _cancel(self):
        self.service.cancel(self.jobs.currentData())
        self.refresh()

    def _show_replay(self):
        try:
            if self._replay:
                self._replay.raise_()
                return
            self._replay = EvaluationReplay(self.service.get(self.jobs.currentData()), self)
            self._replay.destroyed.connect(lambda: setattr(self, "_replay", None))
            self._replay.show()
        except (OSError, ValueError) as error:
            self.summary.setText(str(error))

    def close_service(self):
        self.timer.stop()
        if self._replay:
            self._replay.close()
        self.service.close()
