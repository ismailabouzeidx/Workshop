"""Native learning-job progress, live viewing, and measured evaluation replay."""

import json
import shutil
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..training.models import TaskEvaluation
from ..training.replay import policy_scene, policy_snapshot
from .scene_view import SceneView
from .training_view import TrainingView


def amount(measurement):
    if measurement.value is None:
        return "not finite"
    return f"{measurement.value:.3f} {measurement.unit}".strip()


def bounds(check):
    limits = (("above", ">"), ("at_least", "≥"), ("below", "<"), ("at_most", "≤"))
    return " and ".join(
        f"{sign} {getattr(check, name):g}"
        for name, sign in limits
        if getattr(check, name) is not None
    )


def evaluation_lines(job):
    """A task-spec evaluation: each measure beside the untrained policy's, then each
    requirement with whether it held."""
    result, baseline = job.evaluation, job.baseline
    untrained = baseline.measures if isinstance(baseline, TaskEvaluation) else {}
    lines = [
        "Task evaluation · " + ("Passed" if result.passed else "Did not pass"),
        f"{result.environments} held-out episodes · {result.seconds:g} s from rest",
        f"Survived: {round(result.survival_fraction * result.environments)}"
        f" / {result.environments}",
    ]
    for name, measurement in result.measures.items():
        line = f"{measurement.title}: {amount(measurement)}"
        if name in untrained:
            line += f" · untrained {amount(untrained[name])}"
        lines.append(line)
    lines.extend(["", "Requirements"])
    for check in result.checks:
        measure = result.measures.get(check.measure)
        title, unit = (measure.title, measure.unit) if measure else ("Survival", "")
        value = "not finite" if check.value is None else f"{check.value:.3f} {unit}".strip()
        limit = f"{bounds(check)} {unit}".strip()
        lines.append(f"{'✓' if check.passed else '✗'} {title} {limit} · {value}")
    return [*lines, ""]


class EvaluationReplay(QDialog):
    def __init__(self, job, parent=None, *, assets=None):
        super().__init__(parent)
        self.setWindowTitle(f"{job.asset_id} policy evaluation — Workshop")
        self.resize(1050, 720)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        data = json.loads((Path(job.directory) / "rollout.json").read_text())
        self.frames = data["frames"]
        # Two minutes of evaluation at 50 frames a second.
        if not self.frames or len(self.frames) > 6000:
            raise ValueError("Invalid evaluation rollout.")
        self.scene = policy_scene(job, evaluation=True)
        self.index = 0
        self.job = job
        layout = QVBoxLayout(self)
        label = QLabel(
            "Recorded physical evaluation · "
            + (job.spec.title if job.spec else "0.5 m/s forward command")
            + " · "
            + ("task gate passed" if job.evaluation.passed else "task gate did not pass")
        )
        label.setWordWrap(True)
        layout.addWidget(label)
        self.view = SceneView(self._snapshot(self.frames[0]), assets)
        robot = job.entity_id if job.training_scene else "go2_1"
        self.view.set_selection(robot, highlight=False)  # Followed, not outlined.
        self.view.frame_selection()
        # A followed robot needs ground marks to be seen moving.
        self.view.set_grid(True)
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
        # Real time: one recorded frame per tick, at the rate they were recorded.
        spacing = self.frames[1]["time"] - self.frames[0]["time"] if len(self.frames) > 1 else 0.04
        self.timer.setInterval(max(1, round(1000 * spacing)))
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    def _snapshot(self, frame):
        return policy_snapshot(self.job, self.scene, frame)

    def _tick(self):
        frame = self.frames[self.index]
        self.view.apply_snapshot(self._snapshot(frame))
        if self.follow.isChecked():
            self.view.follow(frame["position"])
        self.time.setText(
            f"{frame['time']:.2f} / {self.job.evaluation.seconds:.2f} s"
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
    def __init__(self, service, parent=None, *, assets=None):
        super().__init__(parent)
        self.service = service
        self.assets = assets
        self._last = None
        self._replay = None
        self._watch = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 14, 0, 0)
        self.jobs = QComboBox()
        self.jobs.setAccessibleName("Training jobs")
        self.jobs.currentIndexChanged.connect(self.refresh)
        layout.addWidget(self.jobs)
        self.summary = QLabel("Prompt the agent to train a robot on a task.")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        buttons = QHBoxLayout()
        self.watch = QPushButton("Watch training")
        self.watch.clicked.connect(self._show_training)
        buttons.addWidget(self.watch)
        self.replay = QPushButton("View evaluation")
        self.replay.clicked.connect(self._show_replay)
        buttons.addWidget(self.replay)
        self.export = QPushButton("Export video…")
        self.export.setToolTip("Save the learned policy's evaluation video as an MP4.")
        self.export.clicked.connect(self._export_video)
        buttons.addWidget(self.export)
        layout.addLayout(buttons)
        self.cancel = QPushButton("Cancel training")
        self.cancel.clicked.connect(self._cancel)
        layout.addWidget(self.cancel)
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
                    task = job.spec.id if job.spec else job.request.task or "walk"
                    self.jobs.addItem(
                        f"{job.asset_id.removeprefix('unitree_')} {task} · {str(job.id)[:8]}",
                        job.id,
                    )
                self.jobs.setCurrentIndex(max(0, self.jobs.findData(selected)))
        job = self.service.get(self.jobs.currentData()) if self.jobs.currentData() else None
        self.cancel.setEnabled(bool(job and job.active))
        self.watch.setEnabled(
            bool(job and (job.active or (Path(job.directory) / "preview.json").is_file()))
        )
        self.replay.setEnabled(
            bool(job and job.evaluation and (Path(job.directory) / "rollout.json").is_file())
        )
        self.export.setEnabled(bool(job and job.video and Path(job.video).is_file()))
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
            f"{job.asset_id} · {job.spec.title if job.spec else job.request.task or 'walk'} · "
            f"{job.training_scene.terrain.kind if job.training_scene else 'flat'}",
            f"{job.request.num_envs} environments · Seed {job.request.seed}",
            (
                "Policy · Apple GPU (Metal) · Physics · CPU"
                if job.policy_device == "mps"
                else f"Policy and physics · {job.device}"
            ),
            f"Job {job.id}",
            "",
        ]
        if job.metrics:
            lines.append("Learning metrics")
            for key in (
                "Train/mean_reward",
                "Train/mean_episode_length",
                "Loss/value_function",
                "Policy/mean_std",
            ):
                if key in job.metrics:
                    title = key.rsplit("/", 1)[-1].replace("_", " ").capitalize()
                    lines.append(f"{title}: {job.metrics[key]:.3f}")
            lines.append("")
        if isinstance(job.evaluation, TaskEvaluation):
            lines.extend(evaluation_lines(job))
        elif job.evaluation:
            result = job.evaluation
            survivors = round(result.survival_fraction * result.environments)
            lines.extend(
                [
                    "Task evaluation · " + ("Passed" if result.passed else "Did not pass"),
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
            if job.request.task == "stairs":
                lines.extend(
                    [
                        f"Reached supported platform: {result.top_reached_fraction:.0%}",
                        f"Mean ascent: {result.mean_ascent:.3f} m",
                    ]
                )
            if result.mean_body_clearance is not None:
                lines.append(f"Terrain-relative body clearance: {result.mean_body_clearance:.3f} m")
                lines.append(f"Time inside rough terrain: {result.terrain_fraction:.0%}")
        lines.extend(
            [
                f"PPO · {job.request.rollout_steps} rollout steps",
                f"Batch {job.request.rollout_batch} · {job.request.mini_batches} mini-batches",
            ]
        )
        if job.excluded_entities:
            lines.append("Excluded entities and sensors: " + ", ".join(job.excluded_entities))
        if job.baseline and not isinstance(job.baseline, TaskEvaluation):
            lines.append(f"Untrained baseline: {job.baseline.mean_forward_velocity:.3f} m/s")
        lines.extend(["", "Run files", job.directory])
        if job.video:
            lines.extend(["", "Evaluation video", job.video])
        if job.checkpoint:
            lines.extend(["", "Checkpoint", job.checkpoint])
        self.evidence.setPlainText("\n".join(lines))

    def _export_video(self):
        job = self.service.get(self.jobs.currentData())
        name = f"{job.spec.id if job.spec else job.request.task or 'walk'}-{str(job.id)[:8]}.mp4"
        target, _ = QFileDialog.getSaveFileName(
            self, "Export evaluation video", str(Path.home() / name), "MP4 video (*.mp4)"
        )
        if not target:
            return
        try:
            shutil.copyfile(job.video, target)
            self.summary.setText(f"Exported the evaluation video to {target}.")
        except OSError as error:
            self.summary.setText(f"Could not export the evaluation video: {error}")

    def _cancel(self):
        self.service.cancel(self.jobs.currentData())
        self.refresh()

    def _show_replay(self):
        try:
            if self._replay:
                self._replay.raise_()
                return
            self._replay = EvaluationReplay(
                self.service.get(self.jobs.currentData()), self, assets=self.assets
            )
            self._replay.destroyed.connect(lambda: setattr(self, "_replay", None))
            self._replay.show()
        except (OSError, ValueError) as error:
            self.summary.setText(str(error))

    def _show_training(self):
        job_id = self.jobs.currentData()
        if self._watch and self._watch.job_id == job_id:
            self._watch.raise_()
            return
        if self._watch:
            self._watch.close()
        self._watch = TrainingView(self.service, job_id, self, assets=self.assets)
        self._watch.destroyed.connect(lambda _, window=self._watch: self._watch_closed(window))
        self._watch.show()

    def _watch_closed(self, window):
        # A replaced dialog's deferred deletion must not clear the new one.
        if self._watch is window:
            self._watch = None

    def close_service(self):
        self.timer.stop()
        if self._replay:
            self._replay.close()
        if self._watch:
            self._watch.close()
        self.service.close()
