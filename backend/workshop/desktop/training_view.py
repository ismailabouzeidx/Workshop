"""Native viewing of measured training poses; rendering never advances physics."""

import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from ..robots import robot_definition
from ..scene import EntityDefinition, EntityState, SceneDefinition, Snapshot
from .viewport import SceneView


def policy_scene(job=None, *, evaluation=False):
    """The world a job trained or evaluated in, with its task's movable objects."""
    scene = base_scene(job, evaluation)
    if job and job.spec and job.spec.objects:
        from ..training.compile import object_definitions

        placed = object_definitions(job.spec, job.training_scene).values()
        scene = scene.model_copy(update={"entities": (*scene.entities, *placed)})
    return scene


def base_scene(job, evaluation):
    if job and evaluation and job.evaluation_scene:
        return job.evaluation_scene
    if job and job.training_scene:
        return job.training_scene
    return SceneDefinition(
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


def policy_snapshot(job, scene, frame):
    entity_id = job.entity_id if job.training_scene else "go2_1"
    # Training samples and evaluation frames carry the task's movable objects.
    moved = {item["id"]: item for item in frame.get("objects", ())}
    return Snapshot(
        scene=scene,
        ready=True,
        status="paused",
        device=job.device,
        time=frame["time"],
        timestep=0.005,
        entities=(
            *(
                state.model_copy(update=moved[state.id]) if state.id in moved else state
                for state in scene.initial_states()
                if state.id != entity_id
            ),
            EntityState.model_validate(
                {
                    "id": entity_id,
                    **{key: frame[key] for key in ("position", "quaternion", "joints", "bodies")},
                }
            ),
        ),
    )


class TrainingView(QDialog):
    def __init__(self, service, job_id, parent=None, *, assets=None):
        super().__init__(parent)
        self.service, self.job_id = service, job_id
        self.job = service.get(job_id)
        self.scene = policy_scene(self.job)
        self.sample = None
        self.frozen = False
        self.setWindowTitle(f"{self.job.asset_id} training · {str(job_id)[:8]} — Workshop")
        self.resize(1050, 720)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        self.status = QLabel("Waiting for mjlab to prepare the training world…")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.view = SceneView(
            Snapshot(
                scene=self.scene, device=self.job.device, entities=self.scene.initial_states()
            ),
            assets,
        )
        self.view.set_selection(self.job.entity_id if self.job.training_scene else "go2_1")
        self.view.frame_selection()
        layout.addWidget(self.view, 1)
        controls = QHBoxLayout()
        self.freeze = QPushButton("Freeze view")
        self.freeze.setToolTip("Freeze this display while training continues.")
        self.freeze.clicked.connect(self._toggle)
        controls.addWidget(self.freeze)
        self.follow = QCheckBox("Follow robot")
        self.follow.setChecked(True)
        controls.addWidget(self.follow)
        self.details = QLabel(
            "Environment 0 · "
            + (self.job.spec.title if self.job.spec else "0.5 m/s forward command")
        )
        controls.addWidget(self.details, 1)
        layout.addLayout(controls)
        note = QLabel(
            "Sampled training exploration · resets are expected · training runs at full speed"
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    def _toggle(self):
        self.frozen = not self.frozen
        self.freeze.setText("Resume live view" if self.frozen else "Freeze view")
        self.refresh()

    def refresh(self):
        self.job = self.service.get(self.job_id)
        try:
            sample = self.sample if self.frozen else self.service.preview(self.job_id)
            if sample and (self.sample is None or sample.step != self.sample.step):
                self.view.apply_snapshot(policy_snapshot(self.job, self.scene, sample.model_dump()))
                if self.follow.isChecked():
                    self.view.camera.lookat[:] = sample.position
                self.sample = sample
                self.details.setText(
                    f"Environment 0 · Episode {sample.episode + 1} · {sample.time:.2f} sim s · "
                    f"{sample.forward_velocity:.2f} m/s"
                    + (
                        f" · {sum(sample.foot_contacts)} feet touching"
                        if sample.foot_contacts
                        else ""
                    )
                )
        except (OSError, ValueError) as error:
            self.status.setText(f"Preview unavailable · {error}")
            return
        if self.job.status != "training":
            phase = "Finished" if self.job.status == "succeeded" else self.job.status.capitalize()
            self.status.setText(
                f"{phase} · {self.job.message}"
                + (
                    (" · view frozen; job continues" if self.job.active else " · view frozen")
                    if self.frozen
                    else " · showing last training sample"
                    if self.sample
                    else ""
                )
            )
        elif self.frozen:
            self.status.setText("View frozen · job continues")
        elif not self.sample:
            self.status.setText("Waiting for the first physical training sample…")
        else:
            self.status.setText(
                f"Training · collecting iteration {self.sample.iteration}"
                f" / {self.job.request.iterations}"
                + (
                    " · waiting for new poses"
                    if time.time() - self.sample.published_at > 3
                    else " · live"
                )
            )
        if not self.job.active:
            self.timer.stop()
            self.freeze.setEnabled(bool(self.sample))

    def closeEvent(self, event):
        self.timer.stop()
        self.view.release()
        super().closeEvent(event)
