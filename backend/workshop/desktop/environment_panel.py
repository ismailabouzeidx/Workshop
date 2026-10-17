"""Native inspection of managed Blender jobs and their physically validated variants."""

import threading
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)


class EnvironmentPanel(QWidget):
    activity_changed = Signal()
    _finished = Signal(str)

    def __init__(self, service, session, parent=None):
        super().__init__(parent)
        self.service, self.session = service, session
        self.busy = False
        self.blocked = False
        self._closing = False
        self._key = None
        layout = QVBoxLayout(self)
        self.summary = QLabel(
            "Generate environments from a language task using the assets tool group, "
            "or import a Blender or glTF scene."
        )
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.jobs = QTreeWidget()
        self.jobs.setAccessibleName("Generated environment variants")
        self.jobs.setHeaderLabels(["Environment / seed", "Status"])
        self.jobs.setColumnWidth(0, 210)
        self.jobs.currentItemChanged.connect(self._controls)
        layout.addWidget(self.jobs, 1)
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.details)
        previews = QHBoxLayout()
        self.previews = {}
        for view, name in (("overview", "Overview preview"), ("robot", "Robot-eye preview")):
            label = QLabel()
            label.setAccessibleName(name)
            label.setToolTip(name)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            previews.addWidget(label, 1)
            self.previews[view] = label
        layout.addLayout(previews)
        self._pixmaps = {}
        actions = QHBoxLayout()
        self.import_button = QPushButton("Import scene…")
        self.import_button.setToolTip(
            "Bring in a .blend or .glb scene: its look, collision shapes and a spawn point."
        )
        self.import_button.clicked.connect(self._import)
        actions.addWidget(self.import_button)
        self.bake = QCheckBox("Bake lighting")
        self.bake.setChecked(True)
        self.bake.setToolTip(
            "Cycles bakes the file's own lights into its surfaces, so the editor and robot "
            "cameras look like Blender's renders. About a minute on an NVIDIA GPU "
            "(WORKSHOP_BLENDER_GPU=1), a few minutes on the CPU."
        )
        actions.addWidget(self.bake)
        self.validate_button = QPushButton("Validate")
        self.load_button = QPushButton("Load into scene")
        self.cancel_button = QPushButton("Cancel generation")
        self.validate_button.clicked.connect(lambda: self._operation("validate"))
        self.load_button.clicked.connect(lambda: self._operation("load"))
        self.cancel_button.clicked.connect(self._cancel)
        for button in (self.validate_button, self.load_button, self.cancel_button):
            actions.addWidget(button)
        self.blender_button = QPushButton("Download Blender…")
        self.blender_button.setToolTip("Get the Blender version Workshop is verified with.")
        self.blender_button.clicked.connect(self._download_blender)
        actions.addWidget(self.blender_button)
        layout.addLayout(actions)
        self._finished.connect(self._finish)
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    def _download_blender(self):
        from ..external.providers import BlenderProvider, ProviderRegistry
        from .blender_dialog import BlenderDialog

        if BlenderDialog(self).exec():
            self.service.registry = ProviderRegistry((BlenderProvider.from_environment(),))
            self._key = None
            self.refresh()

    def _selection(self):
        item = self.jobs.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def refresh(self):
        jobs = self.service.jobs()
        if jobs != self._key:
            self._key = jobs
            selected = self._selection()
            self.jobs.clear()
            for job in reversed(jobs):
                imported = job.request.kind == "import"
                label = job.request.source_name if imported else job.request.description
                parent = QTreeWidgetItem(self.jobs, [label[:45], job.status])
                parent.setData(0, Qt.ItemDataRole.UserRole, (job.id, None))
                parent.setToolTip(0, job.message)
                for variant in job.variants:
                    validation = (
                        "Validated"
                        if variant.validation and variant.validation.passed
                        else "Validation failed"
                        if variant.validation
                        else "Needs validation"
                    )
                    item = QTreeWidgetItem(
                        parent,
                        [
                            "imported scene"
                            if imported
                            else f"{variant.split} · seed {variant.seed}",
                            validation,
                        ],
                    )
                    item.setData(0, Qt.ItemDataRole.UserRole, (job.id, variant.seed))
                    if selected == (job.id, variant.seed):
                        self.jobs.setCurrentItem(item)
                parent.setExpanded(True)
                if selected == (job.id, None):
                    self.jobs.setCurrentItem(parent)
            active = next((j for j in jobs if j.active), None)
            if active:
                self.summary.setText(f"{active.status.capitalize()} · {active.message}")
            elif jobs:
                self.summary.setText(jobs[-1].message)
            else:
                available, reason = self.service.available()
                self.summary.setText(
                    "Ask the agent to generate a scene in Blender, or import one."
                    if available
                    else reason
                )
        self._controls()

    def _controls(self, *_):
        provider = self.service.registry.get("blender")
        self.blender_button.setVisible(
            provider.executable is None or not provider.executable.is_file()
        )
        selected = self._selection()
        job = self.service.get(selected[0]) if selected else None
        variant = next((v for v in job.variants if v.seed == selected[1]), None) if job else None
        snapshot = self.session.snapshot()
        idle = not self.busy and not self.blocked
        self.import_button.setEnabled(bool(idle and not any(j.active for j in self.service.jobs())))
        self.bake.setEnabled(self.import_button.isEnabled())
        self.validate_button.setEnabled(bool(idle and variant and job.status == "ready"))
        self.load_button.setEnabled(
            bool(
                idle
                and variant
                and variant.validation
                and variant.validation.passed
                and snapshot.ready
                and snapshot.status == "paused"
                and not (snapshot.action and snapshot.action.active)
            )
        )
        self.cancel_button.setEnabled(bool(idle and job and job.active))
        if variant and job.request.kind == "import":
            text = (
                f"{variant.objects} parts · {variant.collision_hulls} collision shapes · "
                f"{variant.triangles:,} triangles · "
                + ("baked lighting" if job.request.look == "baked" else "live lighting")
                + f"\nSource {job.request.source_name} · {job.request.source_sha256[:16]}"
            )
            for note in variant.notes:
                text += "\n" + note
            if variant.validation:
                text += "\n" + variant.validation.message
            if variant.preview_note:
                text += "\n" + variant.preview_note
            self.details.setText(text)
        elif variant:
            text = (
                f"{variant.objects} solids · {variant.collision_hulls} collision hulls\n"
                f"Geometry {variant.content_sha256[:16]}"
            )
            if variant.textures:
                text += f"\nTextures: {', '.join(variant.textures)} · Poly Haven, CC0"
            if variant.validation:
                text += "\n" + variant.validation.message
                for probe in variant.validation.probes:
                    text += (
                        f"\nSupport Z {probe.settled_position[2]:.3f} m · "
                        f"speed {probe.speed:.4f} m/s · {probe.contacts} contacts"
                    )
            if variant.preview_note:
                text += "\n" + variant.preview_note
            self.details.setText(text)
        elif job:
            self.details.setText(f"{job.message}\n{self.service.root / str(job.id)}")
        else:
            self.details.setText(
                "Select a variant to validate or load it. "
                "Generation never changes the scene automatically."
            )

        self._show_previews(job, variant)

    def _show_previews(self, job, variant):
        for view, label in self.previews.items():
            preview = (
                next((p for p in variant.previews if p.view == view), None) if variant else None
            )
            if preview is None:
                label.clear()
                label.setVisible(False)
                label.setProperty("sha256", None)
                continue
            if label.property("sha256") == preview.sha256:
                continue  # Refresh runs every 250 ms; keep the shown thumbnail.
            if preview.sha256 not in self._pixmaps:
                pixmap = QPixmap()
                try:
                    pixmap.loadFromData(self.service.preview(job.id, variant.seed, view))
                except (ValueError, OSError):
                    pass
                self._pixmaps[preview.sha256] = (
                    None
                    if pixmap.isNull()
                    else pixmap.scaledToWidth(240, Qt.TransformationMode.SmoothTransformation)
                )
            thumbnail = self._pixmaps[preview.sha256]
            label.setVisible(thumbnail is not None)
            if thumbnail is not None:
                label.setPixmap(thumbnail)
                label.setProperty("sha256", preview.sha256)

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import a scene", str(Path.home()), "Scenes (*.blend *.glb)"
        )
        if not path:
            return
        self.busy = True
        self.activity_changed.emit()
        self._controls()
        self.summary.setText(f"Copying {Path(path).name} into the project…")
        look = "baked" if self.bake.isChecked() else "materials"

        def work():
            try:
                job = self.service.import_file(path, look=look)
                message = f"Importing {job.request.source_name} in isolated Blender."
            except Exception as error:
                message = str(error)
            if not self._closing:
                self._finished.emit(message)

        threading.Thread(target=work, daemon=True, name="workshop-import").start()

    def _operation(self, operation):
        job_id, seed = self._selection()
        version = self.session.snapshot().scene.version
        self.busy = True
        self.activity_changed.emit()
        self._controls()
        self.summary.setText(
            "Checking physical spawn/support…" if operation == "validate" else "Preparing world…"
        )

        def work():
            try:
                if operation == "validate":
                    message = self.service.validate(job_id, seed).message
                else:
                    command = self.service.load_command(job_id, seed, version)
                    self.session.submit(command).result(timeout=180)
                    message = "Loaded the world. Save the project to keep its portable geometry."
            except Exception as error:
                message = str(error)
            if not self._closing:
                self._finished.emit(message)

        threading.Thread(target=work, daemon=True, name="workshop-asset-ui").start()

    def _finish(self, message):
        self.busy = False
        self.refresh()
        self.summary.setText(message)
        self.activity_changed.emit()

    def _cancel(self):
        selected = self._selection()
        if selected:
            self.service.cancel(selected[0])
            self.refresh()

    def close_service(self):
        self._closing = True
        self.timer.stop()
        self.service.close()
