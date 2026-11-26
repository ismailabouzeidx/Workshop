"""Modeless native controls for the same project recorder exposed over MCP."""

import sys
from pathlib import Path

from PySide6.QtCore import QProcess, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..collection.models import (
    CollectionReport,
    CollectionStatus,
    ExportDataset,
    StartRecording,
    StopRecording,
)
from ..collection.setup import tools_python
from ..contracts import AddCamera
from ..scene import CameraDefinition
from .icons import icon


def caption(text):
    label = QLabel(text)
    label.setObjectName("muted")
    label.setWordWrap(True)
    return label


class CollectionDialog(QDialog):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.report = None
        self.pending = None
        self.polling = False
        self.error = ""
        self.schema = None
        self.thumbnail = None
        self.setWindowTitle("Data collection — Workshop")
        self.setWindowIcon(icon("dataset"))
        self.resize(560, 590)
        body = QVBoxLayout(self)
        body.setContentsMargins(22, 18, 22, 18)
        body.setSpacing(12)
        heading = QLabel("Data collection")
        heading.setObjectName("dialogHeading")
        body.addWidget(heading)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("agentTabs")
        body.addWidget(self.tabs, 1)

        capture = QWidget()
        self.tabs.addTab(capture, "Record")
        form_area = QVBoxLayout(capture)
        self.layer = QComboBox()
        self.layer.addItems(["RGB", "Instances"])
        self.layer.setAccessibleName("Preview layer")
        preview_bar = QHBoxLayout()
        preview_bar.addWidget(caption("Sensor preview"))
        preview_bar.addStretch()
        preview_bar.addWidget(self.layer)
        form_area.addLayout(preview_bar)
        self.preview = QLabel("Record an episode to preview the camera")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setFixedHeight(150)
        self.preview.setStyleSheet("background: #12151a; color: #8d99a8; border-radius: 7px")
        form_area.addWidget(self.preview)
        self.name = QLineEdit("workshop-demos")
        self.name.setMaxLength(64)
        self.task = QLineEdit()
        self.task.setPlaceholderText("e.g. Place the red block in the tray")
        self.task.setMaxLength(500)
        self.camera = QComboBox()
        self.add_camera = QPushButton("Add overhead camera")
        self.add_camera.clicked.connect(self._add_camera)
        cameras = QHBoxLayout()
        cameras.addWidget(self.camera, 1)
        cameras.addWidget(self.add_camera)
        self.robot = QComboBox()
        self.rate = QComboBox()
        for fps in (1, 5, 10, 15, 20, 24, 30, 60):
            self.rate.addItem(f"{fps} fps", fps)
        self.rate.setCurrentIndex(3)
        form = QFormLayout()
        form.setVerticalSpacing(8)
        form.addRow("Dataset", self.name)
        form.addRow("Task instruction", self.task)
        form.addRow("Scene camera", cameras)
        form.addRow("Robot", self.robot)
        form.addRow("Sample rate", self.rate)
        form_area.addLayout(form)
        self.take = QLabel()
        self.take.setWordWrap(True)
        self.take.setMinimumHeight(38)
        form_area.addWidget(self.take)
        form_area.addStretch()
        controls = QHBoxLayout()
        self.outcome = QComboBox()
        self.outcome.setAccessibleName("Episode outcome")
        for label, value in (
            ("Completed", "completed"),
            ("Success", "success"),
            ("Failure", "failure"),
        ):
            self.outcome.addItem(label, value)
        self.discard = QPushButton("Discard take")
        self.discard.clicked.connect(lambda: self._stop("discard"))
        controls.addWidget(self.outcome)
        controls.addWidget(self.discard)
        controls.addStretch()
        self.record = QPushButton("Record episode")
        self.record.setObjectName("primaryButton")
        self.record.clicked.connect(self._record)
        controls.addWidget(self.record)
        form_area.addLayout(controls)

        library = QWidget()
        self.tabs.addTab(library, "Datasets")
        exports = QVBoxLayout(library)
        self.library = QTreeWidget()
        self.library.setHeaderLabels(["Dataset", "Episodes", "Frames", "Rate"])
        self.library.setRootIsDecorated(False)
        self.library.setColumnWidth(0, 196)
        self.library.currentItemChanged.connect(self._formats)
        exports.addWidget(self.library, 1)
        export_row = QHBoxLayout()
        self.format = QComboBox()
        self.format.setAccessibleName("Export format")
        self.export_button = QPushButton("Export dataset")
        self.export_button.setObjectName("primaryButton")
        self.export_button.clicked.connect(self._export)
        export_row.addWidget(self.format)
        export_row.addStretch()
        export_row.addWidget(self.export_button)
        exports.addLayout(export_row)
        self.export_note = caption("Save an episode to export a dataset.")
        exports.addWidget(self.export_note)
        self.open_button = QPushButton("Open export folder")
        self.open_button.clicked.connect(self._open)
        exports.addWidget(self.open_button)
        self.setup = QPushButton("Set up export tools")
        self.setup.clicked.connect(self._setup)
        exports.addWidget(self.setup)
        self.installer = QProcess(self)
        self.installer.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.installer.finished.connect(self._installed)
        self.install_message = ""
        divider = QFrame()
        divider.setObjectName("divider")
        divider.setFixedHeight(1)
        body.addWidget(divider)
        self.note = caption("")
        body.addWidget(self.note)
        self.timer = QTimer(self)
        self.timer.setInterval(300)
        self.timer.timeout.connect(self._tick)
        self.name.textChanged.connect(self._controls)
        self.task.textChanged.connect(self._controls)
        self.robot.currentIndexChanged.connect(self._controls)
        self._controls()

    def showEvent(self, event):
        super().showEvent(event)
        self.timer.start()
        self._tick()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def _tick(self):
        if self.pending and self.pending.done():
            try:
                result = self.pending.result()
                if isinstance(result, CollectionReport):
                    self._apply(result)
            except Exception as exc:
                self.error = str(exc)
            self.pending = None
        self._scene()
        self._controls()
        if not self.pending:
            self.pending = self.session.submit(CollectionStatus())
            self.polling = True

    def _send(self, command):
        if self.pending and not self.polling:
            return
        self.error = ""
        self.pending = self.session.submit(command)
        self.polling = False
        self._controls()

    def _scene(self):
        scene = self.session.snapshot().scene
        if self.schema == (scene.id, scene.version):
            return
        self.schema = (scene.id, scene.version)
        self.camera.clear()
        for cam in scene.cameras:
            self.camera.addItem(f"{cam.id}   ·   {cam.width} × {cam.height}", cam.id)
        self.robot.clear()
        self.robot.addItem("Vision only", None)
        for entity in scene.entities:
            if entity.controller in ("source_position", "home_hold"):
                self.robot.addItem(f"{entity.name}   ·   {entity.id}", entity.id)

    def _apply(self, report):
        previous = self.report
        self.report = report
        if not previous or previous.datasets != report.datasets:
            selected = self.library.currentItem()
            selected = selected.text(0) if selected else self.name.text()
            self.library.clear()
            for item in report.datasets:
                row = QTreeWidgetItem(
                    [item.name, str(item.episodes), str(item.frames), f"{item.fps} fps"]
                )
                self.library.addTopLevelItem(row)
                if item.name == selected:
                    self.library.setCurrentItem(row)
            if not self.library.currentItem():
                self.library.setCurrentItem(self.library.topLevelItem(0))
            self._formats()
        active = report.recording
        if active and (
            not previous or not previous.recording or previous.recording.id != active.id
        ):
            self.name.setText(active.dataset)
            self.task.setText(active.task or "")
            for box, value in (
                (self.camera, active.camera_id),
                (self.rate, active.fps),
                (self.robot, active.robot_id),
            ):
                box.setCurrentIndex(max(0, box.findData(value)))
        dataset = next((d for d in report.datasets if d.name == self.name.text()), None)
        preview = active.preview_path if active else dataset.preview_path if dataset else None
        mask = Path(preview).with_suffix(".mask.png") if preview else None
        self.layer.setEnabled(bool(mask and mask.is_file()))
        use_mask = self.layer.isEnabled() and self.layer.currentIndex() == 1
        if (preview, use_mask) != self.thumbnail:
            self.thumbnail = (preview, use_mask)
            pixmap = QPixmap(preview) if preview and Path(preview).is_file() else QPixmap()
            if use_mask:
                import numpy as np
                from PIL import Image, ImageQt

                from ..cameras import instance_colors

                try:
                    with Image.open(mask) as pixels:
                        pixmap = QPixmap.fromImage(
                            ImageQt.ImageQt(instance_colors(np.asarray(pixels)))
                        )
                except FileNotFoundError:  # An episode can be saved between status and preview.
                    pass
            if pixmap.isNull():
                self.preview.setText("Record an episode to preview the camera")
            else:
                self.preview.setPixmap(
                    pixmap.scaled(
                        self.preview.size(),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
        job = report.export
        if job:
            self.export_note.setText(
                f"{job.dataset} · {job.format.upper()} · {job.status}"
                + (f"\n{job.error}" if job.error else "")
            )
        else:
            self.export_note.setText(
                "Choose an export format for the selected dataset."
                if report.datasets
                else "Save an episode to export a dataset."
            )
        self.open_button.setVisible(bool(job and job.path))

    def _formats(self, *_):
        self.format.clear()
        dataset = self._selected()
        if dataset:
            for fmt in dataset.formats:
                self.format.addItem("LeRobot v3.0" if fmt == "lerobot" else "COCO instances", fmt)

    def _selected(self):
        item = self.library.currentItem()
        if self.report and item:
            return next((d for d in self.report.datasets if d.name == item.text(0)), None)
        return None

    def _controls(self, *_):
        active = self.report.recording if self.report else None
        busy = bool(self.pending and not self.polling)
        ready = self.session.snapshot().ready
        for w in (self.name, self.task, self.camera, self.rate, self.robot):
            w.setEnabled(not active and not busy)
        self.add_camera.setVisible(not self.camera.count())
        self.add_camera.setEnabled(not busy and not active)
        self.record.setText("Save episode" if active else "Record episode")
        self.record.setEnabled(
            not busy
            and bool(
                active
                or (
                    ready
                    and self.camera.count()
                    and (self.task.text().strip() or not self.robot.currentData())
                    and self.name.text().strip()
                )
            )
        )
        for w in (self.discard, self.outcome):
            w.setVisible(bool(active))
            w.setEnabled(not busy)
        if active:
            self.take.setText(f"●  Recording    {active.frames:,} frames   ·   {active.fps} fps")
        elif self.robot.currentData():
            self.take.setText(
                "Play or move the robot to collect RGB, joint state and applied commands."
            )
        else:
            self.take.setText(
                "Captures the starting view and labels objects as the simulation advances."
            )
        note = self.report.message if self.report else ""
        self.note.setText(
            self.error
            or self.install_message
            or note
            or ("Ready to record." if ready else "Prepare the scene to record.")
        )
        job = self.report.export if self.report else None
        selected = self._selected()
        self.export_button.setEnabled(
            bool(
                not busy
                and selected
                and selected.episodes
                and self.format.count()
                and (not job or job.status != "exporting")
            )
        )
        self.open_button.setVisible(bool(job and job.path))
        self.setup.setVisible(
            not tools_python().is_file()
            or bool(job and job.status == "failed")
            or self.installer.state() != QProcess.ProcessState.NotRunning
        )

    def _setup(self):
        self.install_message = "Installing the CPU export tools…"
        self.error = ""
        self.setup.setEnabled(False)
        self.installer.start(sys.executable, ["-m", "workshop.collection.setup"])

    def _installed(self, code, _status):
        self.setup.setEnabled(True)
        self.install_message = "Export tools ready." if code == 0 else ""
        if code:
            self.error = bytes(self.installer.readAllStandardOutput()).decode(errors="replace")[
                -400:
            ]
        self._controls()

    def _add_camera(self):
        snapshot = self.session.snapshot()
        self._send(
            AddCamera(
                scene_version=snapshot.scene.version,
                camera=CameraDefinition(id="overhead", position=(0, 0, 3), quaternion=(1, 0, 0, 0)),
            )
        )

    def _record(self):
        if self.report and self.report.recording:
            self._stop(self.outcome.currentData())
            return
        s = self.session.snapshot()
        try:
            command = StartRecording(
                dataset=self.name.text().strip(),
                task=self.task.text().strip() or None,
                camera_id=self.camera.currentData(),
                robot_id=self.robot.currentData(),
                fps=self.rate.currentData(),
                scene_version=s.scene.version,
                episode=s.episode,
            )
        except ValueError:
            self.error = (
                "Use letters, digits, hyphens or underscores in the dataset name and enter a task."
            )
            self._controls()
            return
        self._send(command)

    def _stop(self, outcome):
        if self.report and self.report.recording:
            self._send(StopRecording(recording_id=self.report.recording.id, outcome=outcome))

    def _export(self):
        self._send(ExportDataset(dataset=self._selected().name, format=self.format.currentData()))

    def _open(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.report.export.path))
