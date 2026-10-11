"""Native task workspace: configuration, execution stages, and physical evidence."""

import json
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..agents.environment import SessionEnvironment
from ..agents.models import LanguageRequest, RunRequest
from ..agents.provider import ModelConnection
from ..agents.runtime import JOINT, AgentRuntime
from ..training.service import TrainingService
from .camera_panel import CameraPanel
from .model_connection import ModelConnectionDialog
from .tool_inspector import ToolInspector
from .training_panel import TrainingPanel


class AgentPanel(QFrame):
    activity_changed = Signal()
    select_requested = Signal(str)

    def __init__(self, session, parent=None, *, training_root=None):
        super().__init__(parent)
        self.setObjectName("agentPanel")
        self.setMinimumWidth(300)
        training = TrainingService(training_root or Path("artifacts/training"))
        self.runtime = AgentRuntime(SessionEnvironment(session), training=training)
        self._snapshot = session.snapshot()
        self._blocked = False
        self._record = None
        self._working = False
        self._start_error = ""
        self._shown_training = set()
        self._shown_captures = set()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 22, 22, 16)
        layout.setSpacing(12)
        heading = QHBoxLayout()
        title = QLabel("Agent")
        title.setObjectName("panelHeading")
        heading.addWidget(title)
        heading.addStretch()
        self.inspect_tools = QPushButton("Inspect tools")
        self.inspect_tools.setAccessibleName("Inspect agent tools")
        self.inspect_tools.clicked.connect(self._inspect_tools)
        heading.addWidget(self.inspect_tools)
        self.model_button = QPushButton("Model")
        self.model_button.clicked.connect(self._configure_model)
        heading.addWidget(self.model_button)
        layout.addLayout(heading)
        self.mode = QComboBox()
        self.mode.setAccessibleName("Agent task mode")
        self.mode.addItems(["Language task", "Reference joint check"])
        self.mode.currentIndexChanged.connect(self._mode_changed)
        layout.addWidget(self.mode)
        self.model_label = QLabel()
        self.model_label.setObjectName("muted")
        self.model_label.setWordWrap(True)
        layout.addWidget(self.model_label)
        self.prompt = QPlainTextEdit()
        self.prompt.setAccessibleName("Agent task prompt")
        self.prompt.setPlaceholderText(
            "Describe a task…\nFor example: train a policy to teach the Go2 to walk."
        )
        self.prompt.setFixedHeight(90)
        self.prompt.textChanged.connect(self._clear_start_error)
        layout.addWidget(self.prompt)
        form = QFormLayout()
        form.setVerticalSpacing(8)
        self.robot = QComboBox()
        self.robot.setAccessibleName("Task robot")
        self.robot.currentIndexChanged.connect(self._robot_changed)
        self.target = QDoubleSpinBox()
        self.target.setAccessibleName("Task joint target")
        self.target.setRange(0.05, 0.12)
        self.target.setDecimals(3)
        self.target.setSingleStep(0.01)
        self.target.setSuffix(" rad")
        self.target.setValue(0.08)
        self.target.setKeyboardTracking(False)
        form.addRow("Robot", self.robot)
        form.addRow("Hip target", self.target)
        self.form = form
        layout.addLayout(form)
        buttons = QHBoxLayout()
        self.run_button = QPushButton("Run task")
        self.run_button.setObjectName("primaryButton")
        self.run_button.setAccessibleName("Run agent task")
        self.run_button.clicked.connect(self._start)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.runtime.cancel)
        buttons.addWidget(self.run_button, 1)
        buttons.addWidget(self.stop_button)
        layout.addLayout(buttons)

        self.summary = QLabel("Spawn a Unitree Go2 to start.")
        self.summary.setWordWrap(True)
        self.summary.setObjectName("runSummary")
        self.summary.setMinimumHeight(56)
        layout.addWidget(self.summary)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("agentTabs")
        execution = QWidget()
        flow = QVBoxLayout(execution)
        flow.setContentsMargins(0, 14, 0, 0)
        flow.setSpacing(0)
        self.execution = QTreeWidget()
        self.execution.setAccessibleName("Agent execution steps")
        self.execution.setHeaderLabels(["Execution", "Status"])
        self.execution.setRootIsDecorated(False)
        self.execution.setColumnWidth(0, 210)
        flow.addWidget(self.execution, 1)
        self.response = QTextEdit()
        self.response.setReadOnly(True)
        self.response.setAccessibleName("Model response")
        self.response.setFixedHeight(76)
        self.response.hide()
        flow.addWidget(self.response)
        self.measurement = QLabel("Live observations appear when a robot is ready.")
        self.measurement.setWordWrap(True)
        self.measurement.setObjectName("measurement")
        flow.addWidget(self.measurement)
        self.tabs.addTab(execution, "Execution")

        self.trace = QTreeWidget()
        self.trace.setAccessibleName("Agent tool trace")
        self.trace.setHeaderLabels(["Tool / result", "Step"])
        self.trace.setColumnWidth(0, 245)
        self.trace.setRootIsDecorated(True)
        self.tabs.addTab(self.trace, "Trace")
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setAccessibleName("Agent run evidence")
        self.tabs.addTab(self.details, "Evidence")
        self.training_panel = TrainingPanel(training, self)
        self.tabs.addTab(self.training_panel, "Training")
        self.camera_panel = CameraPanel(self)
        self.tabs.addTab(self.camera_panel, "Cameras")
        layout.addWidget(self.tabs, 1)
        footer = QHBoxLayout()
        self.run_id = QLabel("LangGraph  ·  observe / move / cancel")
        self.run_id.setObjectName("eyebrow")
        self.export = QPushButton("Export run")
        self.export.clicked.connect(self._export)
        self.export.setEnabled(False)
        footer.addWidget(self.run_id, 1)
        footer.addWidget(self.export)
        layout.addLayout(footer)
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self._mode_changed()
        self.update_environment(self._snapshot)
        self.tool_inspector = ToolInspector(self, training=training)

    def _configure_model(self):
        dialog = ModelConnectionDialog(
            self.runtime.connection or ModelConnection.from_environment(), self
        )
        if dialog.exec():
            self.runtime.connection = dialog.connection
            self._mode_changed()

    def _mode_changed(self):
        self._start_error = ""
        language = self.mode.currentIndex() == 0
        self.prompt.setVisible(language)
        self.form.setRowVisible(self.target, not language)
        connection = self.runtime.connection or ModelConnection.from_environment()
        self.model_label.setText(
            (
                f"Ollama · {connection.model}"
                if connection.model
                else "Choose an Ollama model to run language tasks"
            )
            if language
            else "Local · scripted verification baseline"
        )
        if hasattr(self, "run_button"):
            self._controls()

    def _clear_start_error(self):
        self._start_error = ""
        self._controls()

    def _inspect_tools(self):
        self._refresh_tools()
        self.tool_inspector.show()
        self.tool_inspector.raise_()

    def _refresh_tools(self):
        entity_id = self.robot.currentData()
        try:
            capabilities = self.runtime.environment.capabilities(entity_id) if entity_id else None
        except ValueError:
            # A scene edit can finish between the UI publication and discovery.
            capabilities = None
        self.tool_inspector.update_environment(self._snapshot, entity_id, capabilities)

    def update_environment(self, snapshot, *, blocked=False):
        self._snapshot, self._blocked = snapshot, blocked
        robots = tuple(e for e in snapshot.scene.entities if e.shape == "robot")
        ids = tuple(self.robot.itemData(i) for i in range(self.robot.count()))
        if ids != tuple(e.id for e in robots):
            selected = self.robot.currentData()
            with QSignalBlocker(self.robot):
                self.robot.clear()
                for entity in robots:
                    self.robot.addItem(entity.name, entity.id)
                index = self.robot.findData(selected)
                if index >= 0:
                    self.robot.setCurrentIndex(index)
        selected = next((e for e in snapshot.entities if e.id == self.robot.currentData()), None)
        if selected:
            joint = next((j for j in selected.joints if j.name == JOINT), None)
            if joint:
                self.measurement.setText(
                    f"FR hip   {joint.position:+.3f} rad\n"
                    f"Velocity   {joint.velocity:+.3f} rad/s\n"
                    f"World contacts   {snapshot.contacts}   ·   {snapshot.time:.2f} s"
                )
        self._controls()
        if hasattr(self, "tool_inspector") and self.tool_inspector.isVisible():
            self._refresh_tools()

    def select_robot(self, entity_id):
        if not self.runtime.working:
            index = self.robot.findData(entity_id)
            if index >= 0:
                with QSignalBlocker(self.robot):
                    self.robot.setCurrentIndex(index)

    def _robot_changed(self):
        if self.robot.currentData():
            self.select_requested.emit(self.robot.currentData())
        self._controls()
        if hasattr(self, "tool_inspector") and self.tool_inspector.isVisible():
            self._refresh_tools()

    def _controls(self):
        working = self.runtime.working
        action = self._snapshot.action
        available = (
            not working
            and not self._blocked
            and (self.robot.count() > 0 or self.mode.currentIndex() == 0)
            and self._snapshot.ready
            and self._snapshot.status == "paused"
            and not (action and action.active)
        )
        language = self.mode.currentIndex() == 0
        self.run_button.setEnabled(
            available and (not language or bool(self.prompt.toPlainText().strip()))
        )
        self.stop_button.setEnabled(working)
        self.robot.setEnabled(not working)
        self.target.setEnabled(not working)
        self.prompt.setEnabled(not working)
        self.mode.setEnabled(not working)
        self.model_button.setEnabled(not working)
        self.export.setEnabled(self._record is not None and not working)
        if self._record is None:
            self.summary.setText(
                self._start_error
                if self._start_error
                else "Describe a task. The agent discovers tools and reports physical results."
                if language and available
                else "Ready to run the reference joint check."
                if available
                else "Spawn a Unitree Go2 to start."
                if not self.robot.count()
                else "Prepare and pause the scene to run this task."
            )
        elif not working and (
            str((self._record.current_identity or self._record.request).scene_id)
            != self._snapshot.scene.id
            or (self._record.current_identity or self._record.request).scene_version
            != self._snapshot.scene.version
            or (self._record.current_identity or self._record.request).episode
            != self._snapshot.episode
        ):
            self.summary.setText(
                f"Previous episode · {self._record.status}. Run again to check the current scene."
            )
            self.summary.setStyleSheet("")

    def _start(self):
        try:
            identity = dict(
                scene_id=self._snapshot.scene.id,
                scene_version=self._snapshot.scene.version,
                episode=self._snapshot.episode,
                entity_id=self.robot.currentData() or "world",
            )
            request = (
                LanguageRequest(**identity, prompt=self.prompt.toPlainText())
                if self.mode.currentIndex() == 0
                else RunRequest(**identity, target=self.target.value())
            )
            self.runtime.start(request)
            self.select_requested.emit(request.entity_id)
        except ValueError as error:
            self._start_error = str(error)
            self.summary.setText(str(error))
            return
        self.tabs.setCurrentIndex(0)
        self.refresh()

    def refresh(self):
        working = self.runtime.working
        if working != self._working:
            self._working = working
            self.activity_changed.emit()
        record = self.runtime.snapshot()
        if record is not None and record != self._record:
            self._record = record
            if record.current_identity:
                index = self.robot.findData(record.current_identity.entity_id)
                if index >= 0:
                    changed = self.robot.currentIndex() != index
                    with QSignalBlocker(self.robot):
                        self.robot.setCurrentIndex(index)
                    if changed:
                        self.select_requested.emit(record.current_identity.entity_id)
            for stage in record.stages:
                if stage.title == "capture_camera" and stage.result:
                    if stage.result["id"] not in self._shown_captures:
                        self._shown_captures.add(stage.result["id"])
                        try:
                            self.camera_panel.show_capture(stage.result)
                            self.tabs.setCurrentWidget(self.camera_panel)
                        except (OSError, ValueError) as error:
                            self.camera_panel.summary.setText(str(error))
                if stage.title == "start_training" and stage.result:
                    job_id = stage.result["id"]
                    if job_id not in self._shown_training:
                        self._shown_training.add(job_id)
                        self.training_panel.refresh()
                        self.tabs.setCurrentWidget(self.training_panel)
            completed = sum(s.status == "succeeded" for s in record.stages)
            stage = next(
                (s.title for s in record.stages if s.status == "running"), "Choosing a tool…"
            )
            self.summary.setText(
                f"{completed} tools complete · {stage}"
                if record.active and record.profile == "language"
                else f"{completed} / 5 · {stage}"
                if record.active
                else f"{record.status.capitalize()} · {record.message}"
            )
            self.summary.setStyleSheet(
                "color: #edab9f"
                if record.status == "failed" or any(s.status == "failed" for s in record.stages)
                else "color: #a8d5bc"
                if not record.active
                else ""
            )
            self.response.setVisible(bool(record.model_response))
            self.response.setPlainText("Model response\n" + record.model_response)
            self.run_id.setText(f"RUN  {str(record.id)[:8]}  ·  {record.status.upper()}")
            self.trace.clear()
            self.execution.clear()
            for number, s in enumerate(record.stages, 1):
                QTreeWidgetItem(self.execution, [f"{number:02}  {s.title}", s.status.capitalize()])
                if s.status == "pending":
                    continue
                item = QTreeWidgetItem(
                    self.trace, [s.title, str(s.observation.step) if s.observation else ""]
                )
                QTreeWidgetItem(item, [s.status.capitalize() + " · " + s.message])
                if s.arguments is not None:
                    QTreeWidgetItem(item, [json.dumps(s.arguments)])
                if s.action:
                    QTreeWidgetItem(item, [f"move_joints · {str(s.action.id)[:8]}"])
                    QTreeWidgetItem(
                        item,
                        [f"{s.action.status} · {s.action.trajectory_duration:.3f} s reference"],
                    )
                if s.observation:
                    joint = (
                        next((j for j in s.observation.robot.joints if j.name == JOINT), None)
                        if s.observation.robot
                        else None
                    )
                    if joint:
                        QTreeWidgetItem(
                            item,
                            [f"Measured {joint.position:+.3f} rad · {joint.velocity:+.3f} rad/s"],
                        )
            self.trace.expandAll()
            self.details.setPlainText(json.dumps(record.model_dump(mode="json"), indent=2))
            self.export.setEnabled(not working)
        self._controls()

    def _export(self):
        if self._record is None or self.runtime.working:
            return
        file, _ = QFileDialog.getSaveFileName(
            self, "Export run evidence", f"run-{str(self._record.id)[:8]}.json", "JSON (*.json)"
        )
        if file:
            try:
                Path(file).write_text(self._record.model_dump_json(indent=2), encoding="utf-8")
            except OSError as error:
                self.summary.setText(f"Export failed: {error}")

    def close_runtime(self):
        self.tool_inspector.close()
        self._timer.stop()
        self.runtime.close()
        self.training_panel.close_service()
