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
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..agents.environment import SessionEnvironment
from ..agents.models import STAGES, RunRequest
from ..agents.runtime import JOINT, AgentRuntime
from .tool_inspector import ToolInspector


class AgentPanel(QFrame):
    activity_changed = Signal()
    select_requested = Signal(str)

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.setObjectName("agentPanel")
        self.setMinimumWidth(300)
        self.runtime = AgentRuntime(SessionEnvironment(session))
        self._snapshot = session.snapshot()
        self._blocked = False
        self._record = None
        self._working = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 22, 22, 16)
        layout.setSpacing(16)
        heading = QHBoxLayout()
        title = QLabel("Agent")
        title.setObjectName("panelHeading")
        heading.addWidget(title)
        heading.addStretch()
        self.inspect_tools = QPushButton("Inspect tools")
        self.inspect_tools.setAccessibleName("Inspect agent tools")
        self.inspect_tools.clicked.connect(self._inspect_tools)
        heading.addWidget(self.inspect_tools)
        mode = QLabel("LOCAL · SCRIPTED")
        mode.setObjectName("eyebrow")
        mode.setToolTip("A LangGraph reference workflow. No language model or API key is used.")
        heading.addWidget(mode)
        layout.addLayout(heading)
        divider = QFrame()
        divider.setObjectName("divider")
        divider.setFixedHeight(1)
        layout.addWidget(divider)

        caption = QLabel("TASK  /  GO2 JOINT CHECK")
        caption.setObjectName("eyebrow")
        layout.addWidget(caption)
        name = QLabel("Joint reach & return")
        name.setObjectName("taskHeading")
        layout.addWidget(name)
        description = QLabel(
            "Move the front-right hip to a bounded target, return to its starting "
            "target, and verify both movements against physical observations."
        )
        description.setObjectName("muted")
        description.setWordWrap(True)
        layout.addWidget(description)
        form = QFormLayout()
        form.setVerticalSpacing(10)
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
        layout.addWidget(self.summary)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("agentTabs")
        execution = QWidget()
        flow = QVBoxLayout(execution)
        flow.setContentsMargins(0, 14, 0, 0)
        flow.setSpacing(0)
        self.stage_labels = {}
        for number, (key, title) in enumerate(STAGES, 1):
            row = QFrame()
            row.setObjectName("stageRow")
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 10, 0, 10)
            marker = QLabel(f"{number:02}")
            marker.setObjectName("stageMarker")
            marker.setFixedWidth(26)
            text = QLabel(title)
            state = QLabel("—")
            state.setObjectName("muted")
            line.addWidget(marker)
            line.addWidget(text, 1)
            line.addWidget(state)
            flow.addWidget(row)
            self.stage_labels[key] = (marker, text, state)
        flow.addStretch()
        self.measurement = QLabel("Live observations appear when a robot is ready.")
        self.measurement.setWordWrap(True)
        self.measurement.setObjectName("measurement")
        flow.addWidget(self.measurement)
        execution_scroll = QScrollArea()
        execution_scroll.setWidgetResizable(True)
        execution_scroll.setWidget(execution)
        self.tabs.addTab(execution_scroll, "Execution")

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
        self.update_environment(self._snapshot)
        self.tool_inspector = ToolInspector(self)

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
        robots = tuple(
            e
            for e in snapshot.scene.entities
            if e.asset_id == "unitree_go2" and e.controller == "home_hold"
        )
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
            and self.robot.count() > 0
            and self._snapshot.ready
            and self._snapshot.status == "paused"
            and not (action and action.active)
        )
        self.run_button.setEnabled(available)
        self.stop_button.setEnabled(working)
        self.robot.setEnabled(not working)
        self.target.setEnabled(not working)
        self.export.setEnabled(self._record is not None and not working)
        if self._record is None:
            self.summary.setText(
                "Ready to run. The task controls playback and pauses when finished."
                if available
                else "Spawn a Unitree Go2 to start."
                if not self.robot.count()
                else "Prepare and pause the scene to run this task."
            )
        elif not working and (
            str(self._record.request.scene_id) != self._snapshot.scene.id
            or self._record.request.scene_version != self._snapshot.scene.version
            or self._record.request.episode != self._snapshot.episode
        ):
            self.summary.setText(
                f"Previous episode · {self._record.status}. Run again to check the current scene."
            )
            self.summary.setStyleSheet("")

    def _start(self):
        try:
            request = RunRequest(
                scene_id=self._snapshot.scene.id,
                scene_version=self._snapshot.scene.version,
                episode=self._snapshot.episode,
                entity_id=self.robot.currentData(),
                target=self.target.value(),
            )
            self.runtime.start(request)
            self.select_requested.emit(request.entity_id)
        except ValueError as error:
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
            completed = sum(s.status == "succeeded" for s in record.stages)
            stage = next((s.title for s in record.stages if s.status == "running"), "Starting…")
            self.summary.setText(
                f"{completed} / 5   ·   {stage}"
                if record.active
                else f"{record.status.capitalize()}   ·   {record.message}"
            )
            self.summary.setStyleSheet(
                "color: #edab9f"
                if record.status == "failed"
                else "color: #a8d5bc"
                if not record.active
                else ""
            )
            self.run_id.setText(f"RUN  {str(record.id)[:8]}  ·  {record.status.upper()}")
            self.trace.clear()
            for number, s in enumerate(record.stages, 1):
                marker, text, status = self.stage_labels[s.key]
                marker.setText("✓" if s.status == "succeeded" else f"{number:02}")
                color = (
                    "#a8d5bc"
                    if s.status == "succeeded"
                    else "#eef3fa"
                    if s.status == "running"
                    else "#8795a6"
                )
                marker.setStyleSheet(f"color: {color}")
                text.setStyleSheet(f"color: {color}")
                status.setText(
                    "Running"
                    if s.status == "running"
                    else "Done"
                    if s.status == "succeeded"
                    else s.status.capitalize()
                    if s.status != "pending"
                    else "—"
                )
                if s.status == "pending":
                    continue
                item = QTreeWidgetItem(
                    self.trace, [s.title, str(s.observation.step) if s.observation else ""]
                )
                QTreeWidgetItem(item, [s.status.capitalize() + " · " + s.message])
                if s.action:
                    QTreeWidgetItem(item, [f"move_joints · {str(s.action.id)[:8]}"])
                    QTreeWidgetItem(
                        item,
                        [f"{s.action.status} · {s.action.trajectory_duration:.3f} s reference"],
                    )
                if s.observation:
                    joint = next(j for j in s.observation.robot.joints if j.name == JOINT)
                    QTreeWidgetItem(
                        item, [f"Measured {joint.position:+.3f} rad · {joint.velocity:+.3f} rad/s"]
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
