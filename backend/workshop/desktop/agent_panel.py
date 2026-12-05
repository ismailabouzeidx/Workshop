"""Native task workspace: configuration, execution stages, and physical evidence."""

import json
import re
from pathlib import Path
from random import SystemRandom

from PySide6.QtCore import QSignalBlocker, QTimer, Signal
from PySide6.QtWidgets import (
    QBoxLayout,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..agents.acceptance import status_text
from ..agents.environment import SessionEnvironment
from ..agents.models import LanguageRequest, RunRequest
from ..agents.provider import ModelConnection
from ..agents.runtime import JOINT, AgentRuntime
from ..external.service import EnvironmentService
from ..locations import data_root
from ..training.service import TrainingService
from .camera_panel import CameraPanel
from .conversation import Conversation
from .conversation_view import ConversationView
from .enter_sends import EnterSends
from .environment_panel import EnvironmentPanel
from .icons import icon
from .mcp_hosting import McpHosting
from .model_connection import ModelConnectionDialog
from .model_preferences import ModelPreferences
from .prompt_examples import EXAMPLE_SEQUENCE, RECORDING_EXAMPLE
from .reference_image import ReferenceButton
from .tool_inspector import ToolInspector
from .training_panel import TrainingPanel

WELCOME_QUIPS = (
    "What are we building?",
    "What should we teach a robot?",
    "Got a world in mind?",
    "What should move next?",
    "Where do we start?",
    "What are we trying today?",
)

STARTER_PROMPTS = (
    (
        "Train a policy",
        "Train a walking policy for the selected robot. If no robot is selected, "
        "discover the installed robots and spawn a Unitree Go2 first.",
    ),
    (
        "Build a world",
        "Create seeded rough terrain for locomotion and inspect its training configuration.",
    ),
    ("Record a demo", RECORDING_EXAMPLE),
    (
        "Explore tools",
        "Inspect the current scene and summarize the tools available for this project.",
    ),
)


# A line that opens the model's "Assumptions:" section, however it is decorated.
ASSUMPTIONS = re.compile(
    r"^[\s#*_>]*assumptions(?: made)?\s*:?[\s*_]*$", re.IGNORECASE | re.MULTILINE
)


def split_assumptions(text):
    """The model's answer, and the lines of its closing "Assumptions:" section."""
    found = list(ASSUMPTIONS.finditer(text))
    if not found:
        return text.strip(), ()
    items = (
        re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        for line in text[found[-1].end() :].splitlines()
    )
    return text[: found[-1].start()].strip(), tuple(item for item in items if item)


class AgentPanel(QFrame):
    message_submitted = Signal(str)
    activity_changed = Signal()
    select_requested = Signal(str)

    def __init__(self, session, parent=None, *, training_root=None):
        super().__init__(parent)
        self.setObjectName("agentPanel")
        self.setMinimumWidth(380)
        root = training_root or data_root() / "training"
        environments = EnvironmentService(root.parent / "environments", assets=session.assets)
        training = TrainingService(root, environments=environments)
        self.runtime = AgentRuntime(
            SessionEnvironment(session), training=training, environments=environments
        )
        self.preferences = ModelPreferences()
        self.runtime.connection = self.preferences.load()
        self.hosting = McpHosting(
            self.runtime,
            self.preferences,
            context_root=root.parent / "agent" if training_root is not None else None,
        )
        self.conversation = Conversation(
            root.parent / "conversation.json" if training_root is not None else None
        )
        # Every finished run is kept with the project, beside its conversation.
        self.runtime.records = root.parent / "runs" if training_root is not None else None
        self._saved_turns = {t.id for t in self.conversation.data.turns}
        self._snapshot = session.snapshot()
        self._blocked = False
        self._record = None
        self._working = False
        self._start_error = ""
        self._shown_training = set()
        self._shown_captures = set()
        self._primary = True
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 16, 24, 16)
        layout.setSpacing(8)
        self.header = QWidget()
        heading = QHBoxLayout(self.header)
        heading.setContentsMargins(0, 0, 0, 0)
        heading.setSpacing(4)
        title = QLabel("Conversation")
        title.setObjectName("conversationHeading")
        heading.addWidget(title)
        heading.addStretch()
        self.activity_button = QToolButton()
        self.activity_button.setText("Activity")
        self.activity_button.setAccessibleName("Open task activity and artifacts")
        self.activity_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        heading.addWidget(self.activity_button)
        self.inspect_tools = QPushButton("Tools")
        self.inspect_tools.setToolTip("Inspect agent tools")
        self.inspect_tools.setAccessibleName("Inspect agent tools")
        self.inspect_tools.clicked.connect(self._inspect_tools)
        heading.addWidget(self.inspect_tools)
        self.model_button = QPushButton("Model")
        self.model_button.clicked.connect(self._configure_model)

        layout.addWidget(self.header)

        body = QWidget()
        body.setObjectName("agentBody")
        center = QHBoxLayout(body)
        center.setContentsMargins(0, 0, 0, 0)
        center.addStretch()
        self.surface = QFrame()
        self.surface.setObjectName("taskSurface")
        self.surface.setMaximumWidth(720)
        self.task_layout = QVBoxLayout(self.surface)
        self.task_layout.setContentsMargins(0, 0, 0, 0)
        self.task_layout.setSpacing(14)
        self._welcome_top = QSpacerItem(
            0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding
        )
        self.task_layout.addItem(self._welcome_top)
        self.hero = QWidget()
        self.hero.setObjectName("agentHero")
        intro = QVBoxLayout(self.hero)
        intro.setContentsMargins(0, 0, 0, 2)
        intro.setSpacing(10)
        self.welcome_title = QLabel(SystemRandom().choice(WELCOME_QUIPS))
        self.welcome_title.setObjectName("agentWelcomeTitle")
        self.welcome_title.setWordWrap(True)
        intro.addWidget(self.welcome_title)
        self.task_layout.addWidget(self.hero)

        composer = QFrame()
        composer.setObjectName("agentComposer")
        composer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        compose = QVBoxLayout(composer)
        compose.setContentsMargins(12, 10, 10, 8)
        compose.setSpacing(6)
        self.prompt = QPlainTextEdit()
        self.prompt.setObjectName("taskPrompt")
        self.prompt.setAccessibleName("Agent task prompt")
        self.prompt.setPlaceholderText(next(EXAMPLE_SEQUENCE))
        self.prompt.setFixedHeight(44)
        self.prompt.textChanged.connect(self._clear_start_error)
        self.prompt.document().documentLayout().documentSizeChanged.connect(
            lambda size: self._fit_prompt()
        )
        compose.addWidget(self.prompt)
        options = QHBoxLayout()
        self.options_layout = options
        options.setContentsMargins(0, 0, 0, 0)
        options.setSpacing(8)
        context = QHBoxLayout()
        context.setContentsMargins(0, 0, 0, 0)
        options.addLayout(context, 1)
        self.mode = QComboBox()
        self.mode.setAccessibleName("Agent task mode")
        self.mode.addItems(["Task", "Reference check"])
        self.mode.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.mode.setMinimumContentsLength(10)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.mode.hide()
        self.model_button.setObjectName("composerModel")
        self.model_button.setMaximumWidth(240)
        context.addWidget(self.model_button)
        self.reference = ReferenceButton()
        self.reference.setVisible(session.assets is not None)
        context.addWidget(self.reference)
        self.robot = QComboBox(self)
        self.robot.setAccessibleName("Task robot")
        self.robot.setPlaceholderText("Scene")
        self.robot.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.robot.setMinimumContentsLength(10)
        self.robot.currentIndexChanged.connect(self._robot_changed)
        self.robot.hide()
        self.budget = QDoubleSpinBox()
        self.budget.setAccessibleName("Task spend budget")
        self.budget.setRange(0, 1000)
        self.budget.setDecimals(2)
        self.budget.setSingleStep(0.5)
        self.budget.setPrefix("$")
        self.budget.setSpecialValueText("No budget")
        self.budget.setKeyboardTracking(False)
        self.budget.setValue(self.preferences.budget_usd())
        self.budget.setToolTip(
            "Model spend this task may use; the agent plans its scene drafts to finish "
            "within it and answers in text once it is used up."
        )
        self.budget.valueChanged.connect(self.preferences.save_budget_usd)
        context.addWidget(self.budget)
        self.thinking = QToolButton()
        self.thinking.setObjectName("composerToggle")
        self.thinking.setText("Thinking")
        self.thinking.setCheckable(True)
        self.thinking.setChecked(self.preferences.show_thinking())
        self.thinking.setAccessibleName("Show the model's thinking")
        self.thinking.setToolTip(
            "Show the model's reasoning above each answer, as it streams and afterwards."
        )
        self.thinking.toggled.connect(self._show_thinking)
        context.addWidget(self.thinking)
        context.addStretch()
        submission = QHBoxLayout()
        submission.addStretch()
        options.addLayout(submission)
        self.run_button = QPushButton(icon("send", "#ffffff"), "")
        self.run_button.setObjectName("sendButton")
        self.run_button.setShortcut("Ctrl+Return")
        self.run_button.setFixedSize(30, 30)
        self.run_button.setToolTip("Send message (Enter; Shift+Enter for a new line)")
        self.run_button.setAccessibleName("Run agent task")
        self.run_button.clicked.connect(self._start)
        EnterSends(self.prompt, self.run_button)
        self.stop_button = QPushButton(icon("stop", "#e4e4e7"), "")
        self.stop_button.setFixedSize(30, 30)
        self.stop_button.setToolTip("Stop task")
        self.stop_button.setAccessibleName("Stop agent task")
        self.stop_button.clicked.connect(self.runtime.cancel)
        submission.addWidget(self.run_button)
        submission.addWidget(self.stop_button)
        compose.addLayout(options)
        self.target = QDoubleSpinBox()
        self.target.setAccessibleName("Task joint target")
        self.target.setRange(0.05, 0.12)
        self.target.setDecimals(3)
        self.target.setSingleStep(0.01)
        self.target.setSuffix(" rad")
        self.target.setValue(0.08)
        self.target.setKeyboardTracking(False)
        self.form = QFormLayout()
        self.form.addRow("Hip target", self.target)
        compose.addLayout(self.form)
        self.composer = composer
        self.task_layout.addWidget(composer)

        self.starters = QWidget()
        self.starters.setObjectName("taskStarters")
        starters = QHBoxLayout(self.starters)
        starters.setContentsMargins(0, 0, 0, 0)
        starters.setSpacing(4)
        self.starter_buttons = []
        for title, prompt in STARTER_PROMPTS:
            button = QPushButton(title)
            button.setObjectName("taskStarter")
            button.setToolTip(prompt)
            button.setAccessibleDescription("Fill the task prompt without starting execution.")
            button.clicked.connect(lambda checked=False, prompt=prompt: self._use_starter(prompt))
            self.starter_buttons.append(button)
            starters.addWidget(button)
        starters.addStretch()
        self.task_layout.addWidget(self.starters)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setObjectName("runSummary")
        self.task_layout.addWidget(self.summary)
        # The model's final answer, and the choices it made that nobody specified.
        self.reply = ConversationView()
        self.reply.dataset_root = session.dataset_root
        self.reply.show_thinking = self.thinking.isChecked()
        self.reply.activity_requested.connect(lambda: self._show_details(0))
        self.reply.hide()
        self.task_layout.insertWidget(2, self.reply, 1)
        # The agent's question about a missing detail, with its suggested answers.
        self.question = QFrame()
        self.question.setObjectName("agentQuestion")
        asking = QVBoxLayout(self.question)
        asking.setContentsMargins(10, 8, 10, 8)
        self.question_text = QLabel()
        self.question_text.setWordWrap(True)
        self.question_text.setAccessibleName("Agent question")
        asking.addWidget(self.question_text)
        # One suggested answer per row, so each reads in full.
        self.question_options = QVBoxLayout()
        self.question_options.setSpacing(4)
        asking.addLayout(self.question_options)
        typed = QHBoxLayout()
        self.answer_text = QLineEdit()
        self.answer_text.setAccessibleName("Answer to the agent")
        self.answer_text.setPlaceholderText("Or type your own answer…")
        self.answer_text.returnPressed.connect(lambda: self._answer(self.answer_text.text()))
        typed.addWidget(self.answer_text, 1)
        self.answer_button = QPushButton("Answer")
        self.answer_button.clicked.connect(lambda: self._answer(self.answer_text.text()))
        typed.addWidget(self.answer_button)
        asking.addLayout(typed)
        self.question.hide()
        self._asked = None
        self.task_layout.addWidget(self.question)

        self.activity = QWidget()
        self.activity.setObjectName("taskActivity")
        activity = QVBoxLayout(self.activity)
        activity.setContentsMargins(0, 0, 0, 0)
        activity.setSpacing(8)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("agentTabs")
        execution = QWidget()
        flow = QVBoxLayout(execution)
        flow.setContentsMargins(0, 10, 0, 0)
        flow.setSpacing(0)
        self.execution = QTreeWidget()
        self.execution.setAccessibleName("Agent execution steps")
        self.execution.setHeaderLabels(["Execution", "Status"])
        self.execution.setRootIsDecorated(False)
        self.execution.setColumnWidth(0, 250)
        flow.addWidget(self.execution, 1)
        self.measurement = QLabel("Live observations appear when a robot is ready.")
        self.measurement.setWordWrap(True)
        self.measurement.setObjectName("measurement")
        flow.addWidget(self.measurement)
        self.tabs.addTab(execution, "Execution")
        self.trace = QTreeWidget()
        self.trace.setAccessibleName("Agent tool trace")
        self.trace.setHeaderLabels(["Tool / result", "Step"])
        self.trace.setColumnWidth(0, 300)
        self.tabs.addTab(self.trace, "Trace")
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setAccessibleName("Agent run evidence")
        self.tabs.addTab(self.details, "Evidence")
        self.training_panel = TrainingPanel(training, self, assets=session.assets)
        self.tabs.addTab(self.training_panel, "Training")
        self.camera_panel = CameraPanel(self)
        self.tabs.addTab(self.camera_panel, "Cameras")
        self.environment_panel = EnvironmentPanel(environments, session, self)
        self.environment_panel.activity_changed.connect(self.refresh)
        self.tabs.addTab(self.environment_panel, "Environments")
        activity.addWidget(self.tabs, 1)
        footer = QHBoxLayout()
        self.run_id = QLabel("Task activity")
        self.run_id.setObjectName("eyebrow")
        self.back_to_prompt = QPushButton("Back to task")
        self.back_to_prompt.clicked.connect(self._back_to_prompt)
        self.export = QPushButton("Export run")
        self.export.clicked.connect(self._export)
        self.export.setEnabled(False)
        footer.addWidget(self.run_id, 1)
        footer.addWidget(self.mode)
        self.mode.show()
        footer.addWidget(self.back_to_prompt)
        footer.addWidget(self.export)
        activity.addLayout(footer)
        self.activity_dialog = QDialog(self)
        self.activity_dialog.setWindowTitle("Project activity — Workshop")
        self.activity_dialog.resize(820, 680)
        self.activity_dialog.setMinimumSize(600, 480)
        activity_layout = QVBoxLayout(self.activity_dialog)
        activity_layout.setContentsMargins(18, 14, 18, 14)
        activity_layout.addWidget(self.activity)
        self._welcome_bottom = QSpacerItem(
            0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding
        )
        self.task_layout.addItem(self._welcome_bottom)
        center.addWidget(self.surface, 1)
        center.addStretch()
        layout.addWidget(body, 1)
        menu = QMenu(self.activity_button)
        for index in range(self.tabs.count()):
            action = menu.addAction(self.tabs.tabText(index))
            action.triggered.connect(lambda checked=False, index=index: self._show_details(index))
        self.activity_button.setMenu(menu)
        self.tabs.currentChanged.connect(self._show_details)
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        # Center the empty prompt group; completed conversations keep it at the bottom.
        while self.task_layout.count():
            self.task_layout.takeAt(0)
        self.task_layout.addItem(self._welcome_top)
        self.task_layout.addWidget(self.hero)
        self.task_layout.addWidget(self.reply, 1)
        self.task_layout.addWidget(self.summary)
        self.task_layout.addWidget(self.question)
        self.task_layout.addWidget(self.composer)
        self.task_layout.addWidget(self.starters)
        self.task_layout.addItem(self._welcome_bottom)
        self.prompt.setPlainText(self.conversation.data.draft)
        if ref := self.conversation.data.draft_reference:
            from ..assets import MissingAsset

            try:
                self.reference.set_image((ref.filename, session.assets.read(ref)))
            except MissingAsset as error:
                self.conversation.error = str(error)
        self._mode_changed()
        self.update_environment(self._snapshot)
        self.tool_inspector = ToolInspector(self, training=training, environments=environments)
        # Listen for an outside agent again if the switch was left on.
        self.hosting.restore()
        if self.hosting.error:
            self._start_error = self.hosting.error
            self._controls()

    def set_primary_mode(self, primary):
        self._primary = primary
        self.surface.setMaximumWidth(760 if primary else 16777215)
        self.options_layout.setDirection(
            QBoxLayout.Direction.LeftToRight if primary else QBoxLayout.Direction.TopToBottom
        )
        self._presentation()

    def _show_details(self, index):
        self.tabs.setCurrentIndex(index)
        if not self.activity_dialog.isVisible():
            self.activity_dialog.show()
        self._presentation()

    def _back_to_prompt(self):
        self.activity_dialog.hide()
        alternatives = tuple(q for q in WELCOME_QUIPS if q != self.welcome_title.text())
        self.welcome_title.setText(SystemRandom().choice(alternatives))
        self._rotate_example()
        self._presentation()
        self.prompt.setFocus()

    def _use_starter(self, prompt):
        self.prompt.setPlainText(prompt)
        self.prompt.setFocus()

    def _show_thinking(self, on):
        self.preferences.save_show_thinking(on)
        self.reply.show_thinking = on
        self._presentation()

    def _presentation(self):
        language = self.mode.currentIndex() == 0
        has_conversation = bool(self.conversation.data.turns) or (
            self._record is not None and self._record.profile == "language"
        )
        landing = language and not has_conversation
        self.hero.setVisible(landing)
        self.starters.setVisible(landing)
        self.reply.setVisible(language and has_conversation)
        self.reply.show_turns(self.conversation.data.turns, self._record, split_assumptions)
        self.summary.setVisible(
            bool(self._start_error)
            or not self._snapshot.ready
            or not language
            or bool(self.conversation.error)
        )
        self.back_to_prompt.setEnabled(not self.working)
        self._fit_prompt()
        policy = QSizePolicy.Policy.Expanding if landing else QSizePolicy.Policy.Fixed
        for spacer in (self._welcome_top, self._welcome_bottom):
            spacer.changeSize(0, 0, QSizePolicy.Policy.Minimum, policy)
        self.task_layout.invalidate()

    def _configure_model(self):
        dialog = ModelConnectionDialog(
            self.runtime.connection or self.preferences.load(),
            self,
            preferences=self.preferences,
            hosting=self.hosting,
        )
        if dialog.exec():
            self.runtime.connection = dialog.connection
            self._mode_changed()
            if dialog.persistence_error:
                self._start_error = dialog.persistence_error
                self.summary.setText(dialog.persistence_error)
                self._presentation()

    def _mode_changed(self):
        self._start_error = ""
        language = self.mode.currentIndex() == 0
        self.prompt.setVisible(language)
        self.form.setRowVisible(self.target, not language)
        connection = self.runtime.connection or ModelConnection.from_environment()
        self.model_button.setText(
            connection.label
            if connection.hosts_agent
            else connection.model.rsplit("/", 1)[-1] or "Choose model"
        )
        self.model_button.setToolTip(f"Model setup · {connection.label}")
        self.run_button.setToolTip(
            f"Open {connection.label} with this message"
            if connection.hosts_agent
            else "Send message"
        )
        if hasattr(self, "run_button"):
            self._controls()

    def _fit_prompt(self):
        lines = max(1, self.prompt.document().lineCount())
        height = max(44, min(128, lines * self.prompt.fontMetrics().lineSpacing() + 12))
        if self.prompt.height() != height:
            self.prompt.setFixedHeight(height)

    def _clear_start_error(self):
        self._start_error = ""
        self._rotate_example()
        self._controls()

    def _rotate_example(self):
        if not self.prompt.toPlainText():
            self.prompt.setPlaceholderText(next(EXAMPLE_SEQUENCE))

    def _inspect_tools(self):
        self._refresh_tools()
        self.tool_inspector.show()
        self.tool_inspector.raise_()

    def _refresh_tools(self):
        entity_id = self.robot.currentData() or "world"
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

    @property
    def working(self):
        # A connected outside agent owns the scene like a running task does.
        return self.runtime.working or self.runtime.hosted or self.environment_panel.busy

    def _controls(self):
        working = self.working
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
        self.run_button.setVisible(not self.runtime.working)
        self.stop_button.setEnabled(self.runtime.working)
        self.stop_button.setVisible(self.runtime.working)
        self.robot.setEnabled(not working)
        self.target.setEnabled(not working)
        self.budget.setEnabled(not working)
        self.prompt.setEnabled(not working)
        self.reference.setEnabled(not working and language)
        self.mode.setEnabled(not working)
        # Model setup holds the hosting switch, so it stays reachable while an agent is
        # connected; only this app's own work locks it.
        self.model_button.setEnabled(not (self.runtime.working or self.environment_panel.busy))
        self.export.setEnabled(self._record is not None and not working)
        self.environment_panel.blocked = self.runtime.working or self._blocked
        if self._record is None:
            self.summary.setText(
                self._start_error
                if self._start_error
                else self._snapshot.error
                if self._snapshot.error
                else "Preparing the simulation… You can write your task while it loads."
                if self._snapshot.status == "initializing"
                else "Prepare the scene to start a task."
                if not self._snapshot.ready
                else "Pause the simulation to start a task."
                if self._snapshot.status != "paused"
                else "Select a robot for the reference check."
                if not language and not self.robot.count()
                else "Ready when you are."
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
                f"Previous episode · {status_text(self._record.status, self._record.outcome)}. "
                "Run again to check the current scene."
            )
            self.summary.setStyleSheet("")

        if self.conversation.error:
            self.summary.setText(self.conversation.error)
        self._presentation()

    def _start(self):
        connection = self.runtime.connection or ModelConnection.from_environment()
        try:
            reference = self.reference.store(self.runtime.environments.assets)
        except (OSError, ValueError) as error:
            self._start_error = str(error)
            self._controls()
            return
        if self.mode.currentIndex() == 0 and connection.hosts_agent:
            # The user's own command-line agent takes the message, in a terminal beside
            # the scene; its calls come back through the hosted run.
            try:
                self.runtime.conversation = self.conversation.context()
                self.hosting.launch(
                    connection.provider, self.prompt.toPlainText().strip(), reference=reference
                )
            except (OSError, RuntimeError, TimeoutError, ValueError) as error:
                self._start_error = str(error)
                self.summary.setText(str(error))
                return
            self.message_submitted.emit(self.prompt.toPlainText().strip())
            self.reference.set_image(None)
            self.conversation.data.draft_reference = None
            self.prompt.clear()
            self.conversation.save(draft="")
            self.refresh()
            return
        try:
            identity = dict(
                scene_id=self._snapshot.scene.id,
                scene_version=self._snapshot.scene.version,
                episode=self._snapshot.episode,
                entity_id=self.robot.currentData() or "world",
            )
            request = (
                LanguageRequest(
                    **identity,
                    prompt=self.prompt.toPlainText(),
                    reference=reference,
                    training_hours=self.preferences.training_hours(),
                    budget_usd=self.budget.value() or None,
                )
                if self.mode.currentIndex() == 0
                else RunRequest(**identity, target=self.target.value())
            )
            self.runtime.conversation = self.conversation.context()
            self.runtime.start(request)
            if isinstance(request, LanguageRequest):
                self.message_submitted.emit(request.prompt)
                self.reference.set_image(None)
                self.conversation.data.draft_reference = None
                self.prompt.clear()
                self.conversation.save(draft="")
            self.select_requested.emit(request.entity_id)
        except ValueError as error:
            self._start_error = str(error)
            self.summary.setText(str(error))
            return
        if self.mode.currentIndex() != 0:
            self._show_details(0)
        self.refresh()

    def _show_question(self, question):
        if question == self._asked:
            return
        self._asked = question
        self.question.setVisible(question is not None)
        while self.question_options.count():
            widget = self.question_options.takeAt(0).widget()
            if widget is not None:
                widget.deleteLater()
        if question is None:
            return
        self.question_text.setText(question.text)
        for option in question.options:
            button = QPushButton(option)
            button.setObjectName("questionOption")
            button.setToolTip(option)
            # Long answers never widen the panel; they start at the left edge.
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda checked=False, option=option: self._answer(option))
            self.question_options.addWidget(button)
        # Once the card has laid out its answers, give it a fresh layout item: the old one
        # keeps the height the card had when first shown, empty, which squashed its answers
        # to slivers under the conversation.
        QTimer.singleShot(0, self._refit_question)
        self.answer_text.clear()
        self.answer_text.setFocus()

    def _refit_question(self):
        index = self.task_layout.indexOf(self.question)
        if index >= 0:
            self.task_layout.removeWidget(self.question)
            self.task_layout.insertWidget(index, self.question)

    def _show_reply(self, record):
        self.reply.show_turns(self.conversation.data.turns, record, split_assumptions)

    def _answer(self, text):
        try:
            self.runtime.answer(text)
        except ValueError as error:
            self.summary.setText(str(error))
            return
        self.answer_text.clear()
        self.refresh()

    def refresh(self):
        working = self.working
        if working != self._working:
            self._working = working
            self.activity_changed.emit()
        record = self.runtime.snapshot()
        self._show_question(record.question if record is not None else None)
        # An outside agent moving on to a new request replaces its run within one call,
        # between two refreshes; the ended run's turn is kept all the same.
        for ended in self.runtime.ended():
            self._keep_turn(ended)
        if record is not None and record != self._record:
            self._record = record
            self._keep_turn(record)
            if not record.active and self.runtime.record_error:
                # Shown where a failed conversation save is shown.
                self.conversation.error = self.runtime.record_error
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
            hosted = self.runtime.hosted
            stage = (
                "Waiting for your answer"
                if record.question
                else next(
                    (s.title for s in record.stages if s.status == "running"),
                    "waiting for its next call" if hosted else "Choosing a tool…",
                )
            )
            budget = getattr(record.request, "budget_usd", None)
            spend = (
                f" · ${record.spent_usd:.2f}" + (f" of ${budget:.2f}" if budget else "")
                if budget or record.spent_usd
                else ""
            )
            self.summary.setText(
                (
                    f"{record.model} is connected · {completed} tools complete · {stage}"
                    if hosted
                    else f"{completed} tools complete · {stage}"
                    if record.active and record.profile == "language"
                    else f"{completed} / 5 · {stage}"
                    if record.active
                    else f"{status_text(record.status, record.outcome).capitalize()} · "
                    f"{record.message}"
                )
                + spend
            )
            # Colored by what was measured, never by the status alone: a run "completes"
            # whatever became of its task (F3).
            self.summary.setStyleSheet(
                "color: #edab9f"
                if record.status == "failed"
                or record.outcome == "movements_failed"
                or any(s.status == "failed" for s in record.stages)
                else "color: #e5b567"
                if record.outcome == "needs_review"
                else "color: #a8d5bc"
                if record.outcome == "accepted"
                else ""
            )
            self._show_reply(record)
            status = status_text(record.status, record.outcome)
            self.run_id.setText(f"RUN  {str(record.id)[:8]}  ·  {status.upper()}")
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

    def _keep_turn(self, record):
        """Save a finished language run's turn in the project conversation, once."""
        if (
            record.profile == "language"
            and not record.active
            and record.id not in self._saved_turns
        ):
            self.conversation.complete(record)
            self._saved_turns.add(record.id)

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
        # Disconnect an outside agent first, so its run ends before the runtime closes.
        self.hosting.stop(remember=False)
        self.runtime.close()
        record = self.runtime.snapshot()
        for ended in (*self.runtime.ended(), *((record,) if record else ())):
            self._keep_turn(ended)
        try:
            self.conversation.data.draft_reference = self.reference.store(
                self.runtime.environments.assets
            )
        except (OSError, ValueError) as error:
            self.conversation.error = str(error)
        self.conversation.save(draft=self.prompt.toPlainText())
        self.activity_dialog.close()
        self.environment_panel.close_service()
        self.training_panel.close_service()
