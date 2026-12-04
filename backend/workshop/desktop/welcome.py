"""New chat landing and explicit project creation dialog."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QStandardPaths, Qt, Signal
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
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
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from ..projects import Project
from .enter_sends import EnterSends
from .icons import icon
from .project_sidebar import ProjectSidebar
from .prompt_examples import RECORDING_EXAMPLE
from .recent import RecentProjects
from .reference_image import ReferenceButton


class NewProjectDialog(QDialog):
    def __init__(self, location: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New Project — Workshop")
        self.resize(550, 360)
        self.project: Project | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(18)
        title = QLabel("Create a project")
        title.setObjectName("dialogHeading")
        layout.addWidget(title)
        form = QFormLayout()
        form.setVerticalSpacing(14)
        self.name = QLineEdit("Untitled")
        self.name.setAccessibleName("Project name")
        self.name.selectAll()
        self.location = QLineEdit(str(location))
        self.location.setAccessibleName("Project location")
        location_row = QHBoxLayout()
        location_row.addWidget(self.location)
        browse = QPushButton(icon("folder"), "Browse…")
        browse.clicked.connect(self._browse)
        location_row.addWidget(browse)
        self.template = QComboBox()
        self.template.setAccessibleName("Starting scene")
        self.template.addItem("Physics playground", "playground")
        self.template.addItem("Empty scene", "empty")
        self.template.addItem("Go2 agent workflow", "go2_check")
        self.template.setCurrentIndex(2)
        form.addRow("Name", self.name)
        form.addRow("Location", location_row)
        form.addRow("Starting scene", self.template)
        layout.addLayout(form)
        self.destination = QLabel()
        self.destination.setObjectName("muted")
        self.destination.setWordWrap(True)
        self.destination.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.destination)
        self.error = QLabel()
        self.error.setObjectName("errorMessage")
        self.error.setWordWrap(True)
        self.error.hide()
        layout.addWidget(self.error)
        layout.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setIcon(QIcon())
        self.create_button = buttons.addButton(
            "Create Project", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.create_button.setObjectName("primaryButton")
        self.create_button.setDefault(True)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self._create)
        layout.addWidget(buttons)
        self.name.textChanged.connect(self._destination)
        self.location.textChanged.connect(self._destination)
        self._destination()

    def _destination(self):
        self.error.hide()
        self.destination.setText(
            str(Path(self.location.text()).expanduser() / self.name.text().strip())
        )
        self.create_button.setEnabled(
            bool(self.name.text().strip() and self.location.text().strip())
        )

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Project location", self.location.text())
        if folder:
            self.location.setText(folder)

    def _create(self):
        from ..projects import create_project

        try:
            self.project = create_project(
                Path(self.location.text()), self.name.text(), self.template.currentData()
            )
        except (OSError, ValueError) as exception:
            self.error.setText(
                "That folder already exists. Choose another name or location."
                if isinstance(exception, FileExistsError)
                else str(exception)
            )
            self.error.show()
            return
        self.accept()


class WelcomeWindow(QWidget):
    new_requested = Signal()
    open_requested = Signal()
    project_requested = Signal(str)

    submitted = Signal(str)

    def __init__(self, recent: RecentProjects):
        super().__init__()
        self.recent = recent
        self.setWindowTitle("New chat — Workshop")
        self.setWindowIcon(icon("viewport"))
        self.resize(1120, 720)
        self.setMinimumSize(720, 480)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.sidebar = ProjectSidebar(recent)
        self.sidebar.new_requested.connect(self.reset_draft)
        self.sidebar.open_requested.connect(self.open_requested)
        self.sidebar.project_requested.connect(self.project_requested)
        layout.addWidget(self.sidebar)

        body = QWidget()
        body.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(body, 1)
        outer = QHBoxLayout(body)
        outer.setContentsMargins(32, 24, 32, 24)
        column = QWidget()
        column.setMaximumWidth(720)
        outer.addWidget(column)
        center = QVBoxLayout(column)
        center.setContentsMargins(0, 0, 0, 0)
        center.addStretch()
        title = QLabel("What would you like to build?")
        title.setObjectName("agentWelcomeTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        center.addWidget(title)
        center.addSpacing(12)
        composer = QFrame()
        composer.setObjectName("agentComposer")
        composer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        compose = QVBoxLayout(composer)
        self.prompt = QPlainTextEdit()
        self.prompt.setAccessibleName("New chat message")
        self.prompt.setObjectName("taskPrompt")
        self.prompt.setPlaceholderText(
            "Describe a scene, a robot task, or what you want to record…"
        )
        self.prompt.setFixedHeight(72)
        compose.addWidget(self.prompt)
        self.send = QPushButton(icon("send", "#ffffff"), "")
        self.send.setObjectName("sendButton")
        self.send.setFixedSize(32, 32)
        self.send.setAccessibleName("Send message")
        self.send.setToolTip("Send message (Enter; Shift+Enter for a new line)")
        self.send.clicked.connect(lambda: self.submitted.emit(self.prompt.toPlainText().strip()))
        EnterSends(self.prompt, self.send)
        options = QHBoxLayout()
        model = QPushButton("Model settings…")
        model.setObjectName("composerModel")
        model.clicked.connect(self._configure_model)
        options.addWidget(model)
        self.reference = ReferenceButton()
        options.addWidget(self.reference)
        options.addStretch()
        options.addWidget(self.send)
        compose.addLayout(options)
        center.addWidget(composer)
        self.record_example = QPushButton(icon("dataset"), "Record a demonstration")
        self.record_example.setObjectName("taskStarter")
        self.record_example.setToolTip(RECORDING_EXAMPLE)
        self.record_example.clicked.connect(self._record_example)
        center.addWidget(self.record_example, 0, Qt.AlignmentFlag.AlignLeft)
        center.addStretch()
        self._closing = False
        self.prompt.textChanged.connect(self._update_send)
        self._update_send()
        self.setFocusProxy(self.prompt)
        self.prompt.setFocus()
        for shortcut, callback in (
            ("Ctrl+Return", self.send.click),
            ("Ctrl+N", self.reset_draft),
            ("Ctrl+Shift+N", self.new_requested.emit),
            ("Ctrl+O", self.open_requested.emit),
            ("Ctrl+Q", self.close),
        ):
            action = QAction(self)
            action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(callback)
            self.addAction(action)
        menu = QMenu(self)
        menu.addAction("Create project…", self.new_requested.emit)
        self.sidebar.menu_button.setMenu(menu)
        self.sidebar.menu_button.show()

    def _record_example(self):
        self.prompt.setPlainText(RECORDING_EXAMPLE)
        self.prompt.selectAll()
        self.prompt.setFocus()

    def _configure_model(self):
        from .model_connection import ModelConnectionDialog
        from .model_preferences import ModelPreferences

        preferences = ModelPreferences()
        dialog = ModelConnectionDialog(preferences.load(), self, preferences=preferences)
        dialog.exec()
        dialog.deleteLater()

    def reset_draft(self):
        self.reference.set_image(None)
        self.prompt.clear()
        self.prompt.setFocus()

    def refresh(self):
        self.sidebar.refresh()

    def default_location(self) -> Path:
        documents = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation
        )
        return self.recent.location(str(Path(documents or Path.home()) / "Workshop"))

    def set_closing(self, closing: bool):
        self._closing = closing
        self._update_send()

    def _update_send(self):
        self.send.setEnabled(bool(self.prompt.toPlainText().strip()) and not self._closing)
