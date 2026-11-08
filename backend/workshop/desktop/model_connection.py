"""Native model setup with remembered choices and system-keyring credentials."""

import os

from PySide6.QtCore import QSignalBlocker, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from ..agents.provider import ModelConnection
from .model_preferences import ModelPreferences


class ModelConnectionDialog(QDialog):
    def __init__(self, connection, parent=None, *, preferences=None, hosting=None):
        super().__init__(parent)
        self.setWindowTitle("Model connection — Workshop")
        self.setMinimumWidth(520)
        self.preferences = preferences if preferences is not None else ModelPreferences()
        self.connection = connection
        # The editor's switch for serving its tools to an outside agent; None headless.
        self.hosting = hosting
        self._drafts = {connection.provider: (connection.model, connection.base_url)}
        self._provider = connection.provider
        layout = QVBoxLayout(self)
        self.description = QLabel()
        self.description.setWordWrap(True)
        layout.addWidget(self.description)
        self.form = QFormLayout()
        self.provider = QComboBox()
        self.provider.addItem("Ollama", "ollama")
        self.provider.addItem("OpenRouter", "openrouter")
        self.provider.setCurrentIndex(max(0, self.provider.findData(connection.provider)))
        self.model = QLineEdit(connection.model)
        self.endpoint = QLineEdit(connection.base_url)
        self.api_key = QLineEdit(connection.api_key or os.getenv("OPENROUTER_API_KEY", ""))
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key.setPlaceholderText("OpenRouter API key")
        self.budget = QDoubleSpinBox()
        self.budget.setRange(0.25, 48)
        self.budget.setSingleStep(0.5)
        self.budget.setSuffix(" h")
        self.budget.setValue(self.preferences.training_hours())
        self.budget.setToolTip(
            "GPU time one request may spend training and retrying until its task passes."
        )
        self.form.addRow("Provider", self.provider)
        self.form.addRow("Model", self.model)
        self.form.addRow("Ollama server", self.endpoint)
        self.form.addRow("API key", self.api_key)
        self.form.addRow("Training budget", self.budget)
        layout.addLayout(self.form)
        note = QLabel(
            "Your model choice is remembered on this computer. API keys are kept in "
            "the system credential store and are never saved to projects. "
            "OPENROUTER_API_KEY in .env also works."
        )
        note.setWordWrap(True)
        note.setObjectName("muted")
        layout.addWidget(note)
        self._hosting_controls(layout)
        self.error = QLabel()
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.provider.currentIndexChanged.connect(self._provider_changed)
        self._update_fields()

    def _hosting_controls(self, layout):
        """The switch that serves this project's tools to an outside agent, the line that
        registers the editor in Claude Code, and who is connected. The switch acts at once;
        OK and Cancel are for the model fields."""
        self.share = QCheckBox("Let another agent drive this project over MCP")
        self.share.setAccessibleName("Host the MCP server")
        self.share.setToolTip(
            "Serve this project's agent tools to an outside agent such as Claude Code, over "
            "HTTP on this computer only (127.0.0.1)."
        )
        layout.addWidget(self.share)
        row = QHBoxLayout()
        self.command = QLineEdit()
        self.command.setReadOnly(True)
        self.command.setAccessibleName("Claude Code registration command")
        row.addWidget(self.command, 1)
        self.copy = QPushButton("Copy")
        self.copy.setToolTip("Copy the command to the clipboard")
        self.copy.clicked.connect(self._copy_command)
        row.addWidget(self.copy)
        layout.addLayout(row)
        self.share_status = QLabel()
        self.share_status.setWordWrap(True)
        self.share_status.setObjectName("muted")
        layout.addWidget(self.share_status)
        self._copied = QTimer(self)
        self._copied.setSingleShot(True)
        self._copied.setInterval(1500)
        self._copied.timeout.connect(lambda: self.copy.setText("Copy"))
        self._share_timer = QTimer(self)
        self._share_timer.setInterval(500)
        self._share_timer.timeout.connect(self._refresh_share)
        if self.hosting is None:
            for widget in (self.share, self.command, self.copy, self.share_status):
                widget.hide()
            return
        self.share.setChecked(self.hosting.enabled)
        self.share.toggled.connect(self._share_toggled)
        self._refresh_share()
        self._share_timer.start()

    def _share_toggled(self, checked):
        if checked:
            try:
                self.hosting.start()
            except (OSError, RuntimeError, TimeoutError) as error:
                self.error.setText(str(error))
                with QSignalBlocker(self.share):
                    self.share.setChecked(False)
        else:
            self.hosting.stop()
        self._refresh_share()

    def _refresh_share(self):
        enabled = self.hosting.enabled
        self.command.setText(self.hosting.command)
        self.command.setVisible(enabled)
        self.copy.setVisible(enabled)
        client = self.hosting.client
        self.share_status.setText(
            f"{client} is connected and driving the scene; the Agent panel shows its calls "
            "and your prompt waits. Turn the switch off to disconnect it."
            if client
            else "Listening on 127.0.0.1 only; other hosts and origins are refused. Register "
            "the line in Claude Code once: the port is remembered. One agent connects at a "
            "time, with the same tools and checks as this app's own agent."
            if enabled
            else "Off. Only this app's own agent drives the project."
        )

    def _copy_command(self):
        QApplication.clipboard().setText(self.hosting.command)
        self.copy.setText("Copied")
        self._copied.start()

    def done(self, result):
        self._share_timer.stop()
        super().done(result)

    def _provider_changed(self):
        self._drafts[self._provider] = (self.model.text(), self.endpoint.text())
        self._provider = self.provider.currentData()
        model, endpoint = self._drafts.get(self._provider, ("", "http://127.0.0.1:11434"))
        self.model.setText(model)
        self.endpoint.setText(endpoint)
        self.error.clear()
        self._update_fields()

    def _update_fields(self):
        remote = self.provider.currentData() == "openrouter"
        self.form.setRowVisible(self.endpoint, not remote)
        self.form.setRowVisible(self.api_key, remote)
        self.model.setPlaceholderText("provider/model-id" if remote else "Ollama model tag")
        self.description.setText(
            "Connect a tool-capable OpenRouter model. Tasks and environment observations, "
            "including rendered environment previews when the model accepts images, are "
            "sent to OpenRouter and the model provider. API usage is billed by OpenRouter."
            if remote
            else "Connect a tool-capable model running in Ollama. "
            "Tasks and environment observations, including rendered environment previews "
            "when the model accepts images, are sent to this server."
        )

    def _accept(self):
        connection = ModelConnection(
            model=self.model.text().strip(),
            base_url=self.endpoint.text().strip() or "http://127.0.0.1:11434",
            provider=self.provider.currentData(),
            api_key=self.api_key.text().strip(),
        )
        try:
            connection.validate()
        except ValueError as error:
            self.error.setText(str(error))
            return
        self.persistence_error = self.preferences.save(connection)
        self.preferences.save_training_hours(self.budget.value())
        self.connection = connection
        self.accept()
