"""Native model setup with remembered choices and system-keyring credentials."""

import os

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

from ..agents.provider import ModelConnection
from .model_preferences import ModelPreferences


class ModelConnectionDialog(QDialog):
    def __init__(self, connection, parent=None, *, preferences=None):
        super().__init__(parent)
        self.setWindowTitle("Model connection — Workshop")
        self.setMinimumWidth(460)
        self.preferences = preferences if preferences is not None else ModelPreferences()
        self.connection = connection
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
