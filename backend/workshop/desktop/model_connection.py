"""Native local model setup, applied for this application's lifetime."""

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

from ..agents.provider import ModelConnection


class ModelConnectionDialog(QDialog):
    def __init__(self, connection, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Model connection — Workshop")
        self.setMinimumWidth(460)
        self.connection = connection
        layout = QVBoxLayout(self)
        description = QLabel(
            "Connect a tool-capable model running in Ollama. "
            "Your task and environment observations are sent to this server."
        )
        description.setWordWrap(True)
        layout.addWidget(description)
        form = QFormLayout()
        self.model = QLineEdit(connection.model)
        self.model.setPlaceholderText("Model ID from your provider")
        self.endpoint = QLineEdit(connection.base_url)
        self.endpoint.setPlaceholderText("http://127.0.0.1:11434")
        form.addRow("Model", self.model)
        form.addRow("Ollama server", self.endpoint)
        layout.addLayout(form)
        note = QLabel(
            "Changes apply for this application session. For future launches, set "
            "WORKSHOP_AGENT_MODEL and WORKSHOP_AGENT_BASE_URL in .env. "
            "Start Ollama and pull the same model tag before running a task."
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

    def _accept(self):
        connection = ModelConnection(
            model=self.model.text().strip(),
            base_url=self.endpoint.text().strip() or "http://127.0.0.1:11434",
        )
        try:
            connection.validate()
        except ValueError as error:
            self.error.setText(str(error))
            return
        self.connection = connection
        self.accept()
