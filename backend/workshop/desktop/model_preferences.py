"""Remember model choices in Qt settings and secrets in the OS credential store."""

import keyring
from keyring.errors import KeyringError
from PySide6.QtCore import QSettings

from ..agents.provider import ModelConnection

SERVICE = "Workshop"
ACCOUNT = "openrouter-api-key"
TRAINING_HOURS = 3.0


class ModelPreferences:
    _session_key = ""

    def __init__(self, settings=None):
        self.settings = settings if settings is not None else QSettings("Workshop", "Workshop")
        self.error = ""

    def load(self):
        fallback = ModelConnection.from_environment()
        provider = self.settings.value("model/provider", fallback.provider)
        secret = type(self)._session_key or fallback.api_key
        try:
            secret = type(self)._session_key or keyring.get_password(SERVICE, ACCOUNT) or secret
        except (KeyringError, RuntimeError):
            self.error = (
                "System credential store unavailable. An entered key will last this session."
            )
        return ModelConnection(
            provider=provider,
            model=self.settings.value(f"model/{provider}/name", fallback.model),
            base_url=self.settings.value("model/ollama/endpoint", fallback.base_url),
            api_key=secret,
        )

    def save(self, connection):
        self.error = ""
        if connection.provider == "openrouter":
            type(self)._session_key = connection.api_key
            try:
                keyring.set_password(SERVICE, ACCOUNT, connection.api_key)
            except (KeyringError, RuntimeError):
                self.error = (
                    "Connected for this session. Unlock the system credential store "
                    "to remember the key."
                )
        self.settings.setValue("model/provider", connection.provider)
        self.settings.setValue(f"model/{connection.provider}/name", connection.model)
        self.settings.setValue("model/ollama/endpoint", connection.base_url)
        return self.error

    def training_hours(self):
        """GPU time one request may spend training and retrying until its task passes."""
        try:
            hours = float(self.settings.value("agent/training_hours", TRAINING_HOURS))
        except (TypeError, ValueError):
            return TRAINING_HOURS
        return hours if 0 < hours <= 48 else TRAINING_HOURS

    def save_training_hours(self, hours):
        self.settings.setValue("agent/training_hours", float(hours))

    def budget_usd(self):
        """Model spend one request may use, in dollars; 0 is no limit."""
        try:
            value = float(self.settings.value("agent/budget_usd", 0.0))
        except (TypeError, ValueError):
            return 0.0
        return value if 0 <= value <= 1000 else 0.0

    def save_budget_usd(self, value):
        self.settings.setValue("agent/budget_usd", float(value))
