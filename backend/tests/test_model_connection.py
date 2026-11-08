"""Provider configuration and native setup without live credentials."""

import os

import pytest
from workshop.agents.provider import ModelConnection


def test_provider_environment_and_validation(monkeypatch):
    monkeypatch.delenv("WORKSHOP_AGENT_PROVIDER", raising=False)
    monkeypatch.setenv("WORKSHOP_AGENT_MODEL", "local-test")
    assert ModelConnection.from_environment().provider == "openrouter"
    monkeypatch.setenv("WORKSHOP_AGENT_PROVIDER", "openrouter")
    monkeypatch.setenv("WORKSHOP_AGENT_MODEL", "test/model")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        ModelConnection.from_environment().validate()
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-secret")
    connection = ModelConnection.from_environment()
    connection.validate()
    assert connection.model == "test/model" and connection.api_key == "test-secret"
    assert "test-secret" not in repr(connection)
    with pytest.raises(ValueError, match="provider"):
        ModelConnection(model="test", provider="unknown").validate()


@pytest.mark.skipif(os.getenv("WORKSHOP_TEST_DESKTOP") != "1", reason="Native Qt check")
def test_native_provider_switch_and_key_validation(qt_app, monkeypatch):
    from PySide6.QtWidgets import QLineEdit
    from workshop.desktop.model_connection import ModelConnectionDialog

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    dialog = ModelConnectionDialog(ModelConnection(model="local-test", provider="ollama"))
    try:
        dialog.show()
        qt_app.processEvents()
        dialog.provider.setCurrentIndex(1)
        assert not dialog.endpoint.isVisible() and dialog.api_key.isVisible()
        assert dialog.api_key.echoMode() == QLineEdit.EchoMode.Password
        assert not dialog.model.text()
        dialog.model.setText("test/model")
        dialog._accept()
        assert not dialog.result() and "API key" in dialog.error.text()
        dialog.api_key.setText("test-secret")
        dialog.provider.setCurrentIndex(0)
        assert dialog.model.text() == "local-test" and dialog.endpoint.isVisible()
        dialog.provider.setCurrentIndex(1)
        assert dialog.model.text() == "test/model"
        assert dialog.budget.value() == 3
        dialog.budget.setValue(6)
        dialog._accept()
        assert dialog.result()
        assert dialog.connection.provider == "openrouter"
        assert dialog.connection.api_key == "test-secret"
        assert dialog.preferences.training_hours() == 6
    finally:
        dialog.close()


def test_claude_requests_cache_the_transcript(monkeypatch):
    import langchain_openrouter

    captured = []
    monkeypatch.setattr(langchain_openrouter, "ChatOpenRouter", lambda **kw: captured.append(kw))
    for model in ("anthropic/claude-opus-5.5", "deepseek/deepseek-v4.1-flash-1017"):
        ModelConnection(model=model, provider="openrouter", api_key="test-secret").build()
    claude, deepseek = captured
    assert claude["model_kwargs"] == {"cache_control": {"type": "ephemeral", "ttl": "1h"}}
    assert deepseek["model_kwargs"] == {}


def test_remembers_provider_and_secret_separately_across_launches(tmp_path):
    from PySide6.QtCore import QSettings
    from workshop.desktop.model_preferences import ModelPreferences

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    preferences = ModelPreferences(settings)
    connection = ModelConnection(model="test/model", api_key="test-secret")
    assert not preferences.save(connection)
    ModelPreferences._session_key = ""  # Simulate another process; read the credential store.
    restored = ModelPreferences(settings).load()
    assert restored == connection
    settings.sync()
    assert "test-secret" not in (tmp_path / "settings.ini").read_text()


def test_remembers_the_training_budget_for_each_request(tmp_path):
    from PySide6.QtCore import QSettings
    from workshop.desktop.model_preferences import ModelPreferences

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    preferences = ModelPreferences(settings)
    assert preferences.training_hours() == 3
    preferences.save_training_hours(5.5)
    assert ModelPreferences(settings).training_hours() == 5.5
    assert preferences.budget_usd() == 0.0
    preferences.save_budget_usd(2.5)
    assert ModelPreferences(settings).budget_usd() == 2.5
    settings.setValue("agent/budget_usd", -3)
    assert preferences.budget_usd() == 0.0
    # A value the request would refuse falls back to the default.
    for broken in ("lots", 0, 100):
        settings.setValue("agent/training_hours", broken)
        assert preferences.training_hours() == 3


def test_locked_credential_store_keeps_connection_session_only(monkeypatch, tmp_path):
    from keyring.errors import KeyringError
    from PySide6.QtCore import QSettings
    from workshop.desktop import model_preferences

    def locked(*args):
        raise KeyringError("locked")

    monkeypatch.setattr(model_preferences.keyring, "set_password", locked)
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    preferences = model_preferences.ModelPreferences(settings)
    assert "session" in preferences.save(ModelConnection(model="test/model", api_key="key"))
    settings.sync()
    assert "api_key" not in (tmp_path / "settings.ini").read_text()
    assert model_preferences.ModelPreferences(settings).load().api_key == "key"
