"""Provider configuration and native setup without live credentials."""

import os

import pytest
from workshop.agents.provider import ModelConnection


def test_provider_environment_and_validation(monkeypatch):
    monkeypatch.delenv("WORKSHOP_AGENT_PROVIDER", raising=False)
    monkeypatch.setenv("WORKSHOP_AGENT_MODEL", "local-test")
    assert ModelConnection.from_environment().provider == "ollama"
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
    dialog = ModelConnectionDialog(ModelConnection(model="local-test"))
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
        dialog._accept()
        assert dialog.result()
        assert dialog.connection.provider == "openrouter"
        assert dialog.connection.api_key == "test-secret"
    finally:
        dialog.close()
