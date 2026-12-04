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
    pytest.importorskip("PySide6", reason="preferences are Qt settings")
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
    pytest.importorskip("PySide6", reason="preferences are Qt settings")
    from PySide6.QtCore import QSettings
    from workshop.desktop import model_preferences
    from workshop.desktop.model_preferences import ModelPreferences

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    preferences = ModelPreferences(settings)
    assert preferences.training_hours() == 3
    preferences.save_training_hours(5.5)
    assert ModelPreferences(settings).training_hours() == 5.5
    # A new install caps model spend; only the person can choose no limit.
    assert preferences.budget_usd() == model_preferences.BUDGET_USD == 2.0
    preferences.save_budget_usd(2.5)
    assert ModelPreferences(settings).budget_usd() == 2.5
    preferences.save_budget_usd(0)
    assert ModelPreferences(settings).budget_usd() == 0
    for broken in (-3, "lots", 5000):
        settings.setValue("agent/budget_usd", broken)
        assert preferences.budget_usd() == 2.0
    # A value the request would refuse falls back to the default.
    for broken in ("lots", 0, 100):
        settings.setValue("agent/training_hours", broken)
        assert preferences.training_hours() == 3


def test_locked_credential_store_keeps_connection_session_only(monkeypatch, tmp_path):
    pytest.importorskip("PySide6", reason="preferences are Qt settings")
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


@pytest.mark.skipif(os.getenv("WORKSHOP_TEST_DESKTOP") != "1", reason="Native Qt check")
def test_catalog_search_select_refresh_failure_and_saved_request(qt_app, tmp_path, monkeypatch):
    import json
    import time
    from urllib.parse import quote

    import langchain_openrouter
    from PySide6.QtCore import QSettings
    from workshop.desktop import model_catalog
    from workshop.desktop.model_connection import ModelConnectionDialog
    from workshop.desktop.model_preferences import ModelPreferences

    rows = [
        {
            "id": "maker/agent",
            "name": "Toolsmith",
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "supported_parameters": ["tools"],
        },
        {"id": "maker/embed", "architecture": {"output_modalities": ["embeddings"]}},
        {
            "id": "maker/chat",
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        },
    ]
    rows.append(rows[0].copy())

    def wait_for_catalog(dialog):
        until = time.monotonic() + 2
        while not dialog.refresh.isEnabled() and time.monotonic() < until:
            qt_app.processEvents()
        assert dialog.refresh.isEnabled()

    monkeypatch.setattr(
        model_catalog, "CATALOG", "data:application/json," + quote(json.dumps({"data": rows}))
    )
    settings_file = str(tmp_path / "picker.ini")
    preferences = ModelPreferences(QSettings(settings_file, QSettings.Format.IniFormat))
    setup = ModelConnectionDialog(ModelConnection(model="maker/chat"), preferences=preferences)
    try:

        def select(picker):
            wait_for_catalog(picker)
            items = {
                picker.models.topLevelItem(i).text(1): picker.models.topLevelItem(i)
                for i in range(picker.models.topLevelItemCount())
            }
            assert set(items) == {r["id"] for r in rows}
            assert [items[r].text(2) for r in ("maker/agent", "maker/chat", "maker/embed")] == [
                "Chat and tools",
                "Chat only",
                "No text chat",
            ]
            for query in ("toolsmith", "maker/agent"):
                picker.search.setText(query)
                assert [key for key, item in items.items() if not item.isHidden()] == [
                    "maker/agent"
                ]
            picker.models.setCurrentItem(items["maker/agent"])
            monkeypatch.setattr(model_catalog, "CATALOG", "file:///missing-workshop-catalog")
            picker.refresh.click()
            wait_for_catalog(picker)
            assert "Could not refresh" in picker.status.text()
            assert picker.choose.isEnabled() and items["maker/agent"].isSelected()
            picker.choose.click()
            return picker.result()

        monkeypatch.setattr(model_catalog.ModelCatalog, "exec", select)
        setup.browse.click()
        assert setup.model.text() == "maker/agent"
        setup.api_key.setText("test-secret")
        setup._accept()
        assert setup.result()
        ModelPreferences._session_key = ""
        saved = ModelPreferences(QSettings(settings_file, QSettings.Format.IniFormat)).load()
        captured = []
        monkeypatch.setattr(
            langchain_openrouter, "ChatOpenRouter", lambda **kw: captured.append(kw)
        )
        saved.build()
        assert captured[0]["model"] == "maker/agent"
    finally:
        setup.close()
