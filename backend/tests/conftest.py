"""Shared native application lifetime across desktop integration modules."""

import pytest


@pytest.fixture(scope="session")
def qt_app():
    from workshop.desktop.application import create_application

    return create_application([])


@pytest.fixture(autouse=True)
def text_only_models(monkeypatch):
    """Never probe real model APIs for image support from tests."""
    monkeypatch.setenv("WORKSHOP_AGENT_VISION", "0")


@pytest.fixture(autouse=True)
def isolated_model_preferences(monkeypatch, tmp_path):
    """Tests must never overwrite the user's model choice or OS API key."""
    from PySide6.QtCore import QSettings
    from workshop.desktop import model_preferences

    settings = QSettings(str(tmp_path / "models.ini"), QSettings.Format.IniFormat)
    secrets = {}
    monkeypatch.setattr(model_preferences.ModelPreferences, "_session_key", "")
    monkeypatch.setattr(model_preferences, "QSettings", lambda *args: settings)
    monkeypatch.setattr(model_preferences.keyring, "get_password", lambda s, a: secrets.get((s, a)))
    monkeypatch.setattr(
        model_preferences.keyring, "set_password", lambda s, a, v: secrets.__setitem__((s, a), v)
    )
