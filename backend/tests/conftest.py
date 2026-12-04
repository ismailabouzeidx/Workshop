"""Shared native application lifetime across desktop integration modules."""

import pytest


@pytest.fixture(autouse=True)
def isolated_installed_packages(monkeypatch, tmp_path):
    """Use test-owned folders for installed robots and OpenUSD packages."""
    monkeypatch.setenv("WORKSHOP_ROBOT_CACHE", str(tmp_path / "robots"))
    monkeypatch.setenv("WORKSHOP_SIMREADY_ROOT", str(tmp_path / "simready"))


@pytest.fixture(scope="session")
def qt_app():
    pytest.importorskip("PySide6", reason="desktop tests need Qt")
    from workshop.desktop.application import create_application

    return create_application([])


@pytest.fixture(autouse=True)
def text_only_models(monkeypatch):
    """Never probe real model APIs for image support from tests."""
    monkeypatch.setenv("WORKSHOP_AGENT_VISION", "0")


@pytest.fixture(autouse=True)
def unlisted_prices(monkeypatch):
    """Never read real price listings from tests; a test sets runtime.prices itself."""
    from workshop.agents.provider import ModelConnection

    monkeypatch.setattr(ModelConnection, "prices", lambda self: None)


@pytest.fixture(autouse=True)
def isolated_model_preferences(monkeypatch, tmp_path):
    """Tests must never overwrite the user's model choice or OS API key."""
    try:
        from PySide6.QtCore import QSettings
    except ImportError:
        return  # Without Qt the preferences cannot load, so there is nothing to isolate.
    from workshop.desktop import model_preferences

    settings = QSettings(str(tmp_path / "models.ini"), QSettings.Format.IniFormat)
    secrets = {}
    monkeypatch.setattr(model_preferences.ModelPreferences, "_session_key", "")
    monkeypatch.setattr(model_preferences, "QSettings", lambda *args: settings)
    monkeypatch.setattr(model_preferences.keyring, "get_password", lambda s, a: secrets.get((s, a)))
    monkeypatch.setattr(
        model_preferences.keyring, "set_password", lambda s, a, v: secrets.__setitem__((s, a), v)
    )


@pytest.fixture
def installed_go1():
    """A real source MJCF fixture, installed without any network or SDK clone."""
    import hashlib
    import shutil

    from workshop.robot_library import InstalledRobot, asset_id, library_root, revision
    from workshop.robots import ASSET_ROOT

    identifier = asset_id("go1_mj_description")
    folder = library_root() / "installed" / identifier
    folder.parent.mkdir(parents=True)
    shutil.copytree(ASSET_ROOT / "unitree_go1", folder)
    record = InstalledRobot(
        asset_id=identifier,
        description_id="go1_mj_description",
        name="Fixture Go1",
        commit=revision(),
        mjcf="go1.xml",
        license="BSD-3-Clause",
        files={
            str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob("*")
            if p.is_file()
        },
    )
    (folder / "robot.json").write_text(record.model_dump_json())
    return record
