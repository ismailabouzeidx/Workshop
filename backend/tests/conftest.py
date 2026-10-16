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
