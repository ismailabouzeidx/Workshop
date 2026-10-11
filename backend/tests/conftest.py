"""Shared native application lifetime across desktop integration modules."""

import pytest


@pytest.fixture(scope="session")
def qt_app():
    from workshop.desktop.application import create_application

    return create_application([])
