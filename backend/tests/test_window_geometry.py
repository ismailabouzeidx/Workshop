"""The editor reopens where it was left, but never stuck in fullscreen."""

import pytest

pytest.importorskip("PySide6", reason="the editor window needs Qt")


def test_a_window_closed_in_fullscreen_reopens_as_a_normal_window(qt_app):
    from PySide6.QtCore import QRect, Qt
    from PySide6.QtWidgets import QWidget
    from workshop.desktop.window import restore_geometry

    closed = QWidget()
    closed.setGeometry(QRect(66, 105, 1240, 1010))
    closed.setWindowState(Qt.WindowState.WindowFullScreen)
    saved = closed.saveGeometry()
    reopened = QWidget()
    reopened.restoreGeometry(saved)
    assert reopened.isFullScreen()  # What Qt alone brings back.
    again = QWidget()
    restore_geometry(again, saved)
    assert not again.isFullScreen()
