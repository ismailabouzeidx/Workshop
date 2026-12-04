"""Enter sends a composer's message and Shift+Enter breaks the line, as in chat apps."""

import pytest

pytest.importorskip("PySide6", reason="the composers need Qt")


def test_enter_sends_and_shift_enter_breaks_the_line(qt_app):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QTextCursor
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPlainTextEdit, QPushButton
    from workshop.desktop.enter_sends import EnterSends

    editor, button, sent = QPlainTextEdit(), QPushButton(), []
    button.clicked.connect(lambda: sent.append(editor.toPlainText()))
    EnterSends(editor, button)
    editor.setPlainText("spawn a panda")
    editor.moveCursor(QTextCursor.MoveOperation.End)
    QTest.keyClick(editor, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    assert editor.toPlainText() == "spawn a panda\n" and sent == []
    QTest.keyClick(editor, Qt.Key.Key_Return)
    QTest.keyClick(editor, Qt.Key.Key_Enter, Qt.KeyboardModifier.KeypadModifier)
    assert sent == ["spawn a panda\n"] * 2
    button.setEnabled(False)  # A run is working: Enter neither sends nor breaks the line.
    QTest.keyClick(editor, Qt.Key.Key_Return)
    assert len(sent) == 2 and editor.toPlainText() == "spawn a panda\n"
