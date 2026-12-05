"""Enter sends a composer's message and Shift+Enter breaks the line, as in chat apps."""

from PySide6.QtCore import QEvent, QObject, Qt

PLAIN = (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier)


class EnterSends(QObject):
    """Installed on a message box: plain Enter presses `button`, which does nothing while it
    is disabled (a run is working, or there is nothing to send); Shift+Enter inserts a line
    break, and Ctrl+Enter is left to the button's own shortcut."""

    def __init__(self, editor, button):
        super().__init__(editor)
        self._button = button
        editor.installEventFilter(self)

    def eventFilter(self, watched, event):
        if (
            event.type() == QEvent.Type.KeyPress
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and event.modifiers() in PLAIN
        ):
            if self._button.isEnabled():
                self._button.click()
            return True
        return super().eventFilter(watched, event)
