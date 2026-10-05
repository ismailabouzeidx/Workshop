"""Native playback controls kept above the viewport as it resizes."""

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QToolButton


class ViewportTransport(QFrame):
    def __init__(self, view, actions):
        super().__init__(view)
        self.setObjectName("viewportTransport")
        self.setAccessibleName("Simulation playback")
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 6, 6, 6)
        row.setSpacing(4)
        for key in ("play", "step", "reset"):
            button = QToolButton(self)
            button.setDefaultAction(actions[key])
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setIconSize(QSize(16, 16))
            if key == "play":
                button.setObjectName("playButton")
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            row.addWidget(button)
        view.installEventFilter(self)
        self.installEventFilter(self)
        self._place()

    def _place(self):
        self.adjustSize()
        self.move((self.parentWidget().width() - self.width()) // 2, 16)
        self.raise_()

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.Show, QEvent.Type.LayoutRequest) or (
            watched is self.parentWidget() and event.type() == QEvent.Type.Resize
        ):
            self._place()
        return super().eventFilter(watched, event)
