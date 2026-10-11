"""Native inspection of calibrated camera artifacts created through the harness."""

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel, QTextEdit, QVBoxLayout, QWidget


class CameraPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.summary = QLabel("Ask the agent to add a camera and capture its RGB-D observation.")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.image, 1)
        self.metadata = QTextEdit()
        self.metadata.setReadOnly(True)
        layout.addWidget(self.metadata)
        self._pixmap = None

    def show_capture(self, result):
        path = Path(result["rgb_path"])
        if path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError("Camera image exceeds the supported viewing size.")
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            raise ValueError("Camera image could not be decoded.")
        self._pixmap = pixmap
        m = result["metadata"]
        self.summary.setText(
            f"{m['camera_id']} · Step {m['step']} · {m['time']:.3f} s · "
            f"{m['width']} × {m['height']}"
        )
        self.metadata.setPlainText(json.dumps(result, indent=2))
        self._scale()

    def _scale(self):
        if self._pixmap:
            self.image.setPixmap(
                self._pixmap.scaled(
                    self.image.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def resizeEvent(self, event):
        self._scale()
        super().resizeEvent(event)
