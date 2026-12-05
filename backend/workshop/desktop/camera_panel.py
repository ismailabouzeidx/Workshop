"""Native inspection of calibrated camera artifacts created through the harness."""

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QCheckBox, QLabel, QTextEdit, QVBoxLayout, QWidget


class CameraPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.summary = QLabel("Ask the agent to add a camera and capture its RGB-D observation.")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.boxes = QCheckBox("Bounding boxes")
        self.boxes.setEnabled(False)
        self.boxes.toggled.connect(self._select_image)
        layout.addWidget(self.boxes)
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.image, 1)
        self.metadata = QTextEdit()
        self.metadata.setReadOnly(True)
        layout.addWidget(self.metadata)
        self._pixmap = None
        self._rgb, self._boxed = QPixmap(), QPixmap()

    def show_capture(self, result):
        path = Path(result["rgb_path"])
        if path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError("Camera image exceeds the supported viewing size.")
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            raise ValueError("Camera image could not be decoded.")
        m = result["metadata"]
        self._rgb = pixmap
        self._boxed = QPixmap(m["bbox_preview_path"]) if m.get("bbox_preview_path") else QPixmap()
        self.boxes.setEnabled(not self._boxed.isNull())
        box_count = sum("bbox" in obj for obj in m.get("visible", ()))
        self.summary.setText(
            f"{m['camera_id']} · Step {m['step']} · {m['time']:.3f} s · "
            f"{m['width']} × {m['height']}" + (f" · {box_count} boxes" if box_count else "")
        )
        self.metadata.setPlainText(json.dumps(result, indent=2))
        self._select_image()

    def _select_image(self):
        self._pixmap = (
            self._boxed if self.boxes.isChecked() and not self._boxed.isNull() else self._rgb
        )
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
