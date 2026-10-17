"""A photoreal still of the scene, rendered on demand by Cycles."""

import shutil
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

# Width and Cycles samples; the height follows the viewport's shape.
QUALITY = {"preview": (1280, 64), "final": (1920, 256)}


class PhotoDialog(QDialog):
    def __init__(self, service, render, parent=None):
        """`render(quality)` starts a photo of the scene as it is now."""
        super().__init__(parent)
        self.service, self._render = service, render
        self.job_id, self._started, self._shown = None, 0.0, None
        self.setWindowTitle("Photo — Workshop")
        self.resize(980, 640)
        layout = QVBoxLayout(self)
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setMinimumSize(640, 360)
        self.image.setAccessibleName("Rendered photo")
        layout.addWidget(self.image, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        buttons = QHBoxLayout()
        self.final_button = QPushButton("Render final quality")
        self.final_button.setToolTip("1920 pixels wide with 256 samples per pixel.")
        self.final_button.clicked.connect(lambda: self.start("final"))
        self.save_button = QPushButton("Save image…")
        self.save_button.clicked.connect(self._save)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        buttons.addWidget(self.final_button)
        buttons.addStretch()
        buttons.addWidget(self.save_button)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self._poll)

    def start(self, quality):
        try:
            job = self._render(quality)
        except ValueError as error:
            self.job_id = None
            self.status.setText(str(error))
            self._poll()
            return
        self.job_id, self._started, self._shown = job.id, time.monotonic(), None
        self.timer.start()
        self._poll()

    def _poll(self):
        job = self.service.get(self.job_id) if self.job_id else None
        active = bool(job and job.active)
        self.progress.setVisible(active)
        self.final_button.setEnabled(not active)
        self.save_button.setEnabled(bool(job and job.status == "ready"))
        if job is None:
            self.timer.stop()
            return
        if active:
            seconds = time.monotonic() - self._started
            self.status.setText(f"Rendering with Cycles in isolated Blender… {seconds:.0f} s")
            return
        self.timer.stop()
        self.status.setText(job.message)
        if job.status == "ready" and self._shown != job.id:
            self._shown = job.id
            self._pixmap = QPixmap(str(self.service.image(job.id)))
            self._fit()

    def _fit(self):
        if getattr(self, "_pixmap", None) is not None and not self._pixmap.isNull():
            self.image.setPixmap(
                self._pixmap.scaled(
                    self.image.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save photo", str(Path.home() / "workshop-photo.png"), "PNG images (*.png)"
        )
        if path:
            shutil.copyfile(self.service.image(self.job_id), path)
            self.status.setText(f"Saved {Path(path).name}.")

    def done(self, result):
        if self.job_id and self.service.get(self.job_id).active:
            self.service.cancel()
        self.timer.stop()
        super().done(result)
