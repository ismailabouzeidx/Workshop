"""Download Blender for scene generation, from the Environments tab."""

import threading

from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout

from .. import runtime_install
from ..external import blender_install
from .runtime_dialog import Progress


class BlenderDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Download Blender")
        self.setMinimumWidth(460)
        self._cancel = threading.Event()
        self._thread = None
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        text = QLabel(
            f"Workshop builds and imports scenes with Blender {blender_install.VERSION}. "
            f"This downloads it from blender.org ({blender_install.ARCHIVE.size / 1e6:.0f} MB), "
            "checks its SHA-256 and keeps it in Workshop's data folder. Generating scenes "
            "also needs Bubblewrap from your system's packages."
        )
        text.setWordWrap(True)
        layout.addWidget(text)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.later = QPushButton("Not now")
        self.later.clicked.connect(self.reject)
        buttons.addWidget(self.later)
        self.start = QPushButton("Download")
        self.start.setObjectName("primaryButton")
        self.start.clicked.connect(self._start)
        buttons.addWidget(self.start)
        layout.addLayout(buttons)
        self._signals = Progress(self)
        self._signals.changed.connect(self._show_progress)
        self._signals.finished.connect(self._finished)

    def _start(self):
        self._cancel.clear()
        self.start.setEnabled(False)
        self.later.setText("Cancel")
        self.progress.show()
        self.status.setStyleSheet("")

        def work():
            try:
                blender_install.install(
                    lambda done, total, phase: self._signals.changed.emit(
                        int(1000 * done / max(total, 1)), done // 1_000_000, phase
                    ),
                    self._cancel.is_set,
                )
            except runtime_install.Cancelled:
                self._signals.finished.emit("Cancelled. The partial download is kept.")
            except Exception as error:  # Shown in the dialog; nothing is half-installed.
                self._signals.finished.emit(f"Download failed: {error}")
            else:
                self._signals.finished.emit("")

        self._thread = threading.Thread(target=work, name="workshop-blender", daemon=True)
        self._thread.start()

    def _show_progress(self, permille, megabytes, phase):
        self.progress.setValue(permille)
        total = blender_install.ARCHIVE.size / 1e6
        self.status.setText(
            "Unpacking…" if phase == "Unpacking" else f"Downloading… {megabytes} of {total:.0f} MB"
        )

    def _finished(self, error):
        self._thread = None
        if not error:
            self.accept()
            return
        self.progress.hide()
        self.status.setText(error)
        self.status.setStyleSheet("color: #e49a8a")
        self.start.setText("Try again")
        self.start.setEnabled(True)
        self.later.setText("Not now")

    def reject(self):
        if self._thread is not None:
            self._cancel.set()
            self.status.setText("Cancelling…")
            return
        super().reject()
