"""Download the physics runtime: shown on the AppImage's first launch and from the menu."""

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from .. import runtime_install
from ..locations import data_root


def gigabytes(count):
    return f"{count / 1e9:.1f} GB"


class Progress(QObject):
    changed = Signal(int, int, str)
    finished = Signal(str)


class RuntimeDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Set up physics")
        self.setMinimumWidth(520)
        self._cancel = threading.Event()
        self._thread = None
        self.runtimes = {flavor: runtime_install.load(flavor) for flavor in runtime_install.FLAVORS}
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        title = QLabel("Set up physics")
        title.setObjectName("panelHeading")
        layout.addWidget(title)
        folder = str(data_root() / "runtime").replace(str(Path.home()), "~", 1)
        explanation = QLabel(
            "Workshop simulates robots with MuJoCo Warp and PyTorch. They are too large to "
            f"ship inside the app, so this one-time download installs them in {folder}."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        gpu = runtime_install.nvidia_gpu()
        if gpu is None:
            found = "No NVIDIA GPU was found, so physics will run on the CPU."
        elif gpu[1] < runtime_install.MIN_DRIVER:
            found = f"{gpu[0]} found, but its driver is too old for CUDA 12; update it to use it."
        else:
            found = f"{gpu[0]} found (driver supports CUDA {gpu[1] // 1000}.{gpu[1] % 1000 // 10})."
        self.found = QLabel(found)
        self.found.setWordWrap(True)
        layout.addWidget(self.found)
        self.choices = QButtonGroup(self)
        options = {
            "cuda": "GPU: fast physics, robot cameras and training",
            "cpu": "CPU only: slower physics, no robot cameras or training",
        }
        for flavor, text in options.items():
            runtime = self.runtimes[flavor]
            button = QRadioButton(
                f"{text}\n{gigabytes(runtime.download_bytes)} download, about "
                f"{gigabytes(runtime.disk_bytes)} on disk"
            )
            button.setProperty("flavor", flavor)
            self.choices.addButton(button)
            layout.addWidget(button)
            if flavor == "cuda" and runtime_install.recommended() != "cuda":
                button.setEnabled(False)
        recommended = runtime_install.recommended()
        next(b for b in self.choices.buttons() if b.property("flavor") == recommended).setChecked(
            True
        )
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.later = QPushButton("Not now")
        self.later.clicked.connect(self.reject)
        buttons.addWidget(self.later)
        self.start = QPushButton("Download and install")
        self.start.setObjectName("primaryButton")
        self.start.clicked.connect(self._start)
        buttons.addWidget(self.start)
        layout.addLayout(buttons)
        self._signals = Progress(self)
        self._signals.changed.connect(self._show_progress)
        self._signals.finished.connect(self._finished)

    @property
    def flavor(self):
        return self.choices.checkedButton().property("flavor")

    def _start(self):
        runtime = self.runtimes[self.flavor]
        self._cancel.clear()
        for button in self.choices.buttons():
            button.setEnabled(False)
        self.start.setEnabled(False)
        self.later.setText("Cancel")
        self.progress.setValue(0)
        self.progress.show()
        self.status.setText("Starting…")
        self.status.setStyleSheet("")

        def work():
            try:
                runtime_install.install(
                    runtime,
                    lambda done, total, phase: self._signals.changed.emit(
                        int(1000 * done / max(total, 1)), done // 1_000_000, phase
                    ),
                    self._cancel.is_set,
                )
            except runtime_install.Cancelled:
                self._signals.finished.emit("Cancelled. Downloaded files are kept for next time.")
            except Exception as error:  # Reported in the dialog; nothing is half-installed.
                self._signals.finished.emit(f"Setup failed: {error}")
            else:
                self._signals.finished.emit("")

        self._thread = threading.Thread(target=work, name="workshop-runtime", daemon=True)
        self._thread.start()

    def _show_progress(self, permille, megabytes, phase):
        self.progress.setValue(permille)
        total = self.runtimes[self.flavor].download_bytes / 1e6
        if phase == "Installing":
            self.status.setText("Installing…")
        else:
            self.status.setText(f"Downloading… {megabytes:,} of {total:,.0f} MB")

    def _finished(self, error):
        self._thread = None
        self.progress.setRange(0, 1000)
        if not error:
            runtime_install.activate()
            self.accept()
            return
        self.progress.hide()
        self.status.setText(error)
        self.status.setStyleSheet("color: #e49a8a")
        for button in self.choices.buttons():
            button.setEnabled(
                button.property("flavor") != "cuda" or runtime_install.recommended() == "cuda"
            )
        self.start.setText("Try again")
        self.start.setEnabled(True)
        self.later.setText("Not now")

    def reject(self):
        if self._thread is not None:
            self._cancel.set()
            self.status.setText("Cancelling…")
            return
        super().reject()
