"""Nonblocking Qt client of the existing simulation command boundary."""

from concurrent.futures import Future

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from ..contracts import Command, Operation, SpawnRobot
from ..scene import Snapshot
from ..session import SimulationSession


class SessionBridge(QObject):
    snapshot_changed = Signal(object)
    busy_changed = Signal(bool)
    activity = Signal(str, bool)
    _completed = Signal(object, str, str)

    def __init__(self, session: SimulationSession, parent: QObject | None = None):
        super().__init__(parent)
        self.session = session
        self.busy = False
        self._closing = False
        self._revision = -1
        self._completed.connect(self._finish)
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()

    @Slot()
    def refresh(self) -> None:
        snapshot = self.session.snapshot()
        if snapshot.revision != self._revision:
            self._revision = snapshot.revision
            self.snapshot_changed.emit(snapshot)

    def submit(self, command: Operation) -> None:
        if self.busy or self._closing:
            return
        self.busy = True
        self.busy_changed.emit(True)
        future = self.session.submit(command)
        label = (
            command.value
            if isinstance(command, Command)
            else ("Spawn robot" if isinstance(command, SpawnRobot) else "Remove robot")
        )

        def completed(result: Future[Snapshot]) -> None:
            try:
                snapshot, error = result.result(), ""
            except Exception as exception:
                snapshot, error = None, str(exception)
            if not self._closing:
                self._completed.emit(snapshot, label, error)

        future.add_done_callback(completed)

    @Slot(object, str, str)
    def _finish(self, snapshot: Snapshot | None, command: str, error: str) -> None:
        if snapshot is not None:
            self.refresh()
        self.busy = False
        self.busy_changed.emit(False)
        self.activity.emit(error or f"{command.capitalize()} completed", bool(error))

    def close(self) -> None:
        self._closing = True
        self._timer.stop()
        self.session.close()
