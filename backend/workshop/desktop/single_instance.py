"""One editor per user: a later launch hands its request to the running editor and exits.

Two editors would each own a simulation, an MCP port and a window, often on the same
project. The first launch takes a lock and listens on a local socket only this user can
reach; a later launch finds the lock taken, tells the running editor which project it was
asked to open (or none), and quits, and the running editor comes forward. The lock is taken
before the editor's slow imports, so a second click while it is still starting finds it.
"""

from __future__ import annotations

import getpass
import time
from pathlib import Path

from PySide6.QtCore import QLockFile, QObject, QStandardPaths, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

# How long a later launch waits for an editor that holds the lock to answer. A starting
# editor listens moments after taking it; past this, the holder is stuck, and starting a
# second editor beats not starting at all.
PATIENCE_SECONDS = 10.0


def default_name() -> str:
    return f"workshop-{getpass.getuser()}"


def default_folder() -> Path:
    paths = QStandardPaths.StandardLocation
    return Path(
        QStandardPaths.writableLocation(paths.RuntimeLocation)
        or QStandardPaths.writableLocation(paths.TempLocation)
    )


class SingleInstance(QObject):
    """Claim the editor for this process, or hand a request to the process that has it."""

    # A later launch's request: a project file to open, or "" to come forward.
    requested = Signal(str)

    def __init__(self, name: str | None = None, folder: str | Path | None = None, parent=None):
        super().__init__(parent)
        self.name = name or default_name()
        # Kept for this process's life; a crashed holder's lock reads as stale.
        self._lock = QLockFile(str(Path(folder or default_folder()) / f"{self.name}.lock"))
        self._server: QLocalServer | None = None

    def claim(self, request: str = "", patience: float = PATIENCE_SECONDS) -> bool:
        """True when this process is the editor, now listening for later launches; False
        when the running editor took `request`."""
        deadline = time.monotonic() + patience
        while True:
            if self._lock.tryLock(0):
                self._listen()
                return True
            if self._hand_over(request):
                return False
            if time.monotonic() > deadline:
                return True
            time.sleep(0.1)

    def _listen(self) -> None:
        # The lock was free, so a socket left under this name belongs to a crashed editor.
        QLocalServer.removeServer(self.name)
        server = QLocalServer(self)
        server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        if server.listen(self.name):
            server.newConnection.connect(self._accept)
            self._server = server

    def _hand_over(self, request: str) -> bool:
        socket = QLocalSocket()
        socket.connectToServer(self.name)
        if not socket.waitForConnected(500):
            return False
        socket.write(request.encode("utf-8") + b"\n")
        written = socket.waitForBytesWritten(2000)
        socket.disconnectFromServer()
        return written

    def _accept(self) -> None:
        while self._server.hasPendingConnections():
            socket = self._server.nextPendingConnection()
            socket.readyRead.connect(lambda socket=socket: self._read(socket))
            socket.disconnected.connect(lambda socket=socket: self._finish(socket))
            self._read(socket)

    def _read(self, socket: QLocalSocket) -> None:
        while socket.canReadLine():
            self.requested.emit(socket.readLine().data().decode("utf-8", "replace").strip())

    def _finish(self, socket: QLocalSocket) -> None:
        self._read(socket)
        socket.deleteLater()
