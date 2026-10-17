"""Project lifecycle: one editor and one simulation owner at a time."""

from pathlib import Path

from pydantic import ValidationError
from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtWidgets import QFileDialog, QMessageBox

from ..contracts import Command
from ..projects import Project, open_project
from ..runtime_install import default_device
from ..session import SimulationSession
from .recent import RecentProjects
from .welcome import NewProjectDialog, WelcomeWindow
from .window import WorkshopWindow


class DesktopWorkspace(QObject):
    def __init__(
        self, app, *, session_factory=SimulationSession, recent=None, remember_layout=True
    ):
        super().__init__(app)
        self.app = app
        self._session_factory = session_factory
        self._remember_layout = remember_layout
        self.editor: WorkshopWindow | None = None
        self._quitting = False
        self._retiring: SimulationSession | None = None
        self._pending: Project | None = None
        self._retirement = QTimer(self)
        self._retirement.setInterval(150)
        self._retirement.timeout.connect(self._finish_retirement)
        self.welcome = WelcomeWindow(recent if recent is not None else RecentProjects())
        self.welcome.new_requested.connect(self.new_project)
        self.welcome.open_requested.connect(self.browse_project)
        self.welcome.project_requested.connect(self.open_project)

    def show(self):
        self.welcome.refresh()
        self.welcome.show()

    def new_project(self):
        dialog = NewProjectDialog(self.welcome.default_location(), self.editor or self.welcome)
        if dialog.exec() == NewProjectDialog.DialogCode.Accepted:
            self.open_project(str(dialog.project.file))

    def browse_project(self):
        file, _ = QFileDialog.getOpenFileName(
            self.editor or self.welcome,
            "Open Workshop Project",
            str(self.welcome.default_location()),
            "Workshop projects (*.workshop)",
        )
        if file:
            self.open_project(file)

    def open_project(self, file: str):
        try:
            project = open_project(Path(file))
        except (OSError, ValueError) as error:
            self._error(error)
            return
        if self.editor is not None and self.editor.project.file == project.file:
            self.editor.raise_()
            self.editor.activateWindow()
            return
        if self.editor is not None and not self.editor.close():
            return
        if self._retiring is not None:
            self._pending = project
            return
        self._open(project)

    def _open(self, project: Project):
        session = self._session_factory(
            device=default_device(),
            scene=project.document.scene,
            assets=project.assets(),
        )
        try:
            editor = WorkshopWindow(
                session,
                project=project,
                remember_layout=self._remember_layout,
                recent=self.welcome.recent,
            )
        except Exception as error:
            session.close()
            self._error(error)
            return
        self.editor = editor
        editor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        editor.new_project_requested.connect(self.new_project)
        editor.open_project_requested.connect(self.browse_project)
        editor.project_requested.connect(self.open_project)
        editor.quit_requested.connect(self.quit)
        editor.project_closed.connect(lambda: self._editor_closed(session))
        editor.show()
        editor.bridge.submit(Command.PREPARE)
        self.welcome.recent.opened(project)
        editor.sidebar.refresh()
        self.welcome.search.clear()
        self.welcome.refresh()
        self.welcome.hide()

    def _editor_closed(self, session):
        self.editor = None
        if not session.closed:
            self._retiring = session
            self.welcome.set_closing(True)
            self._retirement.start()
        if not self._quitting:
            self.show()

    def _finish_retirement(self):
        if not self._retiring.closed:
            return
        self._retirement.stop()
        self._retiring = None
        self.welcome.set_closing(False)
        project, self._pending = self._pending, None
        if project is not None and not self._quitting:
            self._open(project)

    def _error(self, error):
        message = error.errors()[0]["msg"] if isinstance(error, ValidationError) else str(error)
        QMessageBox.critical(self.editor or self.welcome, "Could not open project", message)

    def quit(self):
        self._quitting = True
        if self.editor is not None and not self.editor.close():
            self._quitting = False
            return
        self.welcome.close()
        self.app.quit()

    def close(self):
        self._retirement.stop()
        if self.editor is not None:
            self.editor.agent.close_runtime()
            self.editor.bridge.close()
            self.editor.view.release()
        if self._retiring is not None:
            self._retiring.close()
