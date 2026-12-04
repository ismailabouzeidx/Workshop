"""Project lifecycle: one editor and one simulation owner at a time."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import ValidationError
from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtWidgets import QFileDialog, QMessageBox

if TYPE_CHECKING:
    from ..projects import Project
    from ..session import SimulationSession
    from .window import WorkshopWindow

from .recent import RecentProjects
from .welcome import NewProjectDialog, WelcomeWindow


class DesktopWorkspace(QObject):
    def __init__(self, app, *, session_factory=None, recent=None, remember_layout=True):
        super().__init__(app)
        self.app = app
        self._session_factory = session_factory
        self._remember_layout = remember_layout
        self.editor: WorkshopWindow | None = None
        self._quitting = False
        self._opened_editor = False
        self._retiring: SimulationSession | None = None
        self._pending: Project | None = None
        self._retirement = QTimer(self)
        self._retirement.setInterval(150)
        self._retirement.timeout.connect(self._finish_retirement)
        self.welcome = WelcomeWindow(recent if recent is not None else RecentProjects())
        self.welcome.submitted.connect(self.start_chat)
        self.welcome.sidebar.delete_requested.connect(self.delete_chat)
        self.welcome.new_requested.connect(self.new_project)
        self.welcome.open_requested.connect(self.browse_project)
        self.welcome.project_requested.connect(self.open_project)

    def show(self):
        self.welcome.refresh()
        self.welcome.show()
        self.welcome.prompt.setFocus()

    def bring_forward(self, file: str = ""):
        """Another launch asked for Workshop: show the window in use rather than a second
        editor, then the project it named, if any."""
        window = self.editor or self.welcome
        if window.isMinimized():
            window.showNormal()
        window.show()
        window.raise_()
        window.activateWindow()
        if file:
            self.open_project(file)

    def start_chat(self, message: str):
        from ..projects import create_project

        if not message or self.editor is not None or self._retiring is not None:
            return
        if len(message) > 4000:
            self._error(ValueError("Messages can contain up to 4000 characters."))
            return
        try:
            project = create_project(
                self.welcome.default_location(), f"Chat-{uuid4().hex[:12]}", "empty"
            )
        except (OSError, ValueError) as error:
            self._error(error)
            return
        self._open(project, message=message)

    def delete_chat(self, file: str):
        active = self.editor is not None and str(self.editor.project.file) == file
        if active and not self.editor.close():
            return
        try:
            (Path(file).parent / ".workshop" / "conversation.json").unlink(missing_ok=True)
        except OSError as error:
            self._error(error)
            return
        self.welcome.recent.remove(file)
        self.welcome.refresh()
        if self.editor:
            self.editor.sidebar.refresh()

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
        from ..projects import PROJECT_FILENAME, open_project

        path = Path(file).expanduser().resolve()
        if path.is_dir():
            path = path / PROJECT_FILENAME
        if self.editor and self.editor.project.file == path:
            self.editor.raise_()
            self.editor.activateWindow()
            return
        try:
            project = open_project(path)
        except (OSError, ValueError) as error:
            self._error(error)
            return
        if self.editor is not None and not self.editor.close():
            return
        if self._retiring is not None:
            self._pending = project
            return
        self._open(project)

    def _open(self, project: Project, *, message=""):
        from ..contracts import Command
        from ..runtime_install import default_device
        from ..session import SimulationSession
        from .window import WorkshopWindow

        factory = self._session_factory or SimulationSession
        session = factory(
            device=default_device(),
            scene=project.document.scene,
            assets=project.assets(),
        )
        # On switches, preparation can overlap construction of the destination editor.
        # On the first open, finish loading the UI modules before physics imports mjlab.
        preparation = session.submit(Command.PREPARE) if self._opened_editor else None
        try:
            editor = WorkshopWindow(
                session,
                project=project,
                remember_layout=self._remember_layout,
                recent=self.welcome.recent,
            )
        except Exception as error:
            session.close(wait=False)
            self._editor_closed(session)
            self._error(error)
            return
        self.editor = editor
        self._opened_editor = True
        self.welcome.recent.remember_location(project)
        editor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        editor.sidebar.delete_requested.connect(self.delete_chat)
        editor.new_project_requested.connect(self.new_project)
        editor.open_project_requested.connect(self.browse_project)
        editor.project_requested.connect(self.open_project)
        editor.quit_requested.connect(self.quit)
        editor.project_closed.connect(lambda: self._editor_closed(session))

        def list_chat(prompt):
            entry = self.welcome.recent.opened(project, title=" ".join(prompt.split())[:80])
            editor.sidebar.refresh()
            editor.set_chat_title(entry.file, entry.name)

        editor.agent.message_submitted.connect(list_chat)
        if message:
            list_chat(message)
            editor.agent.reference.set_image(self.welcome.reference.attachment)
            editor.agent.prompt.setPlainText(message)
            editor.agent.conversation.save(draft=message)

            def submit_first(busy):
                if busy:
                    return
                editor.bridge.busy_changed.disconnect(submit_first)
                if (
                    editor.agent.prompt.toPlainText() == message
                    and editor.agent.run_button.isEnabled()
                ):
                    editor.agent.run_button.click()

            editor.bridge.busy_changed.connect(submit_first)
        elif editor.agent.conversation.data.turns or any(
            entry.file == str(project.file) for entry in self.welcome.recent.entries()
        ):
            entry = self.welcome.recent.opened(project)
            editor.sidebar.refresh()
            editor.set_chat_title(entry.file, entry.name)
        editor.show()
        editor.bridge.submit(Command.PREPARE, pending=preparation)
        self.welcome.reset_draft()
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
