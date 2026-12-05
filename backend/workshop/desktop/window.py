"""Agent and scene views sharing one native viewport and simulation owner."""

from pathlib import Path

from PySide6.QtCore import QSettings, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QAction, QCloseEvent, QImage, QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QSizePolicy,
    QSplitter,
    QTextEdit,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import runtime_install
from ..contracts import Command, RemoveRobot, SpawnRobot
from ..projects import Project, save_project
from ..robot_library import catalog_revision
from ..robots import robot_catalog
from ..scene import COPY, Snapshot
from ..session import SimulationSession
from .agent_panel import AgentPanel
from .bridge import SessionBridge
from .controls import ViewportTransport
from .icons import icon
from .panels import Outliner, Properties
from .project_sidebar import ProjectSidebar
from .recent import RecentProjects
from .scene_view import create_scene_view

NAVIGATION_HINT = "MMB orbit · Shift+MMB pan · Wheel zoom · F frame"
# Save Image… draws the view this many pixels wide, at the view's shape.
IMAGE_WIDTH = 1920


def restore_geometry(window, geometry) -> None:
    """Put the window back where it was, but never in fullscreen: saveGeometry keeps that
    state, and a window once closed in fullscreen would reopen every project covering the
    screen without its title bar. It returns at its normal size, maximized if it was."""
    window.restoreGeometry(geometry)
    window.setWindowState(window.windowState() & ~Qt.WindowState.WindowFullScreen)


class WorkshopWindow(QMainWindow):
    project_requested = Signal(str)
    project_closed = Signal()
    new_project_requested = Signal()
    open_project_requested = Signal()
    quit_requested = Signal()

    def __init__(
        self,
        session: SimulationSession,
        *,
        project: Project | None = None,
        remember_layout: bool = True,
        recent=None,
    ):
        super().__init__()
        self.setWindowTitle("Workshop — Scene")
        self.project = project
        self.recent = recent if recent is not None else RecentProjects()
        if project is not None:
            self.setWindowTitle(f"{project.name}[*] — Workshop")
            self.setWindowFilePath(str(project.file))
        self.setWindowIcon(icon("viewport", "#e28b3a"))
        self.resize(1440, 900)
        self.setMinimumSize(1100, 680)
        self._remember_layout = remember_layout
        self._viewport_error: str | None = None
        self._settings = QSettings("Workshop", "Workshop")
        self.workspace_mode = None
        self._workspace_sizes = {}
        self.snapshot = session.snapshot()
        self.selected_id = self._initial_selection()
        self.bridge = SessionBridge(session, self)
        self.view = create_scene_view(self.snapshot, session.assets)
        self.actions: dict[str, QAction] = {}
        self._collection_dialog = None
        self._create_actions()
        self._create_viewport()
        self._create_workspace()
        self._create_toolbar()
        self._create_status()
        self.outliner.selected.connect(self.select_entity)
        self.view.selected.connect(self.select_entity)
        self.view.render_failed.connect(self._render_error)
        self.view.key_pressed.connect(self._viewport_key)
        self.view.model_changed.connect(self._render_model_changed)
        self.bridge.snapshot_changed.connect(self._apply_snapshot)
        self.bridge.busy_changed.connect(lambda busy: self._update_controls())
        self.bridge.activity.connect(self._log)
        self.agent.activity_changed.connect(self._update_controls)
        self.agent.select_requested.connect(self.select_entity)
        self.properties.control.requested.connect(self.bridge.submit)
        self.bridge.activity.connect(self.properties.control.activity)
        # Nothing is outlined until someone picks it.
        self.select_entity(self.selected_id, highlight=False)
        self._apply_snapshot(self.snapshot)
        self._log(
            "Project opened. Preparing simulation."
            if project is not None
            else "Session opened. Play or Step prepares simulation.",
            False,
        )
        if remember_layout:
            geometry = self._settings.value("geometry")
            if geometry is not None:
                restore_geometry(self, geometry)
        self.set_workspace_mode("agent")
        if not (self.snapshot.scene.look and self.snapshot.scene.look.opening_view):
            self.view.frame_selection()

    def _action(self, key, text, callback, *, shortcut=None, image=None, checkable=False):
        action = QAction(text, self)
        action.setCheckable(checkable)
        if image:
            action.setIcon(icon(image))
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
            action.setAutoRepeat(False)
        action.triggered.connect(callback)
        self.actions[key] = action
        self.addAction(action)
        return action

    def _create_actions(self) -> None:
        if self.project is not None:
            self._action("new_chat", "New Chat", self.close, shortcut="Ctrl+N")
            self._action(
                "new_project",
                "New Project…",
                self.new_project_requested.emit,
                shortcut="Ctrl+Shift+N",
            )
            self._action(
                "open_project", "Open Project…", self.open_project_requested.emit, shortcut="Ctrl+O"
            )
            self._action(
                "save_project", "Save Project", self.save_project, shortcut="Ctrl+S", image="save"
            )
            self._action("close_project", "Close Project", self.close, shortcut="Ctrl+Shift+W")
        self._action("play", "Play", self._toggle_play, shortcut="Space", image="play")
        self._action(
            "step", "Step", lambda: self.bridge.submit(Command.STEP), shortcut=".", image="step"
        )
        self._action(
            "reset", "Reset", lambda: self.bridge.submit(Command.RESET), shortcut="R", image="reset"
        )
        self._action(
            "focus", "Frame Selected", self.view.frame_selection, shortcut="F", image="focus"
        )
        self._action("camera", "Reset View", self.view.reset_camera, shortcut="Home", image="reset")
        grid = self._action("grid", "Floor Grid", self.view.set_grid, image="grid", checkable=True)
        grid.setChecked(False)
        self.view.set_grid(False)
        shadows = self._action(
            "shadows", "Sun Shadows", self.view.set_shadows, image="sun", checkable=True
        )
        shadows.setChecked(True)
        self._action("datasets", "Data collection", self._show_collection, image="dataset")
        # Properties and Joint Control for the selection, from either layout.
        self._action(
            "inspect", "Inspect", self._show_inspector, shortcut="Ctrl+I", image="properties"
        )
        self._action("photo", "Save Image…", self._save_image, image="photo")
        self._action(
            "quit",
            "Quit",
            self.quit_requested.emit if self.project is not None else self.close,
            shortcut="Ctrl+Q",
        )
        self._action("shortcuts", "Keyboard and Mouse", self._shortcuts, shortcut="F1")
        self._action("layout", "Reset Workspace Layout", self._reset_layout)
        if runtime_install.managed():
            self._action("physics", "Set up physics…", self._set_up_physics)
        self._action("spawn", "Spawn", self._spawn_robot, image="add")
        self._action("remove", "Remove Robot", self._remove_robot, image="remove")

    def _create_viewport(self) -> None:
        workspace = QWidget()
        layout = QVBoxLayout(workspace)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        header = QWidget()
        header.setObjectName("viewportHeader")
        row = QHBoxLayout(header)
        row.setContentsMargins(10, 4, 10, 4)
        row.setSpacing(6)
        view_icon = QLabel()
        view_icon.setPixmap(icon("viewport").pixmap(16, 16))
        row.addWidget(view_icon)
        self.viewport_title = QLabel("Scene")
        self.viewport_title.setObjectName("headerLabel")
        row.addWidget(self.viewport_title)
        row.addStretch()
        projection = QComboBox()
        self.projection = projection
        projection.setAccessibleName("Viewport projection")
        projection.addItems(["Perspective", "Orthographic"])
        projection.currentIndexChanged.connect(lambda index: self.view.set_orthographic(index == 1))
        row.addWidget(projection)
        self.viewport_tools = []
        for key in ("grid", "shadows", "focus", "camera", "photo"):
            button = QToolButton()
            button.setDefaultAction(self.actions[key])
            button.setIconSize(QSize(16, 16))
            row.addWidget(button)
            self.viewport_tools.append(button)
        self.expand_scene = QToolButton()
        self.expand_scene.setText("Expand")
        self.expand_scene.clicked.connect(lambda: self.set_workspace_mode("scene"))
        row.addWidget(self.expand_scene)
        layout.addWidget(header)
        layout.addWidget(self.view, 1)
        self.playback = ViewportTransport(self.view, self.actions)
        self.preparation_progress = QProgressBar()
        self.preparation_progress.setObjectName("preparationProgress")
        self.preparation_progress.setAccessibleName("Preparing simulation")
        self.preparation_progress.setRange(0, 0)
        self.preparation_progress.setTextVisible(False)
        self.preparation_progress.setFixedHeight(3)
        self.preparation_progress.hide()
        layout.addWidget(self.preparation_progress)
        self.viewport_message = QLabel(NAVIGATION_HINT)
        self.viewport_message.setObjectName("viewportMessage")
        self.viewport_message.setWordWrap(True)
        self.viewport_message.setContentsMargins(14, 6, 14, 6)
        layout.addWidget(self.viewport_message)
        self.viewport_workspace = workspace

    def _create_workspace(self) -> None:
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        rail = QFrame()
        self.entity_rail = rail
        rail.setObjectName("entityRail")
        rail.setMinimumWidth(170)
        rail.setMaximumWidth(280)
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(12, 20, 12, 12)
        layout.setSpacing(14)
        title = QLabel("Entities")
        title.setObjectName("railHeading")
        layout.addWidget(title)
        self.outliner = Outliner(self.snapshot.scene.entities, self.view.imported)
        self.outliner.setObjectName("entityList")
        layout.addWidget(self.outliner, 1)
        self.entity_info = QLabel()
        self.entity_info.setObjectName("muted")
        self.entity_info.setWordWrap(True)
        layout.addWidget(self.entity_info)
        inspect = QToolButton()
        inspect.setText("Inspect selected")
        inspect.setIcon(icon("properties"))
        inspect.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        inspect.clicked.connect(self._show_inspector)
        layout.addWidget(inspect)
        self.robot_choice = QComboBox()
        self.robot_choice.setAccessibleName("Robot asset")
        for asset in robot_catalog():
            self.robot_choice.addItem(icon("robot"), asset.name, asset.id)
        self._robot_catalog_revision = catalog_revision()
        layout.addWidget(self.robot_choice)
        tools = QHBoxLayout()
        for key in ("spawn", "remove"):
            button = QToolButton()
            button.setDefaultAction(self.actions[key])
            if key == "spawn":
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            tools.addWidget(button)
        tools.addStretch()
        layout.addLayout(tools)
        self.agent = AgentPanel(
            self.bridge.session,
            self,
            training_root=self.project.file.parent / ".workshop" / "training"
            if self.project
            else None,
        )
        self.splitter.addWidget(rail)
        self.splitter.addWidget(self.viewport_workspace)
        self.splitter.addWidget(self.agent)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([195, 845, 400])
        shell = QWidget()
        shell.setObjectName("workspaceShell")
        shell_layout = QHBoxLayout(shell)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)
        self.sidebar = ProjectSidebar(
            self.recent, current=self.project, spawn_action=self.actions["spawn"]
        )
        self.sidebar.spawn_requested.connect(self._spawn_library_robot)
        self.sidebar.new_requested.connect(self.close)
        self.sidebar.renamed.connect(self.set_chat_title)
        self.sidebar.open_requested.connect(self.open_project_requested)
        self.sidebar.project_requested.connect(self.project_requested)
        shell_layout.addWidget(self.sidebar)
        content = QWidget()
        self.workspace_layout = QVBoxLayout(content)
        self.workspace_layout.setContentsMargins(0, 0, 0, 0)
        self.workspace_layout.setSpacing(0)
        self.workspace_layout.addWidget(self.splitter, 1)
        shell_layout.addWidget(content, 1)
        self.setCentralWidget(shell)

        # Detailed state and direct joint tools remain an on-demand native view.
        self.inspector = QDialog(self)
        self.inspector.setWindowTitle("Entity inspector — Workshop")
        self.inspector.resize(380, 720)
        details = QVBoxLayout(self.inspector)
        details.setContentsMargins(0, 0, 0, 0)
        self.properties = Properties()
        details.addWidget(self.properties)
        self.console = QTextEdit(self)
        self.console.setReadOnly(True)
        self.console.document().setMaximumBlockCount(200)
        self.console.hide()

    def _create_toolbar(self) -> None:
        toolbar = QToolBar("Workspace", self)
        toolbar.setObjectName("workspace")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(18, 18))
        project_menu = QMenu(self)
        for key in (
            "new_chat",
            "new_project",
            "open_project",
            "save_project",
            "close_project",
            "layout",
            "physics",
            "shortcuts",
            "quit",
        ):
            if key in self.actions:
                project_menu.addAction(self.actions[key])
        self.sidebar.menu_button.setMenu(project_menu)
        self.sidebar.menu_button.show()
        project_button = QToolButton()
        self.project_button = project_button
        project_button.setText(self.project.name if self.project else "Untitled scene")
        project_button.setIcon(icon("folder"))
        project_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        project_button.setMenu(project_menu)
        project_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        toolbar.addWidget(project_button)
        toolbar.addSeparator()
        toolbar.addWidget(self.agent.activity_button)
        toolbar.addWidget(self.agent.inspect_tools)
        inspect_button = QToolButton()
        inspect_button.setDefaultAction(self.actions["inspect"])
        inspect_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        inspect_button.setToolTip(
            "Inspect the selected object: properties and Joint Control (Ctrl+I)"
        )
        toolbar.addWidget(inspect_button)
        datasets = QToolButton()
        datasets.setDefaultAction(self.actions["datasets"])
        datasets.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toolbar.addWidget(datasets)
        self.agent.header.hide()
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)
        self.workspace_buttons = {}
        for mode, title in (("agent", "Chat + scene"), ("scene", "Scene")):
            button = QToolButton()
            button.setObjectName("workspaceTab")
            button.setText(title)
            button.setCheckable(True)
            button.setAccessibleName(f"{title} workspace")
            button.clicked.connect(lambda checked=False, mode=mode: self.set_workspace_mode(mode))
            toolbar.addWidget(button)
            self.workspace_buttons[mode] = button
        if "save_project" in self.actions:
            button = QToolButton()
            button.setDefaultAction(self.actions["save_project"])
            toolbar.addWidget(button)
        self.workspace_layout.insertWidget(0, toolbar)

    def set_chat_title(self, file: str, title: str) -> None:
        if self.project is None or str(self.project.file) != file:
            return
        self.setWindowTitle(f"{title}[*] — Workshop")
        self.project_button.setText(
            self.project_button.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, 220)
        )
        self.project_button.setToolTip(str(self.project.file))

    def _show_inspector(self):
        self.inspector.show()
        self.inspector.raise_()
        self.inspector.activateWindow()

    def _show_collection(self):
        from .collection_dialog import CollectionDialog

        if self._collection_dialog is None:
            self._collection_dialog = CollectionDialog(self.bridge.session, self)
        self._collection_dialog.show()
        self._collection_dialog.raise_()
        self._collection_dialog.activateWindow()

    def _create_status(self) -> None:
        self.state_label = QLabel()
        self.statusBar().addWidget(self.state_label)
        self.backend_label = QLabel(f"mjlab · {self.snapshot.device}")
        self.statusBar().addPermanentWidget(self.backend_label)

    def select_entity(self, entity_id: str, *, highlight: bool = True) -> None:
        """Select an entity, outlined in the view when `highlight` (someone picked it)."""
        definition, state = self.view.object_state(self.snapshot, entity_id)
        if definition is None or state is None:
            return
        self.selected_id = entity_id
        with QSignalBlocker(self.outliner):
            self.outliner.select_entity(entity_id)
        self.view.set_selection(entity_id, highlight=highlight)
        self.properties.update_entity(definition, state)
        self.properties.control.update_state(definition, state, self.snapshot)
        title = definition.name
        if COPY in entity_id and not entity_id.startswith("@"):
            title = f"{title} #{entity_id.split(COPY)[1]}"
            self.properties.name.setText(title)
        self.entity_info.setText(
            f"{title}\n{definition.shape.capitalize()} · {definition.mass:g} kg"
        )
        self.agent.select_robot(entity_id)
        self._update_controls()

    def _initial_selection(self) -> str:
        robot = next((e.id for e in self.snapshot.scene.entities if e.shape == "robot"), None)
        if robot:
            return robot
        return next(
            (entity.id for entity in self.snapshot.scene.entities if entity.id == "cube"),
            self.snapshot.scene.entities[0].id if self.snapshot.scene.entities else "",
        )

    @property
    def project_dirty(self) -> bool:
        return self.project is not None and self.snapshot.scene != self.project.document.scene

    def save_project(self) -> bool:
        if self.project is None:
            return False
        # Read the owner's latest definition, including edits not yet delivered
        # by the viewport timer. Physical motion is never a scene edit.
        scene = self.bridge.session.snapshot().scene
        try:
            self.project = save_project(self.project, scene)
        except (OSError, ValueError) as error:
            QMessageBox.critical(self, "Could not save project", str(error))
            return False
        self.setWindowModified(False)
        self._log("Project saved.", False)
        return True

    def _spawn_robot(self) -> None:
        self.bridge.submit(
            SpawnRobot(
                asset_id=self.robot_choice.currentData(), scene_version=self.snapshot.scene.version
            )
        )

    def _spawn_library_robot(self, asset_id: str) -> None:
        self._update_controls()
        index = self.robot_choice.findData(asset_id)
        if index >= 0 and self.actions["spawn"].isEnabled():
            self.robot_choice.setCurrentIndex(index)
            self.actions["spawn"].trigger()

    def _remove_robot(self) -> None:
        self.bridge.submit(
            RemoveRobot(entity_id=self.selected_id, scene_version=self.snapshot.scene.version)
        )

    def _render_model_changed(self) -> None:
        self._viewport_error = None
        self.outliner.set_entities(self.snapshot.scene.entities, self.view.imported)
        self._apply_snapshot(self.snapshot)
        self.view.set_selection(self.selected_id, highlight=self.view.highlight)
        # An authored room opens on its activity. Rebuilding its model during an edit
        # also preserves any orbit the user has made since opening it.
        if not (self.snapshot.scene.look and self.snapshot.scene.look.opening_view):
            if any(
                entity.id == self.selected_id and entity.shape == "robot"
                for entity in self.snapshot.scene.entities
            ):
                self.view.camera.azimuth = -45
                self.view.camera.elevation = -18
            self.view.frame_selection()
        self._update_controls()

    def _toggle_play(self) -> None:
        if self.project is not None and not self.snapshot.ready:
            self.bridge.submit(Command.PREPARE)
        else:
            command = Command.PAUSE if self.snapshot.status == "running" else Command.PLAY
            if self.agent.runtime.hosted:
                self.agent.runtime.keep_playing = command == Command.PLAY
            self.bridge.submit(command)

    def _viewport_key(self, key: int) -> None:
        actions = {
            Qt.Key.Key_Space: "play",
            Qt.Key.Key_Period: "step",
            Qt.Key.Key_R: "reset",
            Qt.Key.Key_F: "focus",
            Qt.Key.Key_Home: "camera",
            Qt.Key.Key_F1: "shortcuts",
        }
        action = self.actions.get(actions.get(key, ""))
        if action is not None and action.isEnabled():
            action.trigger()

    def _apply_snapshot(self, snapshot: Snapshot) -> None:
        previous_ids = {entity.id for entity in self.snapshot.scene.entities}
        changed = snapshot.scene.version != self.snapshot.scene.version
        self.snapshot = snapshot
        recording = snapshot.recording_dataset
        self.actions["datasets"].setText("●  Recording" if recording else "Data collection")
        self.actions["datasets"].setToolTip(
            f"Recording {recording} · open data collection" if recording else "Data collection"
        )
        # A refresh keeps the outline as it was; a newly added robot or object is picked.
        highlight = self.view.highlight
        self.view.apply_snapshot(snapshot)
        if changed:
            self.outliner.set_entities(snapshot.scene.entities, self.view.imported)
            # A loaded environment's static parts are scenery; keep the robot selected.
            added = [
                entity.id
                for entity in snapshot.scene.entities
                if entity.id not in previous_ids and entity.shape != "mesh"
            ]
            if added:
                self.selected_id = added[-1]
                highlight = True
            elif self.view.object_state(snapshot, self.selected_id)[0] is None:
                self.selected_id = self._initial_selection()
        self.select_entity(self.selected_id, highlight=highlight)
        self.setWindowModified(self.project_dirty)
        self.agent.update_environment(snapshot)
        self.state_label.setText(
            f"{snapshot.status.capitalize()}  |  {snapshot.time:.3f} s  |  "
            f"{snapshot.steps:,} steps  |  "
            f"{1 / snapshot.timestep:g} Hz  |  {snapshot.contacts} contacts"
        )
        if snapshot.error:
            self.viewport_message.setText(snapshot.error)
            self.viewport_message.setStyleSheet("color: #e49a8a")
        elif self._viewport_error:
            self.viewport_message.setText(self._viewport_error)
            self.viewport_message.setStyleSheet("color: #e49a8a")
        elif snapshot.status == "initializing":
            self.viewport_message.setText(
                "Preparing playback…"
                if snapshot.preparation == "warming"
                else "Preparing simulation… You can look around while this finishes."
            )
            self.viewport_message.setStyleSheet("")
        elif self.view.missing_appearance:
            self.viewport_message.setText(
                "Some textures are missing from this project's assets folder; "
                "showing plain geometry for " + ", ".join(self.view.missing_appearance[:4])
            )
            self.viewport_message.setStyleSheet("color: #e4c48a")
        else:
            self.viewport_message.setText(NAVIGATION_HINT)
            self.viewport_message.setStyleSheet("")
        self._update_controls()

    def _update_controls(self) -> None:
        revision = catalog_revision()
        if revision != self._robot_catalog_revision:
            selected = self.robot_choice.currentData()
            try:
                assets = robot_catalog()
            except (ValueError, OSError) as error:
                self._log(str(error), True)
            else:
                with QSignalBlocker(self.robot_choice):
                    self.robot_choice.clear()
                    for asset in assets:
                        self.robot_choice.addItem(icon("robot"), asset.name, asset.id)
                    index = self.robot_choice.findData(selected)
                    self.robot_choice.setCurrentIndex(max(0, index))
            self._robot_catalog_revision = revision
        disabled = self.bridge.busy or self.snapshot.status == "initializing" or self.view.loading
        preparing = self.bridge.preparing or self.snapshot.status == "initializing"
        self.preparation_progress.setVisible(preparing)
        running = self.snapshot.status == "running"
        robot = any(
            entity.id == self.selected_id and entity.shape == "robot"
            for entity in self.snapshot.scene.entities
        )
        active = self.snapshot.action is not None and self.snapshot.action.active
        task_active = self.agent.working
        editable = (
            not disabled
            and not running
            and self.snapshot.status != "error"
            and not active
            and not task_active
        )
        self.properties.control.set_available(
            not disabled
            and not task_active
            and self.snapshot.ready
            and self.snapshot.status != "error",
            active,
        )
        self.actions["photo"].setEnabled(not self.view.loading)
        editable = editable and not self.snapshot.recording_dataset
        self.actions["spawn"].setEnabled(editable)
        self.actions["remove"].setEnabled(editable and robot)
        self.robot_choice.setEnabled(editable)
        if self.project is not None:
            for key in ("new_project", "open_project", "save_project", "close_project"):
                self.actions[key].setEnabled(
                    not disabled or (key == "close_project" and self.bridge.preparing)
                )
        for key in ("play", "step", "reset"):
            self.actions[key].setEnabled(
                not disabled
                and (not task_active or (key == "play" and self.agent.shared_playback_available))
                and (key != "step" or not running)
                and (key != "reset" or not self.snapshot.recording_dataset)
            )
        unprepared = self.project is not None and not self.snapshot.ready
        self.actions["step"].setEnabled(
            not disabled and not task_active and not running and not unprepared
        )
        if preparing:
            play_text = "Preparing…"
        elif running:
            play_text = "Pause"
        elif unprepared:
            play_text = "Retry" if self.snapshot.error else "Prepare"
        else:
            play_text = "Play"
        self.agent.update_environment(self.snapshot, blocked=disabled)
        self.actions["play"].setText(play_text)
        self.actions["play"].setIcon(icon("pause" if running else "play", "#18181b"))

    def _log(self, message: str, error: bool) -> None:
        self.console.append(message)
        if error:
            self.statusBar().showMessage(message, 6000)

    def _render_error(self, error: str) -> None:
        self._viewport_error = f"Viewport: {error}. Use Reset View (Home) to retry."
        self.viewport_message.setText(self._viewport_error)
        self.viewport_message.setStyleSheet("color: #e49a8a")
        self._log(error, True)

    def _set_up_physics(self) -> None:
        from .runtime_dialog import RuntimeDialog

        if RuntimeDialog(self).exec():
            self.statusBar().showMessage("Physics is installed. Play prepares the scene.", 8000)

    def _reset_layout(self) -> None:
        self._workspace_sizes.pop(self.workspace_mode, None)
        self.splitter.setSizes(self._default_sizes())

    def _default_sizes(self):
        width = max(800, self.width() - self.sidebar.width())
        if self.workspace_mode == "agent":
            return [int(width * 0.48), 0, int(width * 0.52)]
        return [195, width - 195, 0]

    def _save_image(self) -> None:
        """Save what the view shows as a PNG, drawn IMAGE_WIDTH pixels wide by the view's
        own renderer."""
        folder = self.project.file.parent if self.project else Path.home()
        name = f"{self.project.name if self.project else 'scene'}.png"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Image", str(folder / name), "PNG image (*.png)"
        )
        if not path:
            return
        pixels = self.view.still(IMAGE_WIDTH)
        height, width, _ = pixels.shape
        image = QImage(pixels.data, width, height, 3 * width, QImage.Format.Format_RGB888)
        if image.save(path, "PNG"):
            self.statusBar().showMessage(f"Saved {width}×{height} image to {path}", 6000)
        else:
            QMessageBox.critical(self, "Could not save image", f"Writing {path} failed.")

    def set_workspace_mode(self, mode):
        if mode not in ("agent", "scene"):
            raise ValueError("Choose the Agent or Scene workspace.")
        if self.workspace_mode == mode:
            self.workspace_buttons[mode].setChecked(True)
            return
        if self.workspace_mode is not None:
            self._workspace_sizes[self.workspace_mode] = self.splitter.sizes()
            if self._remember_layout:
                self._settings.setValue(
                    f"{self.workspace_mode}_workspace", self.splitter.saveState()
                )
        self.workspace_mode = mode
        primary = mode == "agent"
        if primary:
            self.splitter.insertWidget(0, self.agent)
            self.entity_rail.hide()
        else:
            self.splitter.insertWidget(0, self.entity_rail)
            self.splitter.insertWidget(1, self.viewport_workspace)
            self.entity_rail.show()
        self.agent.setVisible(primary)
        self.agent.set_primary_mode(primary)
        self.viewport_title.setText("Scene")
        self.expand_scene.setVisible(primary)
        self.projection.setVisible(not primary)
        for button in self.viewport_tools:
            button.setVisible(True)
        for name, button in self.workspace_buttons.items():
            button.setChecked(name == mode)
        for index in range(self.splitter.count()):
            self.splitter.setStretchFactor(
                index,
                1
                if self.splitter.widget(index) is self.viewport_workspace
                or (primary and self.splitter.widget(index) is self.agent)
                else 0,
            )
        if mode in self._workspace_sizes:
            self.splitter.setSizes(self._workspace_sizes[mode])
        elif (
            self._remember_layout
            and (state := self._settings.value(f"{mode}_workspace")) is not None
        ):
            self.splitter.restoreState(state)
        else:
            self.splitter.setSizes(self._default_sizes())
        if primary and self.agent.mode.currentIndex() == 0 and not self.agent.working:
            self.agent.prompt.setFocus(Qt.FocusReason.OtherFocusReason)
        elif not primary:
            self.view.setFocus(Qt.FocusReason.OtherFocusReason)

    def _shortcuts(self) -> None:
        QMessageBox.information(
            self,
            "Keyboard and Mouse",
            "Space — Play / pause\n. — One physics step\nR — Reset simulation\n"
            "F — Frame selected\nHome — Reset view\nCtrl+Q — Quit\n\n"
            "Left click — Select\nMiddle / right drag — Orbit\n"
            "Shift + middle / right drag — Pan\nWheel — Zoom\n\n"
            "Run task owns playback until completion. Stop holds the last target.\n"
            "Switch Chat + scene / Scene in the header. Both share the same world.\n"
            "Resize the scene and agent panel at their borders.",
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.bridge.session.snapshot().recording_dataset:
            self._show_collection()
            self.statusBar().showMessage("Save or discard the active take before closing.", 5000)
            event.ignore()
            return
        if (
            self.project is not None
            and (self.bridge.busy or self.snapshot.status == "initializing")
            and not self.bridge.preparing
        ):
            self.statusBar().showMessage(
                "Wait for the current operation before closing the project.", 4000
            )
            event.ignore()
            return
        if self.project is not None:
            self._apply_snapshot(self.bridge.session.snapshot())
        if self.project_dirty:
            answer = QMessageBox.question(
                self,
                "Save project changes?",
                f"Save changes to {self.project.name}?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if answer == QMessageBox.StandardButton.Cancel or (
                answer == QMessageBox.StandardButton.Save and not self.save_project()
            ):
                event.ignore()
                return
        if self._remember_layout:
            self._settings.setValue("geometry", self.saveGeometry())
            self._settings.setValue(f"{self.workspace_mode}_workspace", self.splitter.saveState())
        self.agent.close_runtime()
        self.bridge.close()
        self.view.release()
        event.accept()
        self.project_closed.emit()
