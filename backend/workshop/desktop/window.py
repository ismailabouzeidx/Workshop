"""Blender-style native workspace with a viewport and dockable editor panels."""

from datetime import datetime

from PySide6.QtCore import QSettings, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QTextEdit,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..contracts import Command, RemoveRobot, SpawnRobot
from ..projects import Project, save_project
from ..robots import robot_catalog
from ..scene import Snapshot
from ..session import SimulationSession
from .bridge import SessionBridge
from .controls import ViewportTransport
from .icons import icon
from .panels import Outliner, Properties, TimeRuler
from .viewport import SceneView

NAVIGATION_HINT = "MMB orbit · Shift+MMB pan · Wheel zoom · F frame"
LAYOUT_VERSION = 1


class WorkshopWindow(QMainWindow):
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
    ):
        super().__init__()
        self.setWindowTitle("Workshop — Scene")
        self.project = project
        if project is not None:
            self.setWindowTitle(f"{project.name}[*] — Workshop")
            self.setWindowFilePath(str(project.file))
        self.setWindowIcon(icon("viewport", "#e28b3a"))
        self.resize(1360, 860)
        self.setMinimumSize(800, 550)
        self.setDockNestingEnabled(True)
        self._remember_layout = remember_layout
        self._viewport_error: str | None = None
        self._settings = QSettings("Workshop", "Workshop")
        self.snapshot = session.snapshot()
        self.selected_id = self._initial_selection()
        self.bridge = SessionBridge(session, self)
        self.view = SceneView(self.snapshot)
        self.actions: dict[str, QAction] = {}
        self._create_actions()
        self._create_viewport()
        self._create_docks()
        self._create_menus()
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
        self.properties.control.requested.connect(self.bridge.submit)
        self.bridge.activity.connect(self.properties.control.activity)
        self.outliner.select_entity(self.selected_id)
        self._apply_snapshot(self.snapshot)
        self._log(
            "Project opened. Preparing simulation."
            if project is not None
            else "Session opened. Play or Step prepares simulation.",
            False,
        )
        if remember_layout:
            geometry = self._settings.value("geometry")
            state = self._settings.value("docks")
            if geometry is not None:
                self.restoreGeometry(geometry)
            if state is not None:
                self.restoreState(state, LAYOUT_VERSION)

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
        return action

    def _create_actions(self) -> None:
        if self.project is not None:
            self._action(
                "new_project", "New Project…", self.new_project_requested.emit, shortcut="Ctrl+N"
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
        grid.setChecked(True)
        self._action(
            "quit",
            "Quit",
            self.quit_requested.emit if self.project is not None else self.close,
            shortcut="Ctrl+Q",
        )
        self._action("shortcuts", "Keyboard and Mouse", self._shortcuts, shortcut="F1")
        self._action("layout", "Reset Editor Layout", self._reset_layout)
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
        label = QLabel("Viewport")
        label.setObjectName("headerLabel")
        row.addWidget(label)
        row.addStretch()
        projection = QComboBox()
        projection.setAccessibleName("Viewport projection")
        projection.addItems(["Perspective", "Orthographic"])
        projection.currentIndexChanged.connect(lambda index: self.view.set_orthographic(index == 1))
        row.addWidget(projection)
        for key in ("grid", "focus", "camera"):
            button = QToolButton()
            button.setDefaultAction(self.actions[key])
            button.setIconSize(QSize(16, 16))
            row.addWidget(button)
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
        self.setCentralWidget(workspace)

    def _dock(self, name: str, title: str, widget: QWidget, area, image: str) -> QDockWidget:
        dock = QDockWidget(title, self)
        dock.setObjectName(name)
        dock.setWidget(widget)
        dock.setWindowIcon(icon(image))
        self.addDockWidget(area, dock)
        return dock

    def _create_docks(self) -> None:
        left = Qt.DockWidgetArea.LeftDockWidgetArea
        bottom = Qt.DockWidgetArea.BottomDockWidgetArea
        self.outliner = Outliner(self.snapshot.scene.entities)
        self.properties = Properties()
        self.outliner_dock = self._dock("outliner", "Outliner", self.outliner, left, "scene")
        self.properties_dock = self._dock(
            "properties", "Properties", self.properties, left, "properties"
        )
        self.splitDockWidget(self.outliner_dock, self.properties_dock, Qt.Orientation.Vertical)
        self.resizeDocks([self.outliner_dock], [340], Qt.Orientation.Horizontal)
        self.resizeDocks(
            [self.outliner_dock, self.properties_dock], [170, 550], Qt.Orientation.Vertical
        )
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.console.document().setMaximumBlockCount(200)
        self.console_dock = self._dock("console", "Console", self.console, bottom, "console")
        self.console_dock.hide()

        transport = QWidget()
        layout = QVBoxLayout(transport)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = QWidget()
        header.setObjectName("transportHeader")
        row = QHBoxLayout(header)
        row.setContentsMargins(14, 5, 14, 5)
        row.setSpacing(8)
        label = QLabel("Simulation time")
        label.setObjectName("headerLabel")
        row.addWidget(label)
        row.addStretch()
        self.clock = QLabel("0.000 s")
        self.clock.setObjectName("muted")
        self.clock.setMinimumWidth(88)
        self.clock.setAlignment(Qt.AlignmentFlag.AlignRight)
        row.addWidget(self.clock)
        layout.addWidget(header)
        self.ruler = TimeRuler()
        layout.addWidget(self.ruler)
        self.transport_dock = self._dock("simulation", "Simulation Time", transport, bottom, "play")
        self.transport_dock.setTitleBarWidget(QWidget())
        self.transport_dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.transport_dock.setMaximumHeight(102)
        self.setCorner(Qt.Corner.BottomLeftCorner, left)

    def _create_menus(self) -> None:
        file_menu = self.menuBar().addMenu("File")
        if self.project is not None:
            for key in ("new_project", "open_project", "save_project", "close_project"):
                file_menu.addAction(self.actions[key])
            file_menu.addSeparator()
        file_menu.addAction(self.actions["reset"])
        file_menu.addSeparator()
        file_menu.addAction(self.actions["quit"])
        view_menu = self.menuBar().addMenu("View")
        for key in ("focus", "camera", "grid"):
            view_menu.addAction(self.actions[key])
        view_menu.addSeparator()
        for dock in (self.outliner_dock, self.properties_dock, self.console_dock):
            view_menu.addAction(dock.toggleViewAction())
        view_menu.addSeparator()
        view_menu.addAction(self.actions["layout"])
        simulation_menu = self.menuBar().addMenu("Simulation")
        for key in ("play", "step", "reset"):
            simulation_menu.addAction(self.actions[key])
        scene_menu = self.menuBar().addMenu("Scene")
        scene_menu.addAction(self.actions["spawn"])
        scene_menu.addAction(self.actions["remove"])
        self.menuBar().addMenu("Help").addAction(self.actions["shortcuts"])

    def _create_toolbar(self) -> None:
        toolbar = QToolBar("Workspace", self)
        toolbar.setObjectName("workspace")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(18, 18))
        mark = QLabel()
        mark.setPixmap(icon("viewport", "#b8c9df").pixmap(20, 20))
        toolbar.addWidget(mark)
        brand = QLabel("Workshop")
        brand.setObjectName("brandLabel")
        toolbar.addWidget(brand)
        toolbar.addSeparator()
        scene = QLabel("Scene")
        scene.setObjectName("sceneLabel")
        toolbar.addWidget(scene)
        toolbar.addSeparator()
        self.robot_choice = QComboBox()
        self.robot_choice.setAccessibleName("Robot asset")
        for asset in robot_catalog():
            self.robot_choice.addItem(icon("robot"), asset.name, asset.id)
        toolbar.addWidget(self.robot_choice)
        for key in ("spawn", "remove"):
            button = QToolButton()
            button.setDefaultAction(self.actions[key])
            if key == "spawn":
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            toolbar.addWidget(button)
        self.addToolBar(toolbar)

    def _create_status(self) -> None:
        self.state_label = QLabel()
        self.statusBar().addWidget(self.state_label)
        self.backend_label = QLabel(f"mjlab  |  {self.snapshot.device}  |  Z-up  |  meters")
        self.statusBar().addPermanentWidget(self.backend_label)

    def select_entity(self, entity_id: str) -> None:
        if not any(entity.id == entity_id for entity in self.snapshot.scene.entities):
            return
        self.selected_id = entity_id
        with QSignalBlocker(self.outliner):
            self.outliner.select_entity(entity_id)
        self.view.set_selection(entity_id)
        definition = next(
            (entity for entity in self.snapshot.scene.entities if entity.id == entity_id), None
        )
        state = next((entity for entity in self.snapshot.entities if entity.id == entity_id), None)
        if definition is not None and state is not None:
            self.properties.update_entity(definition, state)
            self.properties.control.update_state(definition, state, self.snapshot)
        self._update_controls()

    def _initial_selection(self) -> str:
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

    def _remove_robot(self) -> None:
        self.bridge.submit(
            RemoveRobot(entity_id=self.selected_id, scene_version=self.snapshot.scene.version)
        )

    def _render_model_changed(self) -> None:
        self._viewport_error = None
        self._apply_snapshot(self.snapshot)
        self.view.set_selection(self.selected_id)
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
            self.bridge.submit(Command.PAUSE if self.snapshot.status == "running" else Command.PLAY)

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
        if changed:
            self.outliner.set_entities(snapshot.scene.entities)
            added = [
                entity.id for entity in snapshot.scene.entities if entity.id not in previous_ids
            ]
            current_ids = {entity.id for entity in snapshot.scene.entities}
            if added:
                self.selected_id = added[-1]
            elif self.selected_id not in current_ids:
                self.selected_id = self._initial_selection()
            self.outliner.select_entity(self.selected_id)
        self.view.apply_snapshot(snapshot)
        self.select_entity(self.selected_id)
        self.setWindowModified(self.project_dirty)
        self.clock.setText(f"{snapshot.time:.3f} s")
        self.ruler.set_time(snapshot.time)
        self.state_label.setText(
            f"{snapshot.status.capitalize()}  |  {snapshot.steps:,} steps  |  "
            f"{1 / snapshot.timestep:g} Hz  |  {snapshot.contacts} contacts"
        )
        if snapshot.error:
            self.viewport_message.setText(snapshot.error)
            self.viewport_message.setStyleSheet("color: #e49a8a")
            self.console_dock.show()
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
        else:
            self.viewport_message.setText(NAVIGATION_HINT)
            self.viewport_message.setStyleSheet("")
        self._update_controls()

    def _update_controls(self) -> None:
        disabled = self.bridge.busy or self.snapshot.status == "initializing" or self.view.loading
        preparing = self.bridge.preparing or self.snapshot.status == "initializing"
        self.preparation_progress.setVisible(preparing)
        running = self.snapshot.status == "running"
        robot = any(
            entity.id == self.selected_id and entity.shape == "robot"
            for entity in self.snapshot.scene.entities
        )
        active = self.snapshot.action is not None and self.snapshot.action.active
        editable = not disabled and not running and self.snapshot.status != "error" and not active
        self.properties.control.set_available(
            not disabled and self.snapshot.ready and self.snapshot.status != "error", active
        )
        self.actions["spawn"].setEnabled(editable)
        self.actions["remove"].setEnabled(editable and robot)
        self.robot_choice.setEnabled(editable)
        if self.project is not None:
            for key in ("new_project", "open_project", "save_project", "close_project"):
                self.actions[key].setEnabled(
                    not disabled or (key == "close_project" and self.bridge.preparing)
                )
        for key in ("play", "step", "reset"):
            self.actions[key].setEnabled(not disabled and (key != "step" or not running))
        unprepared = self.project is not None and not self.snapshot.ready
        self.actions["step"].setEnabled(not disabled and not running and not unprepared)
        if preparing:
            play_text = "Preparing…"
        elif running:
            play_text = "Pause"
        elif unprepared:
            play_text = "Retry" if self.snapshot.error else "Prepare"
        else:
            play_text = "Play"
        self.actions["play"].setText(play_text)
        self.actions["play"].setIcon(icon("pause" if running else "play", "#f7fbff"))

    def _log(self, message: str, error: bool) -> None:
        from html import escape

        color = "#e49a8a" if error else "#bbbbbb"
        self.console.append(
            f'<span style="color: #888888">{datetime.now():%H:%M:%S}</span> '
            f'<span style="color: {color}">{escape(message)}</span>'
        )

    def _render_error(self, error: str) -> None:
        self._viewport_error = f"Viewport: {error}. Use Reset View (Home) to retry."
        self.viewport_message.setText(self._viewport_error)
        self.viewport_message.setStyleSheet("color: #e49a8a")
        self._log(error, True)
        self.console_dock.show()

    def _reset_layout(self) -> None:
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.outliner_dock)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.properties_dock)
        self.splitDockWidget(self.outliner_dock, self.properties_dock, Qt.Orientation.Vertical)
        for dock in (self.outliner_dock, self.properties_dock):
            dock.setFloating(False)
            dock.show()
        self.console_dock.setFloating(False)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.console_dock)
        self.console_dock.hide()
        self.resizeDocks([self.outliner_dock], [340], Qt.Orientation.Horizontal)
        self.resizeDocks(
            [self.outliner_dock, self.properties_dock], [170, 550], Qt.Orientation.Vertical
        )

    def _shortcuts(self) -> None:
        QMessageBox.information(
            self,
            "Keyboard and Mouse",
            "Space — Play / pause\n. — One physics step\nR — Reset simulation\n"
            "F — Frame selected\nHome — Reset view\nCtrl+Q — Quit\n\n"
            "Left click — Select\nMiddle / right drag — Orbit\n"
            "Shift + middle / right drag — Pan\nWheel — Zoom\n\n"
            "Drag panel headers to dock or float. Resize panels at their borders.",
        )

    def closeEvent(self, event: QCloseEvent) -> None:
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
            self._settings.setValue("docks", self.saveState(LAYOUT_VERSION))
        self.bridge.close()
        self.view.release()
        event.accept()
        self.project_closed.emit()
