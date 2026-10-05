"""Blender-style native workspace with a viewport and dockable editor panels."""

from datetime import datetime

from PySide6.QtCore import QSettings, QSignalBlocker, QSize, Qt
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSizePolicy,
    QTextEdit,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..contracts import Command, RemoveRobot, SpawnRobot
from ..robots import robot_catalog
from ..scene import Snapshot
from ..session import SimulationSession
from .bridge import SessionBridge
from .icons import icon
from .panels import Outliner, Properties, TimeRuler
from .viewport import SceneView

NAVIGATION_HINT = "MMB orbit · Shift+MMB pan · Wheel zoom · F frame"


class WorkshopWindow(QMainWindow):
    def __init__(self, session: SimulationSession, *, remember_layout: bool = True):
        super().__init__()
        self.setWindowTitle("Workshop — Scene")
        self.setWindowIcon(icon("viewport", "#e28b3a"))
        self.resize(1360, 860)
        self.setMinimumSize(800, 550)
        self.setDockNestingEnabled(True)
        self._remember_layout = remember_layout
        self._viewport_error: str | None = None
        self._settings = QSettings("Workshop", "Workshop")
        self.snapshot = session.snapshot()
        self.selected_id = "cube"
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
        self.outliner.select_entity(self.selected_id)
        self._apply_snapshot(self.snapshot)
        self._log("Session ready. Play or Step initializes mjlab.", False)
        if remember_layout:
            geometry = self._settings.value("geometry")
            state = self._settings.value("docks")
            if geometry is not None:
                self.restoreGeometry(geometry)
            if state is not None:
                self.restoreState(state)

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
        self._action("quit", "Quit", self.close, shortcut="Ctrl+Q")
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
        self.view_container = QWidget.createWindowContainer(self.view)
        self.view_container.setMinimumSize(400, 250)
        self.view_container.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        layout.addWidget(self.view_container, 1)
        self.viewport_message = QLabel(NAVIGATION_HINT)
        self.viewport_message.setObjectName("muted")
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
        right = Qt.DockWidgetArea.RightDockWidgetArea
        bottom = Qt.DockWidgetArea.BottomDockWidgetArea
        self.outliner = Outliner(self.snapshot.scene.entities)
        self.properties = Properties()
        self.outliner_dock = self._dock("outliner", "Outliner", self.outliner, right, "scene")
        self.properties_dock = self._dock(
            "properties", "Properties", self.properties, right, "properties"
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
        self.setCorner(Qt.Corner.BottomRightCorner, right)

    def _create_menus(self) -> None:
        file_menu = self.menuBar().addMenu("File")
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
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)
        for key in ("play", "step", "reset"):
            button = QToolButton()
            button.setDefaultAction(self.actions[key])
            button.setIconSize(QSize(16, 16))
            if key == "play":
                button.setObjectName("playButton")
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
        self._update_controls()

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
        self.viewport_message.setText(NAVIGATION_HINT)
        self.viewport_message.setStyleSheet("")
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
                self.selected_id = "cube"
            self.outliner.select_entity(self.selected_id)
        self.view.apply_snapshot(snapshot)
        self.select_entity(self.selected_id)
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
                "Initializing mjlab. The first run may compile physics kernels."
            )
        else:
            self.viewport_message.setText(NAVIGATION_HINT)
            self.viewport_message.setStyleSheet("")
        self._update_controls()

    def _update_controls(self) -> None:
        disabled = self.bridge.busy or self.snapshot.status == "initializing" or self.view.loading
        running = self.snapshot.status == "running"
        robot = any(
            entity.id == self.selected_id and entity.shape == "robot"
            for entity in self.snapshot.scene.entities
        )
        editable = not disabled and not running and self.snapshot.status != "error"
        self.actions["spawn"].setEnabled(editable)
        self.actions["remove"].setEnabled(editable and robot)
        self.robot_choice.setEnabled(editable)
        for key in ("play", "step", "reset"):
            self.actions[key].setEnabled(not disabled and (key != "step" or not running))
        self.actions["play"].setText("Pause" if running else "Play")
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
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.outliner_dock)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.properties_dock)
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
        if self._remember_layout:
            self._settings.setValue("geometry", self.saveGeometry())
            self._settings.setValue("docks", self.saveState())
        self.bridge.close()
        self.view.release()
        event.accept()
