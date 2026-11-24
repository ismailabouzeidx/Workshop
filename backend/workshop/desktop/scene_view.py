"""The scene as MuJoCo's own Filament renderer draws it, in a plain Qt widget.

Every view of a scene is this widget: the editor, live training and replays, so they all
look alike and as the agent's looks and videos do (workshop.filament). The model is the one
physics compiles; this widget never steps it. Middle-drag orbits, Shift+middle pans, the
wheel zooms and a left click selects, as in MuJoCo's own viewers.
"""

from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QWidget

from ..filament import Frames, free_camera, line, outline_box
from ..scene import Snapshot, inspected_object
from .framing import keep_in_sight
from .picking import hit_object
from .render_model import RenderModel, compile_render_model, geom_capacity

FRAME_MS = 16  # The view draws at most this often, and only when something changed.


class SceneView(QWidget):
    selected = Signal(str)
    render_failed = Signal(str)
    key_pressed = Signal(int)
    model_changed = Signal()
    _model_ready = Signal(object, str, int)

    def __init__(self, snapshot: Snapshot, assets=None):
        super().__init__()
        self.setMinimumSize(400, 250)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.imported = {}
        self._latest = snapshot
        self.assets = assets
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workshop-render")
        self._closing = False
        self._loading_version = None
        self._failed = False
        self._frames = None  # Made on first draw, on this (the GUI) thread.
        self._image = None
        self._dirty = True
        self._model_ready.connect(self._accept_model)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3] = 0  # Hide collision proxies, retain visual meshes.
        self.options.geomgroup[5] = 0  # Imported collision hulls remain available to terrain rays.
        self.options.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = True  # Show where cameras look.
        self.camera = mujoco.MjvCamera()
        self.perturb = mujoco.MjvPerturb()
        self._built = None
        # A furnished project's textures and meshes can take seconds to compile.
        # Use the same worker as subsequent scene edits for its initial render model.
        if not any(e.mesh for e in snapshot.scene.entities):
            self._use(compile_render_model(snapshot.scene, assets, picking=True))
        self.entities = snapshot.scene.entities
        self.states = snapshot.entities
        self.selected_id = "cube"
        # Whether the selection is outlined; a view that only follows a robot outlines nothing.
        self.highlight = False
        self.show_grid = False
        self.show_shadows = True
        self._last_mouse = QPointF()
        self._press_mouse = QPointF()
        self.reset_camera()
        self.apply_snapshot(snapshot)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(FRAME_MS)

    def _use(self, built: RenderModel) -> None:
        self._built = built
        self._mesh_bounds = {}
        self.imported = built.object_index.objects
        self.model = built.model
        self.data = mujoco.MjData(self.model)
        # Picking reads the scene's camera; only its camera is kept current.
        self.scene = mujoco.MjvScene(self.model, maxgeom=geom_capacity(self.model))
        if self._frames is not None:
            # A view that has drawn stays ready: its renderer moves to the new model now.
            self._frames.close()
            self._frames = Frames(self.model)

    @property
    def missing_appearance(self) -> tuple[str, ...]:
        return self._built.missing if self._built else ()

    @property
    def definition(self):
        """The scene the view currently draws."""
        return self._built.definition if self._built else self._latest.scene

    @property
    def loading(self) -> bool:
        return self._built is None or self._built.definition.version != self._latest.scene.version

    def object_state(self, snapshot, object_id):
        if object_id in self.imported:
            return self.imported[object_id]
        return inspected_object(snapshot, object_id)

    def apply_snapshot(self, snapshot: Snapshot) -> None:
        if snapshot.scene.version != self._latest.scene.version:
            self.imported = {}
        previous_look = self._latest.scene.look
        self._latest = snapshot
        look = snapshot.scene.look
        if (
            look
            and look.opening_view
            and (not previous_look or look.opening_view != previous_look.opening_view)
        ):
            self.camera = free_camera(look.opening_view.eye, look.opening_view.target)
        if self.loading:
            # A released view (its window is closing) builds nothing more.
            if self._loading_version != snapshot.scene.version and not self._closing:
                self._loading_version = snapshot.scene.version
                future = self._executor.submit(
                    compile_render_model, snapshot.scene, self.assets, picking=True
                )

                def completed(result):
                    try:
                        built, error = result.result(), ""
                    except Exception as exception:
                        built, error = None, str(exception)
                    if not self._closing:
                        self._model_ready.emit(built, error, snapshot.scene.version)

                future.add_done_callback(completed)
            return
        self.entities = snapshot.scene.entities
        self.states = snapshot.entities
        self.data.time = snapshot.time
        for entity in snapshot.entities:
            addresses = self._built.joints.get(entity.id)
            if addresses is None:
                continue
            address = self._built.roots.get(entity.id)
            if address is not None:  # A fixed base has no root to place.
                self.data.qpos[address : address + 7] = (*entity.position, *entity.quaternion)
                mujoco.mju_normalize4(self.data.qpos[address + 3 : address + 7])
            for joint in entity.joints:
                self.data.qpos[addresses[joint.name]] = joint.position
        mujoco.mj_kinematics(self.model, self.data)
        # Kinematics alone leaves lights at the origin with no direction.
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        self._dirty = True

    def _accept_model(self, built: RenderModel | None, error: str, version: int) -> None:
        if self._closing or version != self._latest.scene.version:
            return  # A newer scene arrived while this one compiled.
        if error:
            self._failed = True
            self.render_failed.emit(error)
            return
        self._use(built)
        self._failed = False
        self.apply_snapshot(self._latest)
        self.model_changed.emit()

    # --- what the window calls -------------------------------------------------------
    def set_selection(self, entity_id: str, *, highlight: bool = True) -> None:
        """Select an entity: framing and following keep it in sight, and with `highlight`
        it is outlined."""
        self.selected_id = entity_id
        self.highlight = highlight
        self._dirty = True

    def reset_camera(self) -> None:
        look = self._latest.scene.look
        if look and look.opening_view:
            self.camera = free_camera(look.opening_view.eye, look.opening_view.target)
        else:
            self.camera.lookat[:] = (0, 0, 1)
            self.camera.distance = 7
            self.camera.azimuth = 120
            self.camera.elevation = -24
        if self._failed:
            # Home retries a build or a renderer that failed.
            self._failed = False
            if self.loading:
                self._loading_version = None
                self.apply_snapshot(self._latest)
            elif self._frames is not None:
                self._frames.close()
                self._frames = None
                self.model_changed.emit()
        self._dirty = True

    def frame_selection(self) -> None:
        entity, state = self.object_state(self._latest, self.selected_id)
        if entity is not None and state is not None:
            center, _ = self._object_bounds(entity, state)
            self.camera.lookat[:] = center
            self.camera.distance = (
                5
                if entity.shape == "plane"
                else max(entity.size) * (3 if entity.shape == "robot" else 5)
            )
            root = self._built.roots.get(entity.id) if self._built else None
            if root is not None:
                keep_in_sight(self.model, self.data, root, entity.size, self.camera)
            self._dirty = True

    def follow(self, position) -> None:
        """Keep the camera on the selected entity, now at `position`; when the scenery comes
        between them, the camera swings to the nearest clear view."""
        self.camera.lookat[:] = position
        entity = next((item for item in self.entities if item.id == self.selected_id), None)
        root = self._built.roots.get(self.selected_id) if self._built else None
        if entity is not None and root is not None:
            keep_in_sight(self.model, self.data, root, entity.size, self.camera, search=False)
        self._dirty = True

    def set_orthographic(self, enabled: bool) -> None:
        self.camera.orthographic = enabled
        self._dirty = True

    def set_grid(self, enabled: bool) -> None:
        self.show_grid = enabled
        self._dirty = True

    def set_shadows(self, enabled: bool) -> None:
        self.show_shadows = enabled
        self._dirty = True

    def isValid(self) -> bool:  # noqa: N802 - the old OpenGL view's name, still waited on.
        """Whether the view has drawn: its renderer is up."""
        return self._frames is not None and not self._failed

    def frame(self) -> np.ndarray | None:
        """The last frame drawn, RGB (height, width, 3)."""
        if self._image is None:
            return None
        image = self._image.convertToFormat(QImage.Format.Format_RGB888)
        rows = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1)
        return rows[:, : 3 * image.width()].reshape(image.height(), image.width(), 3).copy()

    def still(self, width: int) -> np.ndarray:
        """What the view shows now, RGB (height, width, 3) at the view's shape: the same
        renderer and camera, without the editor's grid, outlines and camera markers."""
        if self._built is None:
            raise RuntimeError("The scene is still loading.")
        height = max(2, round(width * self.height() / max(self.width(), 1) / 2) * 2)
        options = mujoco.MjvOption()
        options.geomgroup[:] = self.options.geomgroup
        if self._frames is None:
            self._frames = Frames(self.model)
        pixels = self._frames.render(
            self.data, self.camera, (width, height), option=options, shadows=self.show_shadows
        ).copy()
        self._dirty = True  # The next frame is drawn at the view's own size again.
        return pixels

    def release(self) -> None:
        """The window is closing: stop building and free the renderer."""
        self._closing = True
        self._timer.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self._frames is not None:
            self._frames.close()
            self._frames = None

    # --- drawing ---------------------------------------------------------------------
    def _tick(self) -> None:
        if (
            self._built
            and self._dirty
            and not self._failed
            and not self._closing
            and self.isVisible()
        ):
            self._dirty = False
            self._draw()

    def _draw(self) -> None:
        scale = self.devicePixelRatioF()
        width = max(1, round(self.width() * scale))
        height = max(1, round(self.height() * scale))
        self.perturb.select = self._selected_body() if self.highlight else 0
        try:
            if self._frames is None:
                self._frames = Frames(self.model)
            pixels = self._frames.render(
                self.data,
                self.camera,
                (width, height),
                option=self.options,
                perturb=self.perturb,
                extra=self._decorations(),
                shadows=self.show_shadows,
            )
        except Exception as error:
            self._failed = True
            self.render_failed.emit(str(error))
            return
        self._image = QImage(
            pixels.data, width, height, 3 * width, QImage.Format.Format_RGB888
        ).copy()
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        if self._image is None:
            painter.fillRect(self.rect(), Qt.GlobalColor.black)
        else:
            painter.drawImage(self.rect(), self._image)

    def resizeEvent(self, event) -> None:
        self._dirty = True

    def showEvent(self, event) -> None:
        self._dirty = True

    def _selected_body(self) -> int:
        """A selected robot's root body, which MuJoCo outlines; 0 (none) otherwise."""
        if not any(e.id == self.selected_id and e.shape == "robot" for e in self.entities):
            return 0
        prefix = f"{self.selected_id}/"
        for body in range(1, self.model.nbody):
            root = self.model.body_parentid[body] == 0
            if root and self.model.body(body).name.startswith(prefix):
                return body
        return 0

    def _object_bounds(self, entity, state):
        half = np.array(entity.size) * (1 if entity.shape == "sphere" else 0.5)
        if self._built is None or entity.shape != "mesh" or not entity.mesh or entity.mass:
            return state.position, half
        if entity.id not in self._mesh_bounds:
            # Asset origins can be at a chair's feet or a table's corner. Bound the
            # visible vertices in body space, including MuJoCo's mesh centering.
            low, high = np.full(3, np.inf), np.full(3, -np.inf)
            for geom, owner in self._built.geom_entities.items():
                if owner != entity.id or self.model.geom_group[geom] not in (0, 1, 2):
                    continue
                if self.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                mesh = self.model.geom_dataid[geom]
                start = self.model.mesh_vertadr[mesh]
                vertices = self.model.mesh_vert[start : start + self.model.mesh_vertnum[mesh]]
                matrix = np.zeros(9)
                mujoco.mju_quat2Mat(matrix, self.model.geom_quat[geom])
                points = vertices @ matrix.reshape(3, 3).T + self.model.geom_pos[geom]
                low = np.minimum(low, points.min(axis=0))
                high = np.maximum(high, points.max(axis=0))
            self._mesh_bounds[entity.id] = (
                ((low + high) / 2, (high - low) / 2) if np.isfinite(low[0]) else (np.zeros(3), half)
            )
        midpoint, half = self._mesh_bounds[entity.id]
        matrix = np.zeros(9)
        mujoco.mju_quat2Mat(matrix, np.array(state.quaternion))
        return matrix.reshape(3, 3) @ midpoint + state.position, half

    def _decorations(self) -> list:
        extra = []
        if self.show_grid:
            for index in range(-20, 21):
                value = index / 2
                color = (0.2, 0.22, 0.25) if index % 2 else (0.25, 0.27, 0.3)
                extra.append(line((-10, value, 0.02), (10, value, 0.02), color))
                extra.append(line((value, -10, 0.02), (value, 10, 0.02), color))
            extra.append(line((-10, 0, 0.025), (10, 0, 0.025), (0.43, 0.24, 0.26), 2))
            extra.append(line((0, -10, 0.025), (0, 10, 0.025), (0.27, 0.4, 0.34), 2))
        for camera in self._built.definition.cameras:
            # Lines from each scene camera along the edges of what it sees, with a tick on
            # the side that is up in its image.
            index = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, f"camera/{camera.id}")
            if index < 0:
                continue
            origin = self.data.cam_xpos[index]
            rotation = self.data.cam_xmat[index].reshape(3, 3)
            depth = 0.35
            high = depth * np.tan(np.radians(camera.fovy) / 2)
            wide = high * camera.width / camera.height
            corners = [
                origin + rotation @ np.array((x * wide, y * high, -depth))
                for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
            color = (0.45, 0.85, 0.5)
            for number, corner in enumerate(corners):
                extra.append(line(origin, corner, color))
                extra.append(line(corner, corners[(number + 1) % 4], color))
            top = (corners[2] + corners[3]) / 2
            extra.append(line(top, top + rotation @ np.array((0, high * 0.5, 0)), color))
        entity, state = self.object_state(self._latest, self.selected_id)
        outlined = self.highlight and entity is not None and state is not None
        if outlined and entity.shape not in ("plane", "robot"):
            center, half = self._object_bounds(entity, state)
            rotation = np.zeros(9)
            mujoco.mju_quat2Mat(rotation, np.array(state.quaternion))
            extra.append(outline_box(center, half * 1.04, rotation, (0.38, 0.64, 1)))
        return extra

    # --- input -----------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self._last_mouse = event.position()
        self._press_mouse = event.position()

    def mouseMoveEvent(self, event) -> None:
        if self._built is None or not event.buttons() & (
            Qt.MouseButton.MiddleButton | Qt.MouseButton.RightButton
        ):
            return
        delta = event.position() - self._last_mouse
        self._last_mouse = event.position()
        action = (
            mujoco.mjtMouse.mjMOUSE_MOVE_H
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        )
        mujoco.mjv_moveCamera(
            self.model,
            action,
            delta.x() / max(self.height(), 1),
            delta.y() / max(self.height(), 1),
            self.camera,
        )
        self._dirty = True

    def mouseReleaseEvent(self, event) -> None:
        if self._built is None or event.button() != Qt.MouseButton.LeftButton:
            return
        if (event.position() - self._press_mouse).manhattanLength() > 4:
            return
        point = np.zeros(3)
        geom, flex, skin = (np.array([-1], dtype=np.int32) for _ in range(3))
        mujoco.mjv_updateCamera(self.model, self.data, self.camera, self.scene)
        mujoco.mjv_select(
            self.model,
            self.data,
            self.options,
            self.width() / max(self.height(), 1),
            event.position().x() / max(self.width(), 1),
            1 - event.position().y() / max(self.height(), 1),
            self.scene,
            point,
            geom,
            flex,
            skin,
        )
        if geom[0] >= 0:
            entity_id = hit_object(self._built, self.data, int(geom[0]), point)
            if entity_id:
                self.selected.emit(entity_id)

    def wheelEvent(self, event) -> None:
        if self._built is None:
            return
        mujoco.mjv_moveCamera(
            self.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -event.angleDelta().y() / 1200, self.camera
        )
        self._dirty = True

    def keyPressEvent(self, event) -> None:
        if not event.modifiers() and not event.isAutoRepeat():
            self.key_pressed.emit(event.key())
        else:
            super().keyPressEvent(event)


def create_scene_view(snapshot: Snapshot, assets=None) -> SceneView:
    """The editor's view of a scene: MuJoCo's own renderer."""
    return SceneView(snapshot, assets)
