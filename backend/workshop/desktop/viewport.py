"""Native MuJoCo OpenGL view of snapshots; this model is never stepped."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import mujoco
import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from ..scene import Snapshot
from .render_model import RenderModel, compile_render_model
from .selection import MeshOutline


class SceneView(QOpenGLWidget):
    selected = Signal(str)
    render_failed = Signal(str)
    key_pressed = Signal(int)
    model_changed = Signal()
    _model_ready = Signal(object, str, int)

    def __init__(self, snapshot: Snapshot):
        super().__init__()
        self.setMinimumSize(400, 250)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._latest = snapshot
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workshop-render")
        self._closing = False
        self._loading_version = None
        self._model_ready.connect(self._accept_model)
        self._built = compile_render_model(snapshot.scene)
        self.model = self._built.model
        self.data = mujoco.MjData(self.model)
        self.scene = mujoco.MjvScene(self.model, maxgeom=1024)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3] = 0  # Hide collision proxies, retain visual meshes.
        self.options.geomgroup[5] = 0  # Imported collision hulls remain available to terrain rays.
        self.camera = mujoco.MjvCamera()
        self._renderer = None
        self._mesh_outline = None
        self._failed = False
        self.entities = snapshot.scene.entities
        self.states = snapshot.entities
        self.selected_id = "cube"
        self.show_grid = True
        self._last_mouse = QPointF()
        self._press_mouse = QPointF()
        self.reset_camera()
        self.apply_snapshot(snapshot)

    @property
    def loading(self) -> bool:
        return self._built.definition.version != self._latest.scene.version

    def apply_snapshot(self, snapshot: Snapshot) -> None:
        self._latest = snapshot
        if snapshot.scene.version != self._built.definition.version:
            if self._loading_version != snapshot.scene.version:
                self._loading_version = snapshot.scene.version
                future = self._executor.submit(compile_render_model, snapshot.scene)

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
            address = self._built.roots.get(entity.id)
            if address is not None:
                self.data.qpos[address : address + 7] = (*entity.position, *entity.quaternion)
                mujoco.mju_normalize4(self.data.qpos[address + 3 : address + 7])
                addresses = self._built.joints[entity.id]
                for joint in entity.joints:
                    self.data.qpos[addresses[joint.name]] = joint.position
        mujoco.mj_kinematics(self.model, self.data)
        self.update()

    def _accept_model(self, built: RenderModel | None, error: str, version: int) -> None:
        if version != self._latest.scene.version:
            return  # A newer scene arrived while this one compiled.
        if error:
            self._failed = True
            self.render_failed.emit(error)
            return
        has_context = self.isValid()
        if has_context:
            self.makeCurrent()
        if self._renderer is not None:
            self._renderer.free()
            self._renderer = None
        self._built = built
        self.model = built.model
        self.data = mujoco.MjData(self.model)
        self.scene = mujoco.MjvScene(self.model, maxgeom=1024)
        try:
            if has_context:
                self._renderer = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_100)
            self._failed = False
        except Exception as exception:
            self._renderer = None
            self._failed = True
            self.render_failed.emit(str(exception))
        finally:
            if has_context:
                self.doneCurrent()
        self.apply_snapshot(self._latest)
        self.model_changed.emit()

    def set_selection(self, entity_id: str) -> None:
        self.selected_id = entity_id
        self.update()

    def reset_camera(self) -> None:
        self.camera.lookat[:] = (0, 0, 1)
        self.camera.distance = 7
        self.camera.azimuth = 120
        self.camera.elevation = -24
        if self._failed:
            self._failed = False
            if self.loading:
                self._loading_version = None
                self.apply_snapshot(self._latest)
            elif self.isValid():
                self.makeCurrent()
                if self._renderer is not None:
                    self._renderer.free()
                    self._renderer = None
                self.initializeGL()
                self.doneCurrent()
                if not self._failed:
                    self.model_changed.emit()
        self.update()

    def frame_selection(self) -> None:
        entity = next((item for item in self.entities if item.id == self.selected_id), None)
        state = next((item for item in self.states if item.id == self.selected_id), None)
        if entity is not None and state is not None:
            self.camera.lookat[:] = state.position
            self.camera.distance = (
                5
                if entity.shape == "plane"
                else max(entity.size) * (3 if entity.shape == "robot" else 5)
            )
            self.update()

    def set_orthographic(self, enabled: bool) -> None:
        self.camera.orthographic = enabled
        self.update()

    def set_grid(self, enabled: bool) -> None:
        self.show_grid = enabled
        self.update()

    def initializeGL(self) -> None:
        try:
            self._renderer = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_100)
            self._mesh_outline = MeshOutline()
            self.context().aboutToBeDestroyed.connect(self.release)
        except Exception as error:
            self._failed = True
            self.render_failed.emit(str(error))

    def paintGL(self) -> None:
        if self._renderer is None or self._failed:
            return
        try:
            mujoco.mjv_updateScene(
                self.model,
                self.data,
                self.options,
                None,
                self.camera,
                mujoco.mjtCatBit.mjCAT_ALL,
                self.scene,
            )
            self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            self.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            self.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = False
            if self.show_grid:
                self._grid()
            self._selection_outline()
            scale = self.devicePixelRatio()
            rect = mujoco.MjrRect(0, 0, int(self.width() * scale), int(self.height() * scale))
            # MjrContext creation can bind framebuffer 0. Qt owns this widget's
            # framebuffer and replaces it on resize, so bind its current ID.
            self.context().functions().glBindFramebuffer(0x8D40, self.defaultFramebufferObject())
            mujoco.mjr_render(rect, self.scene, self._renderer)
            # MuJoCo restores its window framebuffer on return. The outline
            # and Qt composition must continue in the widget's framebuffer.
            self.context().functions().glBindFramebuffer(0x8D40, self.defaultFramebufferObject())
            if any(item.id == self.selected_id and item.shape == "robot" for item in self.entities):
                self._mesh_outline.draw(
                    self.scene,
                    self._renderer,
                    self._built.geom_entities,
                    self.selected_id,
                    rect,
                    scale,
                )
        except Exception as error:
            self._failed = True
            self.render_failed.emit(str(error))

    def _line(self, start, end, color, width=1) -> None:
        if self.scene.ngeom >= self.scene.maxgeom:
            return
        geom = self.scene.geoms[self.scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_LINE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array([*color, 1], dtype=np.float32),
        )
        mujoco.mjv_connector(
            geom, mujoco.mjtGeom.mjGEOM_LINE, width, np.array(start), np.array(end)
        )
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR
        geom.objtype = mujoco.mjtObj.mjOBJ_UNKNOWN
        geom.objid = -1
        self.scene.ngeom += 1

    def _grid(self) -> None:
        for index in range(-20, 21):
            value = index / 2
            color = (0.2, 0.22, 0.25) if index % 2 else (0.25, 0.27, 0.3)
            self._line((-10, value, 0.02), (10, value, 0.02), color)
            self._line((value, -10, 0.02), (value, 10, 0.02), color)
        self._line((-10, 0, 0.025), (10, 0, 0.025), (0.43, 0.24, 0.26), 1.2)
        self._line((0, -10, 0.025), (0, 10, 0.025), (0.27, 0.4, 0.34), 1.2)

    def _selection_outline(self) -> None:
        entity = next((item for item in self.entities if item.id == self.selected_id), None)
        state = next((item for item in self.states if item.id == self.selected_id), None)
        if entity is None or state is None or entity.shape in ("plane", "robot"):
            return
        half = np.array(entity.size) * (1.04 if entity.shape == "sphere" else 0.52)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, np.array(state.quaternion))
        rotation = rotation.reshape(3, 3)
        corners = list(product((-1, 1), repeat=3))
        for index, left in enumerate(corners):
            for right in corners[index + 1 :]:
                if sum(a != b for a, b in zip(left, right, strict=True)) == 1:
                    start = rotation @ (np.array(left) * half) + state.position
                    end = rotation @ (np.array(right) * half) + state.position
                    self._line(start, end, (1, 0.52, 0.13), 1.7)

    def mousePressEvent(self, event) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self._last_mouse = event.position()
        self._press_mouse = event.position()

    def mouseMoveEvent(self, event) -> None:
        if not event.buttons() & (Qt.MouseButton.MiddleButton | Qt.MouseButton.RightButton):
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
            self.scene,
            self.camera,
        )
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if (event.position() - self._press_mouse).manhattanLength() > 4:
            return
        point = np.zeros(3)
        geom, flex, skin = (np.array([-1], dtype=np.int32) for _ in range(3))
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
            entity_id = self._built.geom_entities.get(int(geom[0]))
            if entity_id:
                self.selected.emit(entity_id)

    def wheelEvent(self, event) -> None:
        mujoco.mjv_moveCamera(
            self.model,
            mujoco.mjtMouse.mjMOUSE_ZOOM,
            0,
            -event.angleDelta().y() / 1200,
            self.scene,
            self.camera,
        )
        self.update()

    def keyPressEvent(self, event) -> None:
        if not event.modifiers() and not event.isAutoRepeat():
            self.key_pressed.emit(event.key())
        else:
            super().keyPressEvent(event)

    def release(self) -> None:
        self._closing = True
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._mesh_outline = None
        if self._renderer is not None:
            self.makeCurrent()
            self._renderer.free()
            self._renderer = None
            self.doneCurrent()
