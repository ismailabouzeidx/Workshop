"""Native MuJoCo OpenGL view of snapshots; this model is never stepped."""

from itertools import product

import mujoco
import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtOpenGL import QOpenGLWindow

from ..geometry import add_geometry
from ..scene import Entity, Snapshot


class SceneView(QOpenGLWindow):
    selected = Signal(str)
    render_failed = Signal(str)
    key_pressed = Signal(int)

    def __init__(self, entities: tuple[Entity, ...]):
        super().__init__()
        spec = mujoco.MjSpec()
        spec.visual.global_.fovy = 45
        spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
        spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
        spec.add_texture(
            name="background",
            type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
            rgb1=[0.24, 0.24, 0.24],
            width=64,
            height=384,
        )
        self._addresses: dict[str, int] = {}
        for entity in entities:
            if entity.mass:
                body = spec.worldbody.add_body(
                    name=entity.id, pos=entity.position, quat=entity.quaternion
                )
                body.add_freejoint(name=f"{entity.id}/root")
                add_geometry(body, entity, name=entity.id)
            else:
                add_geometry(spec.worldbody, entity, name=entity.id)
        self.model = spec.compile()
        # Keep the editor grid unobstructed, like Blender's solid viewport. The
        # ground still exists in the render model for picking and in mjlab for
        # collisions; only its appearance in this view is transparent.
        for entity in entities:
            if entity.shape == "plane":
                self.model.geom_rgba[self.model.geom(entity.id).id, 3] = 0
        self.data = mujoco.MjData(self.model)
        for entity in entities:
            if entity.mass:
                self._addresses[entity.id] = int(
                    self.model.jnt_qposadr[self.model.joint(f"{entity.id}/root").id]
                )
        self.scene = mujoco.MjvScene(self.model, maxgeom=512)
        self.options = mujoco.MjvOption()
        self.camera = mujoco.MjvCamera()
        self._renderer = None
        self._failed = False
        self.entities = entities
        self.selected_id = "cube"
        self.show_grid = True
        self._last_mouse = QPointF()
        self._press_mouse = QPointF()
        self.reset_camera()
        mujoco.mj_kinematics(self.model, self.data)

    def apply_snapshot(self, snapshot: Snapshot) -> None:
        self.entities = snapshot.entities
        self.data.time = snapshot.time
        for entity in snapshot.entities:
            address = self._addresses.get(entity.id)
            if address is not None:
                self.data.qpos[address : address + 7] = (*entity.position, *entity.quaternion)
                mujoco.mju_normalize4(self.data.qpos[address + 3 : address + 7])
        mujoco.mj_kinematics(self.model, self.data)
        self.update()

    def set_selection(self, entity_id: str) -> None:
        self.selected_id = entity_id
        self.update()

    def reset_camera(self) -> None:
        self.camera.lookat[:] = (0, 0, 1)
        self.camera.distance = 7
        self.camera.azimuth = 120
        self.camera.elevation = -24
        self.update()

    def frame_selection(self) -> None:
        entity = next((item for item in self.entities if item.id == self.selected_id), None)
        if entity is not None:
            self.camera.lookat[:] = entity.position
            self.camera.distance = 5 if entity.shape == "plane" else max(entity.size) * 5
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
            mujoco.mjr_render(rect, self.scene, self._renderer)
            selected = next(
                (entity.name for entity in self.entities if entity.id == self.selected_id), ""
            )
            projection = "Orthographic" if self.camera.orthographic else "Perspective"
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                rect,
                f"User {projection}\n{selected}",
                "",
                self._renderer,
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
            color = (0.34, 0.34, 0.34) if index % 2 else (0.39, 0.39, 0.39)
            self._line((-10, value, 0.003), (10, value, 0.003), color)
            self._line((value, -10, 0.003), (value, 10, 0.003), color)
        self._line((-10, 0, 0.006), (10, 0, 0.006), (0.58, 0.22, 0.22), 1.5)
        self._line((0, -10, 0.006), (0, 10, 0.006), (0.3, 0.5, 0.28), 1.5)

    def _selection_outline(self) -> None:
        entity = next((item for item in self.entities if item.id == self.selected_id), None)
        if entity is None or entity.shape == "plane":
            return
        half = np.array(entity.size) * (1.04 if entity.shape == "sphere" else 0.52)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, np.array(entity.quaternion))
        rotation = rotation.reshape(3, 3)
        corners = list(product((-1, 1), repeat=3))
        for index, left in enumerate(corners):
            for right in corners[index + 1 :]:
                if sum(a != b for a, b in zip(left, right, strict=True)) == 1:
                    start = rotation @ (np.array(left) * half) + entity.position
                    end = rotation @ (np.array(right) * half) + entity.position
                    self._line(start, end, (1, 0.52, 0.13), 1.7)

    def mousePressEvent(self, event) -> None:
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
            self.selected.emit(self.model.geom(int(geom[0])).name)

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
        if self._renderer is not None:
            self.makeCurrent()
            self._renderer.free()
            self._renderer = None
            self.doneCurrent()
