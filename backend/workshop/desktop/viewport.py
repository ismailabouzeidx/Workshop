"""Native MuJoCo OpenGL view of snapshots; this model is never stepped."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import mujoco
import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from ..render_look import focus_shadows, scene_flags
from ..scene import Snapshot
from .framing import keep_in_sight
from .render_model import RenderModel, compile_render_model, geom_capacity
from .selection import MeshOutline

GL_FRAMEBUFFER = 0x8D40
GL_READ_FRAMEBUFFER = 0x8CA8
GL_DRAW_FRAMEBUFFER = 0x8CA9
GL_COLOR = 0x4000
GL_NEAREST = 0x2600
GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE_MAX_ANISOTROPY = 0x84FE


class SceneView(QOpenGLWidget):
    selected = Signal(str)
    render_failed = Signal(str)
    key_pressed = Signal(int)
    model_changed = Signal()
    _model_ready = Signal(object, str, int)

    def __init__(self, snapshot: Snapshot, assets=None):
        super().__init__()
        surface = QSurfaceFormat.defaultFormat()
        # MuJoCo multisamples offscreen; this widget only displays the result.
        surface.setSamples(0)
        self.setFormat(surface)
        self.setMinimumSize(400, 250)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._latest = snapshot
        self.assets = assets
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workshop-render")
        self._closing = False
        self._loading_version = None
        self._model_ready.connect(self._accept_model)
        self._built = compile_render_model(snapshot.scene, assets)
        self.model = self._built.model
        self.data = mujoco.MjData(self.model)
        self.scene = mujoco.MjvScene(self.model, maxgeom=geom_capacity(self.model))
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3] = 0  # Hide collision proxies, retain visual meshes.
        self.options.geomgroup[5] = 0  # Imported collision hulls remain available to terrain rays.
        self.options.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = True  # Show where cameras look.
        self.camera = mujoco.MjvCamera()
        self._renderer = None
        self._mesh_outline = None
        self._failed = False
        self.entities = snapshot.scene.entities
        self.states = snapshot.entities
        self.selected_id = "cube"
        self.show_grid = False
        self.show_shadows = True
        self._last_mouse = QPointF()
        self._press_mouse = QPointF()
        self.reset_camera()
        self.apply_snapshot(snapshot)

    @property
    def missing_appearance(self) -> tuple[str, ...]:
        return self._built.missing

    @property
    def definition(self):
        """The scene the viewport currently draws."""
        return self._built.definition

    @property
    def loading(self) -> bool:
        return self._built.definition.version != self._latest.scene.version

    def apply_snapshot(self, snapshot: Snapshot) -> None:
        self._latest = snapshot
        if snapshot.scene.version != self._built.definition.version:
            # A released view (its window is closing) builds nothing more.
            if self._loading_version != snapshot.scene.version and not self._closing:
                self._loading_version = snapshot.scene.version
                future = self._executor.submit(compile_render_model, snapshot.scene, self.assets)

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
        # Kinematics alone leaves lights at the origin with no direction.
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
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
        self.scene = mujoco.MjvScene(self.model, maxgeom=geom_capacity(self.model))
        try:
            if has_context:
                self._renderer = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_100)
                self._sharpen_textures()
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
            root = self._built.roots.get(entity.id)
            if root is not None:
                keep_in_sight(self.model, self.data, root, entity.size, self.camera)
            self.update()

    def follow(self, position) -> None:
        """Keep the camera on the selected entity, now at `position`; when the scenery comes
        between them, the camera swings to the nearest clear view."""
        self.camera.lookat[:] = position
        entity = next((item for item in self.entities if item.id == self.selected_id), None)
        root = self._built.roots.get(self.selected_id)
        if entity is not None and root is not None:
            keep_in_sight(self.model, self.data, root, entity.size, self.camera, search=False)
        self.update()

    def set_orthographic(self, enabled: bool) -> None:
        self.camera.orthographic = enabled
        self.update()

    def set_grid(self, enabled: bool) -> None:
        self.show_grid = enabled
        self.update()

    def set_shadows(self, enabled: bool) -> None:
        self.show_shadows = enabled
        self.update()

    def initializeGL(self) -> None:
        try:
            self._renderer = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_100)
            self._sharpen_textures()
            self._mesh_outline = MeshOutline()
            # Qt recreates the context when the widget's top-level window changes (and
            # offscreen while showing); only the GL resources go with it, and the next
            # initializeGL rebuilds them. The render executor lives until release().
            self.context().aboutToBeDestroyed.connect(self._free_gl)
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
            scene_flags(self.scene, shadows=self.show_shadows)
            focus_shadows(
                self.scene,
                self._renderer,
                self.camera.lookat,
                self.camera.distance,
                self._built.baked,
            )
            if self.show_grid:
                self._grid()
            self._selection_outline()
            self._camera_frustums()
            scale = self.devicePixelRatio()
            rect = mujoco.MjrRect(0, 0, int(self.width() * scale), int(self.height() * scale))
            context = self._renderer
            if (context.offWidth, context.offHeight) != (rect.width, rect.height):
                mujoco.mjr_resizeOffscreen(rect.width, rect.height, context)
            # After its shadow pass MuJoCo rebinds window framebuffer 0, which is
            # not this widget's framebuffer. Render and outline in MuJoCo's own
            # multisampled buffer (its depth/stencil), then copy the finished image.
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, context)
            mujoco.mjr_render(rect, self.scene, context)
            if any(item.id == self.selected_id and item.shape == "robot" for item in self.entities):
                self._mesh_outline.draw(
                    self.scene,
                    context,
                    self._built.geom_entities,
                    self.selected_id,
                    rect,
                    scale,
                )
            self._present(rect)
        except Exception as error:
            self._failed = True
            self.render_failed.emit(str(error))

    def _sharpen_textures(self) -> None:
        """Anisotropic filtering keeps floors and walls sharp at grazing angles.

        MuJoCo builds mipmaps but leaves anisotropy off, so textured floors blur a few
        meters from the camera. Drivers clamp the request to what they support.
        """
        gl = self.context().functions()
        context = self._renderer
        for index in range(context.ntexture):
            if context.textureType[index] == mujoco.mjtTexture.mjTEXTURE_2D:
                gl.glBindTexture(GL_TEXTURE_2D, int(context.texture[index]))
                gl.glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY, 16.0)
        gl.glBindTexture(GL_TEXTURE_2D, 0)

    def _present(self, rect) -> None:
        gl = self.context().extraFunctions()
        context = self._renderer
        source = context.offFBO
        if context.offSamples:
            # Resolve samples between MuJoCo's own buffers, whose formats match.
            gl.glBindFramebuffer(GL_READ_FRAMEBUFFER, context.offFBO)
            gl.glBindFramebuffer(GL_DRAW_FRAMEBUFFER, context.offFBO_r)
            gl.glBlitFramebuffer(
                0, 0, rect.width, rect.height, 0, 0, rect.width, rect.height, GL_COLOR, GL_NEAREST
            )
            source = context.offFBO_r
        # Qt replaces this widget's framebuffer on resize, so bind its current ID.
        target = self.defaultFramebufferObject()
        gl.glBindFramebuffer(GL_READ_FRAMEBUFFER, source)
        gl.glBindFramebuffer(GL_DRAW_FRAMEBUFFER, target)
        gl.glBlitFramebuffer(
            0, 0, rect.width, rect.height, 0, 0, rect.width, rect.height, GL_COLOR, GL_NEAREST
        )
        gl.glBindFramebuffer(GL_FRAMEBUFFER, target)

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

    def _camera_frustums(self) -> None:
        """Lines from each scene camera along the edges of what it sees, with a tick
        on the side that is up in its image."""
        for camera in self._built.definition.cameras:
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
                self._line(origin, corner, color, 1.2)
                self._line(corner, corners[(number + 1) % 4], color, 1.2)
            top = (corners[2] + corners[3]) / 2
            self._line(top, top + rotation @ np.array((0, high * 0.5, 0)), color, 1.2)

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
        """The window is closing: stop building and free the GL resources."""
        self._closing = True
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._free_gl()

    def _free_gl(self) -> None:
        self._mesh_outline = None
        if self._renderer is not None:
            self.makeCurrent()
            self._renderer.free()
            self._renderer = None
            self.doneCurrent()


def create_scene_view(snapshot: Snapshot, assets=None):
    """The editor's view: three.js through Qt WebEngine, or MuJoCo's own OpenGL view when
    WORKSHOP_VIEWER=classic."""
    import os

    if os.environ.get("WORKSHOP_VIEWER", "").strip().lower() == "classic":
        return SceneView(snapshot, assets)
    from .display_view import DisplayView

    return DisplayView(snapshot, assets)
