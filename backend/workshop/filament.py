"""MuJoCo frame rendering and scene decorations.

The editor's view, live training, replays, the agent's looks and videos all come from here, so
they look alike. Filament frames use MuJoCo Studio's own scene object, which reads the
model's lights, materials and `filament.*` settings and draws MuJoCo's decorations, so a frame
looks as MuJoCo Studio would draw it. macOS uses MuJoCo's classic renderer, which Windows
also offers as an option. Renderer objects belong to the thread that made them and must
be closed there.
"""

import os
import sys

import mujoco
import numpy as np
from mujoco import mjrf
from mujoco.rendering.filament.renderer import Renderer, View
from mujoco.studio import native_viewer_cc

from .classic_rendering import ClassicFrames

# The model's sizes, so a free camera frames it as MuJoCo's own viewers do.
DEFAULT_FOVY = 45.0


def free_camera(eye, target) -> mujoco.MjvCamera:
    """MuJoCo's free camera at `eye`, looking at `target`."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    offset = target - eye
    distance = float(np.linalg.norm(offset)) or 1.0
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = target
    camera.distance = distance
    camera.azimuth = float(np.degrees(np.arctan2(offset[1], offset[0])))
    camera.elevation = float(np.degrees(np.arcsin(offset[2] / distance)))
    return camera


class FilamentFrames:
    """Frames of one compiled model; make another for another model."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self._context = mjrf.Context(
            mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL)
        )
        self._renderer = Renderer(self._context)
        self._scene = native_viewer_cc.ModelScene(
            self._context, self._renderer.scene("scene"), model
        )
        self._pixels = None

    def render(
        self,
        data: mujoco.MjData,
        camera: mujoco.MjvCamera,
        size: tuple[int, int],
        *,
        fovy: float | None = None,
        option: mujoco.MjvOption | None = None,
        perturb: mujoco.MjvPerturb | None = None,
        extra=(),
        shadows: bool = True,
    ) -> np.ndarray:
        """An RGB frame (height, width, 3) of `data` from `camera`, `size` (width, height);
        `extra` holds decoration geoms (lines, outlines) drawn into the scene."""
        width, height = max(1, int(size[0])), max(1, int(size[1]))
        if self._pixels is None or self._pixels.shape[:2] != (height, width):
            self._pixels = np.zeros((height, width, 3), np.uint8)
            self._renderer.target("frame", self._pixels)
        self._scene.sync(
            width,
            height,
            self.model,
            data,
            perturb or mujoco.MjvPerturb(),
            camera,
            option or mujoco.MjvOption(),
            list(extra),
        )
        self._renderer.render(
            [
                View(
                    scene="scene",
                    target="frame",
                    camera=self._camera(data, camera, width, height, fovy),
                    shadows=shadows,
                )
            ]
        )
        return self._pixels

    def _camera(self, data, camera, width, height, fovy):
        """MuJoCo's camera with the frustum this frame's shape needs."""
        gl = mujoco.mjv_camera2GLCamera(self.model, data, camera)
        if camera.orthographic:
            half = camera.distance * np.tan(np.radians(fovy or self.model.vis.global_.fovy) / 2)
            return mjrf.Camera(
                orthographic=True,
                pos=gl.pos,
                forward=gl.forward,
                up=gl.up,
                frustum_near=gl.frustum_near,
                frustum_far=gl.frustum_far,
                frustum_bottom=-half,
                frustum_top=half,
                frustum_center=0.0,
                frustum_width=half * width / height,
            )
        half = gl.frustum_near * np.tan(np.radians(fovy or self.model.vis.global_.fovy) / 2)
        return mjrf.Camera(
            pos=gl.pos,
            forward=gl.forward,
            up=gl.up,
            frustum_near=gl.frustum_near,
            frustum_far=gl.frustum_far,
            frustum_bottom=-half,
            frustum_top=half,
            frustum_center=0.0,
            frustum_width=half * width / height,
        )

    def close(self) -> None:
        """Free the GPU resources, on the thread that made them."""
        self._scene = None
        self._renderer = None
        self._context = None
        self._pixels = None


if sys.platform == "darwin" or (
    sys.platform == "win32" and os.environ.get("WORKSHOP_WINDOWS_RENDERER") == "classic"
):
    Frames = ClassicFrames
else:
    Frames = FilamentFrames


def line(start, end, color, width=1.5) -> mujoco.MjvGeom:
    """A decoration line from `start` to `end` in world coordinates."""
    geom = mujoco.MjvGeom()
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_LINE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        np.array([*color, 1], dtype=np.float32),
    )
    mujoco.mjv_connector(
        geom, mujoco.mjtGeom.mjGEOM_LINE, width, np.asarray(start, float), np.asarray(end, float)
    )
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    return geom


def outline_box(center, half_size, rotation, color) -> mujoco.MjvGeom:
    """A decoration box's edges: an object's selection outline."""
    geom = mujoco.MjvGeom()
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_LINEBOX,
        np.asarray(half_size, float),
        np.asarray(center, float),
        np.asarray(rotation, float).ravel(),
        np.array([*color, 1], dtype=np.float32),
    )
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    return geom
