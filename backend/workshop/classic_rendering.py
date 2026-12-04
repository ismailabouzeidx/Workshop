"""Draw Workshop frames through MuJoCo's classic OpenGL renderer."""

import mujoco
import numpy as np


class ClassicFrames:
    def __init__(self, model):
        import glfw
        from mujoco.glfw import GLContext

        self.model = model
        self._scene = mujoco.MjvScene(model, maxgeom=10000)
        self._gl = GLContext(1, 1)
        self._pixels = None
        try:
            self._gl.make_current()
            if not glfw.get_current_context():
                raise RuntimeError("MuJoCo could not open an OpenGL context. Check the GPU driver.")
            self._context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        except Exception:
            self._gl.free()
            raise

    def render(
        self, data, camera, size, *, fovy=None, option=None, perturb=None, extra=(), shadows=True
    ):
        width, height = (max(1, int(dimension)) for dimension in size)
        self._gl.make_current()
        if self._pixels is None or self._pixels.shape[:2] != (height, width):
            mujoco.mjr_resizeOffscreen(width, height, self._context)
            self._pixels = np.empty((height, width, 3), dtype=np.uint8)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._context)
        scene = self._scene
        settings = self.model.vis.global_
        previous_fovy = settings.fovy
        if fovy is not None:
            settings.fovy = fovy
        try:
            mujoco.mjv_updateScene(
                self.model,
                data,
                option or mujoco.MjvOption(),
                perturb or mujoco.MjvPerturb(),
                camera,
                mujoco.mjtCatBit.mjCAT_ALL,
                scene,
            )
        finally:
            settings.fovy = previous_fovy

        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
        for decoration in extra:
            if scene.ngeom >= scene.maxgeom:
                break
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom,
                decoration.type,
                decoration.size,
                decoration.pos,
                decoration.mat.ravel(),
                decoration.rgba,
            )
            geom.category = decoration.category
            scene.ngeom += 1
        rect = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjr_render(rect, scene, self._context)
        mujoco.mjr_readPixels(self._pixels, None, rect, self._context)
        return np.ascontiguousarray(self._pixels[::-1])

    def close(self):
        if self._context is not None:
            self._gl.make_current()
            try:
                self._context.free()
            finally:
                self._context = None
                self._gl.free()
