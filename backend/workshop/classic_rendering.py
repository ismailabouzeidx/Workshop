"""Draw Workshop frames through MuJoCo's classic OpenGL renderer."""

import sys

import mujoco
import numpy as np


class MacGLContext:
    """An offscreen Apple context owned by the thread drawing the scene."""

    def __init__(self):
        import ctypes

        from mujoco.cgl import cgl

        self._cgl = cgl
        self._context = cgl.CGLContextObj()
        attributes = cgl.CGLPixelFormatAttribute
        legacy = (attributes.CGLPFAOpenGLProfile, cgl.CGLOpenGLProfile.CGLOGLPVersion_Legacy)
        # Virtual Macs can expose a software pixel format only.
        for flags in ((attributes.CGLPFAAccelerated, *legacy, 0), (*legacy, 0)):
            pixel_format, count = cgl.CGLPixelFormatObj(), cgl.GLint()
            try:
                cgl.CGLChoosePixelFormat(
                    (ctypes.c_int * len(flags))(*flags),
                    ctypes.byref(pixel_format),
                    ctypes.byref(count),
                )
                if pixel_format and count.value:
                    cgl.CGLCreateContext(pixel_format, 0, ctypes.byref(self._context))
                    if self._context:
                        return
            except cgl.CGLError:
                continue
            finally:
                if pixel_format:
                    cgl.CGLReleasePixelFormat(pixel_format)
        raise RuntimeError("macOS could not create a hardware or software OpenGL context.")

    def make_current(self):
        self._cgl.CGLSetCurrentContext(self._context)

    def free(self):
        self._cgl.CGLSetCurrentContext(None)
        self._cgl.CGLReleaseContext(self._context)


class ClassicFrames:
    def __init__(self, model):
        self.model = model
        self._scene = mujoco.MjvScene(model, maxgeom=10000)
        if sys.platform == "darwin":
            self._gl = MacGLContext()
        elif sys.platform == "win32":
            from mujoco.glfw import GLContext

            self._gl = GLContext(1, 1)
        else:
            from mujoco.rendering.classic.gl_context import GLContext

            self._gl = GLContext(0, 0)
        self._pixels = None
        try:
            self._gl.make_current()
            if sys.platform == "win32":
                import glfw

                if not glfw.get_current_context():
                    raise RuntimeError(
                        "MuJoCo could not open an OpenGL context. Check the GPU driver."
                    )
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
