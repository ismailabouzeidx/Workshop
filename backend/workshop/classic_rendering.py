"""Mac adapter for MuJoCo's classic offscreen renderer."""

import mujoco


class ClassicFrames:
    def __init__(self, model):
        self.model = model
        self._renderer = None

    def render(
        self, data, camera, size, *, fovy=None, option=None, perturb=None, extra=(), shadows=True
    ):
        from mujoco.rendering.classic.renderer import Renderer

        width, height = (max(1, int(dimension)) for dimension in size)
        renderer = self._renderer
        settings = self.model.vis.global_
        if renderer is None or (renderer.width, renderer.height) != (width, height):
            self.close()
            saved = settings.offwidth, settings.offheight
            settings.offwidth, settings.offheight = width, height
            try:
                renderer = self._renderer = Renderer(self.model, height=height, width=width)
            finally:
                settings.offwidth, settings.offheight = saved
        scene = renderer.scene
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
        return renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
