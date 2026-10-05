"""Outline visible robot meshes in screen space without changing render/physics poses."""

from enum import IntEnum

import mujoco
import numpy as np
from PySide6.QtOpenGL import QOpenGLFunctions_2_1


class GL(IntEnum):
    ALL_ATTRIB_BITS = 0xFFFFF
    STENCIL_BUFFER_BIT = 0x0400
    STENCIL_TEST = 0x0B90
    LIGHTING = 0x0B50
    TEXTURE_2D = 0x0DE1
    TEXTURE_CUBE_MAP = 0x8513
    MODELVIEW = 0x1700
    ALWAYS = 0x0207
    NOTEQUAL = 0x0205
    KEEP = 0x1E00
    REPLACE = 0x1E01


class MeshOutline:
    """Use MuJoCo's mesh display lists and camera matrices in the current context.

    First mark visible selected pixels in the stencil. Draw the same meshes with
    small viewport offsets, excluding that interior. Depth testing keeps the
    border behind foreground objects; no GPU readback or pose inflation is needed.
    """

    def __init__(self):
        self.gl = QOpenGLFunctions_2_1()
        if not self.gl.initializeOpenGLFunctions():
            raise RuntimeError("Selection outlines require compatibility OpenGL 2.1")

    def draw(self, scene, renderer, owners: dict[int, str], selected_id: str, rect, scale):
        meshes = [
            geom
            for geom in scene.geoms[: scene.ngeom]
            if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM
            and geom.type == mujoco.mjtGeom.mjGEOM_MESH
            and owners.get(geom.objid) == selected_id
        ]
        if not meshes:
            return
        gl = self.gl
        gl.glPushAttrib(GL.ALL_ATTRIB_BITS)
        gl.glMatrixMode(GL.MODELVIEW)
        try:
            gl.glDisable(GL.LIGHTING)
            gl.glDisable(GL.TEXTURE_2D)
            gl.glDisable(GL.TEXTURE_CUBE_MAP)
            gl.glEnable(GL.STENCIL_TEST)
            gl.glStencilMask(0xFF)
            gl.glClearStencil(0)
            gl.glClear(GL.STENCIL_BUFFER_BIT)
            gl.glDepthMask(False)
            gl.glColorMask(False, False, False, False)
            gl.glStencilFunc(GL.ALWAYS, 1, 0xFF)
            gl.glStencilOp(GL.KEEP, GL.KEEP, GL.REPLACE)
            self._meshes(meshes, renderer)

            gl.glColorMask(True, True, True, True)
            gl.glColor4f(1, 0.52, 0.13, 1)
            gl.glStencilFunc(GL.NOTEQUAL, 1, 0xFF)
            gl.glStencilOp(GL.KEEP, GL.KEEP, GL.KEEP)
            width = max(1, round(2 * scale))
            for dx, dy in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
                gl.glViewport(
                    rect.left + dx * width, rect.bottom + dy * width, rect.width, rect.height
                )
                self._meshes(meshes, renderer)
        finally:
            gl.glPopAttrib()

    def _meshes(self, meshes, renderer):
        gl = self.gl
        for geom in meshes:
            transform = np.eye(4, dtype=np.float32)
            transform[:3, :3] = geom.mat.reshape(3, 3)
            gl.glPushMatrix()
            # Match MuJoCo's transform operations exactly so the stencil pass
            # has the same depth as the visible mesh, including rounding.
            gl.glTranslatef(*geom.pos)
            gl.glMultMatrixf(transform.T.ravel())
            gl.glCallList(renderer.baseMesh + geom.dataid)
            gl.glPopMatrix()
