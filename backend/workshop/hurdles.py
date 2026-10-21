"""A hurdle course as one of mjlab's procedural terrain patches.

mjlab's generator builds terrain grids and moves robots between difficulty levels
(terrain_levels_vel), but none of its patches is a hurdle course: its obstacles are
scattered blocks a robot can walk around, and its nested rings stand over pits.
HurdlesTerrainCfg is a patch for that generator: square rings of bars around the
spawn point, so a robot walking off in any direction meets a bar every `spacing`
meters. The bars grow from the bottom to the top of `height_range` with difficulty,
and are as deep as the walking tasks' 0.1 m height scan is fine, so it always sees
them.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

FLOOR = (0.42, 0.45, 0.48, 1.0)
BAR = (0.92, 0.47, 0.16, 1.0)
# Bars stop this far inside the patch edge, so neighbouring patches never meet in a bar.
EDGE = 0.3


def rings(size, platform_width, spacing, bar_width):
    """Distances from the patch center to the near face of each ring of bars."""
    near, found = platform_width / 2, []
    while near + bar_width <= min(size) / 2 - EDGE:
        found.append(near)
        near += spacing
    return found


@dataclass(kw_only=True)
class HurdlesTerrainCfg(SubTerrainCfg):
    height_range: tuple[float, float] = (0.03, 0.12)
    bar_width: float = 0.1
    spacing: float = 1.2
    platform_width: float = 1.6
    floor_thickness: float = 0.2

    def height(self, difficulty):
        low, high = self.height_range
        return low + difficulty * (high - low)

    def function(self, difficulty, spec, rng):
        del rng  # The course is regular; only its height varies.
        body = spec.body("terrain")
        box = mujoco.mjtGeom.mjGEOM_BOX
        width, length = self.size
        floor = body.add_geom(
            type=box,
            size=(width / 2, length / 2, self.floor_thickness / 2),
            pos=(width / 2, length / 2, -self.floor_thickness / 2),
            rgba=FLOOR,
        )
        geometries = [TerrainGeometry(geom=floor, color=FLOOR)]
        height, bar = self.height(difficulty), self.bar_width
        cx, cy = width / 2, length / 2
        for near in rings(self.size, self.platform_width, self.spacing, bar):
            middle, reach = near + bar / 2, near + bar
            for sign in (-1, 1):
                # Bars blocking travel along x, then along y; together they close the ring.
                for size, pos in (
                    ((bar / 2, reach, height / 2), (cx + sign * middle, cy, height / 2)),
                    ((reach, bar / 2, height / 2), (cx, cy + sign * middle, height / 2)),
                ):
                    geom = body.add_geom(type=box, size=size, pos=pos, rgba=BAR)
                    geometries.append(TerrainGeometry(geom=geom, color=BAR))
        return TerrainOutput(origin=np.array((cx, cy, 0.0)), geometries=geometries)
