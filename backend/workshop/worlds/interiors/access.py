"""Measure connected standing space from a physical door to the work positions."""

import math
from itertools import product

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, label
from scipy.spatial import ConvexHull

from ...scene import expanded
from ..compose import quaternion_matrix


def doorways(size, openings):
    """Center of a passable opening and its inward normal, using the room's wall frames."""
    x, y = (s / 2 for s in size)
    for wall, offset, width, height, sill, panes in openings:
        if sill or height < 1.8 or width < 0.65 or panes:
            continue
        yield {
            "+x": ((x, offset), (-1, 0)),
            "-x": ((-x, -offset), (1, 0)),
            "+y": ((offset, y), (0, -1)),
            "-y": ((-offset, -y), (0, 1)),
        }[wall]


def check_access(scene, size, entrance, approaches, width=0.65, threshold=None):
    """Rasterize collision footprints in the ankle-to-head band at 4 cm per cell."""
    cell = 0.04
    extent = np.array(size, dtype=float)
    # The extra band lets the disk pass through the physical jambs at the threshold.
    margin = 1.0
    origin = -extent / 2 - margin
    shape = np.ceil((extent + 2 * margin) / cell).astype(int)
    plan = Image.new("L", tuple(shape), 0)
    draw = ImageDraw.Draw(plan)

    def footprint(points):
        if points[:, 2].max() < 0.075 or points[:, 2].min() > 1.8:
            return
        xy = (points[:, :2] - origin) / cell
        hull = ConvexHull(xy)
        draw.polygon([tuple(point) for point in xy[hull.vertices]], fill=1)

    for entity in expanded(scene.entities):
        if entity.shape == "plane":
            continue
        rotation = quaternion_matrix(entity.quaternion)
        position = np.asarray(entity.position)
        if entity.mass:
            rotation = rotation @ quaternion_matrix(entity.tilt)
        if entity.shape == "mesh" and entity.mesh:
            for mesh in entity.mesh.colliders:
                footprint(np.asarray(mesh.vertices) @ rotation.T + position)
        elif entity.shape == "sphere":
            radius = entity.size[0]
            if position[2] + radius >= 0.075 and position[2] - radius <= 1.8:
                x, y = (position[:2] - origin) / cell
                r = radius / cell
                draw.ellipse((x - r, y - r, x + r, y + r), fill=1)
        else:
            corners = np.array(list(product((-1, 1), repeat=3))) * (np.array(entity.size) / 2)
            footprint(corners @ rotation.T + position)

    free = ~np.array(plan, dtype=bool)
    clearance = distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * cell
    # The extra diagonal guards against sampling a corner between two free cell centers.
    can_stand = clearance >= width / 2 + math.sqrt(2) * cell
    ys, xs = np.ogrid[: shape[1], : shape[0]]
    x = origin[0] + (xs + 0.5) * cell
    y = origin[1] + (ys + 0.5) * cell
    interior = (abs(x) < extent[0] / 2) & (abs(y) < extent[1] / 2)
    start_at = entrance
    if threshold is not None:
        (tx, ty), (nx, ny) = threshold
        normal = (x - tx) * nx + (y - ty) * ny
        lateral = (y - ty) * nx - (x - tx) * ny
        # Only the entry corridor is traversable outside. A route cannot leave the
        # building through a second door to bypass an obstruction in the interior.
        interior |= (abs(lateral) < width / 2) & (normal > -0.70) & (normal <= 0)
        start_at = (tx - 0.52 * nx, ty - 0.52 * ny)
    components, _ = label(can_stand & interior)

    def component(pos):
        i, j = np.floor((np.array(pos) - origin) / cell).astype(int)
        return int(components[j, i]) if 0 <= i < shape[0] and 0 <= j < shape[1] else 0

    start = component(start_at)
    entered = bool(start and component(entrance) == start)
    reachable = {
        name: bool(entered and component(pos) == start) for name, pos in approaches.items()
    }
    return {
        "ok": entered and all(reachable.values()),
        "width_m": width,
        "entrance": entrance,
        "threshold": threshold[0] if threshold else None,
        "approaches": approaches,
        "reachable": reachable,
    }
