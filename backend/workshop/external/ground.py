"""Sculpted ground as heightfields.

MuJoCo collides convex shapes, and a convex hull around hills fills their valleys: robots
would walk on air over every hollow. CoACD can cut a large terrain into pieces, but only
a few coarse ones, after many minutes. MuJoCo's heightfield is ground as heights on a
grid: one exact shape that contacts, rays and a robot's height scan all see.

A connected part of a colliding object becomes ground when it is large, not flat, and its
upward faces cover its footprint once, as sculpted, displaced or scanned terrain does: a
hollow under an overhang or a cave would need a second layer and stays with the convex
shapes. `workshop_ground` on an object (or a parent) forces the choice either way.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

import numpy as np

from ..meshes import grid_heights
from ..scene import HEIGHTFIELD_LEVELS, MAX_HEIGHTFIELD_SAMPLES, HeightField, TriangleMesh

# Ground is at least this long on both sides and covers at least GROUND_AREA m².
GROUND_SIDE = 2.0
GROUND_AREA = 16.0
# Faces whose normal rises more than this count as ground facing up (85° slopes).
UP = 0.08
# Ground within this of a plane stays with the convex shapes, which are exact for it.
FLAT = 0.02
# Two upward surfaces this far apart over one spot are two layers: a cave or an overhang.
LAYER_GAP = 0.1
# Share of the footprint that may have a second layer (pebbles joined to the ground).
LAYERED = 0.02
# Grid spacing: no finer than MIN_SPACING, and coarse enough that a scene's heightfields
# hold at most MAX_SCENE_SAMPLES heights together. mujoco_warp keeps at most 50 touching
# heightfield prisms per object, two per cell: at 10 cm a half-meter crate rests on 50
# where at 5 cm it touched 200 and sank (physics builds coarsen the grid further for
# bigger movable objects; geometry.add_heightfield). mjlab's rough terrain uses 10 cm.
MIN_SPACING = 0.1
MAX_SCENE_SAMPLES = MAX_HEIGHTFIELD_SAMPLES
MAX_SIDE = 4096
# Holes in the ground up to this many samples across take the height around them.
CRACK = 2
# Coarse grid used to decide whether a part is ground.
CHECK_SAMPLES = 40_000
# The shape drawn for a heightfield part when its render files are missing.
PROXY_SIDE = 33
PROXY_DEPTH = 0.1
WELD = 1e-5


@dataclass(frozen=True)
class Ground:
    """One heightfield in world coordinates: heights[row, column] at
    x = x0 + column * spacing_x and y = y0 + row * spacing_y."""

    x0: float
    y0: float
    spacing_x: float
    spacing_y: float
    heights: np.ndarray
    # Share of the grid outside the ground's own faces, filled at its lowest height.
    outside: float = 0.0

    @property
    def shape(self):
        return self.heights.shape

    @property
    def bounds(self):
        rows, columns = self.heights.shape
        return (
            (self.x0, self.y0),
            (self.x0 + (columns - 1) * self.spacing_x, self.y0 + (rows - 1) * self.spacing_y),
        )

    def field(self, origin=(0.0, 0.0, 0.0)) -> HeightField:
        """The portable heightfield, centered relative to `origin` (an entity's position)."""
        (x0, y0), (x1, y1) = self.bounds
        low, high = float(self.heights.min()), float(self.heights.max())
        rise = max(high - low, 1e-3)
        levels = np.rint((self.heights - low) / rise * HEIGHTFIELD_LEVELS).astype("<u2")
        if levels.max() != HEIGHTFIELD_LEVELS:  # A perfectly flat grid.
            levels.flat[0] = HEIGHTFIELD_LEVELS
        return HeightField(
            center=(
                (x0 + x1) / 2 - origin[0],
                (y0 + y1) / 2 - origin[1],
                low - origin[2],
            ),
            half_size=((x1 - x0) / 2, (y1 - y0) / 2),
            rows=self.heights.shape[0],
            columns=self.heights.shape[1],
            rise=rise,
            heights=base64.b64encode(levels.tobytes()).decode(),
        )

    def at(self, x, y):
        """Heights at world points, interpolated as MuJoCo's triangles do; NaN outside."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        rows, columns = self.heights.shape
        u = (x - self.x0) / self.spacing_x
        v = (y - self.y0) / self.spacing_y
        inside = (u >= -1e-9) & (u <= columns - 1 + 1e-9) & (v >= -1e-9) & (v <= rows - 1 + 1e-9)
        z = grid_heights(self.heights, u, v)
        return np.where(inside, z, np.nan)

    def slope(self, x, y):
        """The upward share of the ground's normal at world points (1 on level ground)."""
        dx, dy = self.spacing_x, self.spacing_y
        gx = (self.at(np.asarray(x) + dx / 2, y) - self.at(np.asarray(x) - dx / 2, y)) / dx
        gy = (self.at(x, np.asarray(y) + dy / 2) - self.at(x, np.asarray(y) - dy / 2)) / dy
        return 1 / np.sqrt(1 + gx * gx + gy * gy)

    def split(self, axis):
        """Two halves of the grid sharing the middle line of samples."""
        rows, columns = self.heights.shape
        if axis == 0:
            middle = columns // 2
            return (
                Ground(
                    self.x0,
                    self.y0,
                    self.spacing_x,
                    self.spacing_y,
                    self.heights[:, : middle + 1],
                    self.outside,
                ),
                Ground(
                    self.x0 + middle * self.spacing_x,
                    self.y0,
                    self.spacing_x,
                    self.spacing_y,
                    self.heights[:, middle:],
                    self.outside,
                ),
            )
        middle = rows // 2
        return (
            Ground(
                self.x0,
                self.y0,
                self.spacing_x,
                self.spacing_y,
                self.heights[: middle + 1],
                self.outside,
            ),
            Ground(
                self.x0,
                self.y0 + middle * self.spacing_y,
                self.spacing_x,
                self.spacing_y,
                self.heights[middle:],
                self.outside,
            ),
        )

    def proxy(self, origin=(0.0, 0.0, 0.0)) -> TriangleMesh:
        """A coarse closed solid of the ground, drawn if its render files are missing."""
        rows, columns = self.heights.shape
        r = np.unique(np.linspace(0, rows - 1, min(rows, PROXY_SIDE)).round().astype(int))
        c = np.unique(np.linspace(0, columns - 1, min(columns, PROXY_SIDE)).round().astype(int))
        top = self.heights[np.ix_(r, c)]
        xs = self.x0 + c * self.spacing_x - origin[0]
        ys = self.y0 + r * self.spacing_y - origin[1]
        gx, gy = np.meshgrid(xs, ys)
        bottom = float(self.heights.min()) - PROXY_DEPTH - origin[2]
        upper = np.column_stack([gx.ravel(), gy.ravel(), top.ravel() - origin[2]])
        lower = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, bottom)])
        return closed_grid(upper, lower, len(r), len(c))


def closed_grid(upper, lower, rows, columns):
    """A watertight solid between two grids of the same layout, wound outward."""
    index = np.arange(rows * columns).reshape(rows, columns)
    a, b = index[:-1, :-1].ravel(), index[:-1, 1:].ravel()
    c, d = index[1:, 1:].ravel(), index[1:, :-1].ravel()
    top = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    offset = rows * columns
    bottom = top[:, ::-1] + offset
    ring = np.concatenate([index[0, :], index[1:, -1], index[-1, -2::-1], index[-2:0:-1, 0]])
    following = np.roll(ring, -1)
    sides = np.concatenate(
        [
            np.column_stack([ring, ring + offset, following + offset]),
            np.column_stack([ring, following + offset, following]),
        ]
    )
    return TriangleMesh(
        vertices=np.vstack([upper, lower]).tolist(),
        faces=np.concatenate([top, bottom, sides]).tolist(),
    )


def rasterize(triangles, x0, y0, spacing_x, spacing_y, columns, rows, chunk=1 << 22):
    """For each grid point, the highest and the second-highest (at least LAYER_GAP lower)
    triangle above it, as (top, second) arrays of shape (rows, columns), NaN where none."""
    top = np.full(rows * columns, -np.inf)
    hits = []
    tri = np.asarray(triangles, dtype=np.float64)
    if not len(tri):
        empty = np.full((rows, columns), np.nan)
        return empty, empty.copy()
    low, high = tri[:, :, :2].min(axis=1), tri[:, :, :2].max(axis=1)
    c0 = np.clip(np.ceil((low[:, 0] - x0) / spacing_x - 1e-9), 0, columns).astype(np.int64)
    c1 = np.clip(np.floor((high[:, 0] - x0) / spacing_x + 1e-9), -1, columns - 1).astype(np.int64)
    r0 = np.clip(np.ceil((low[:, 1] - y0) / spacing_y - 1e-9), 0, rows).astype(np.int64)
    r1 = np.clip(np.floor((high[:, 1] - y0) / spacing_y + 1e-9), -1, rows - 1).astype(np.int64)
    width, height = np.maximum(c1 - c0 + 1, 0), np.maximum(r1 - r0 + 1, 0)
    counts = width * height
    order = np.flatnonzero(counts)
    start = 0
    while start < len(order):
        # Chunks of at most `chunk` candidate points (a lone huge triangle may exceed it).
        total = np.cumsum(counts[order[start:]])
        stop = start + max(1, int(np.searchsorted(total, chunk, side="right")))
        batch = order[start:stop]
        start = stop
        n = counts[batch]
        owner = np.repeat(np.arange(len(batch)), n)
        local = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        w = width[batch][owner]
        column = c0[batch][owner] + local % w
        row = r0[batch][owner] + local // w
        px = x0 + column * spacing_x
        py = y0 + row * spacing_y
        t = tri[batch][owner]
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = (t[:, k].T for k in range(3))
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        good = np.abs(det) > 1e-12
        det = np.where(good, det, 1.0)
        l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / det
        l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / det
        l3 = 1 - l1 - l2
        eps = -1e-7
        inside = good & (l1 >= eps) & (l2 >= eps) & (l3 >= eps)
        z = l1 * az + l2 * bz + l3 * cz
        cell = (row * columns + column)[inside]
        z = z[inside]
        np.maximum.at(top, cell, z)
        hits.append((cell, z))
    second = np.full(rows * columns, -np.inf)
    for cell, z in hits:
        lower = z < top[cell] - LAYER_GAP
        np.maximum.at(second, cell[lower], z[lower])
    top = np.where(np.isfinite(top), top, np.nan).reshape(rows, columns)
    second = np.where(np.isfinite(second), second, np.nan).reshape(rows, columns)
    return top, second


def face_components(positions):
    """Connected parts of a triangle soup (T, 3, 3): each triangle's part number."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    corners = positions.reshape(-1, 3)
    keys = np.round(corners / WELD).astype(np.int64)
    _, vertex = np.unique(keys, axis=0, return_inverse=True)
    vertex = vertex.reshape(-1, 3)
    count = len(positions)
    faces = np.repeat(np.arange(count), 3)
    graph = coo_matrix(
        (np.ones(len(faces)), (faces, vertex.ravel() + count)),
        shape=(count + int(vertex.max()) + 1,) * 2,
    )
    _, labels = connected_components(graph, directed=False)
    return labels[:count]


def upward(positions):
    """Triangles facing up, by their normal's vertical share."""
    normals = np.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0])
    length = np.linalg.norm(normals, axis=1)
    return normals[:, 2] > UP * np.maximum(length, 1e-12)


def is_ground(positions):
    """Whether one connected part (T, 3, 3) is ground for a heightfield."""
    up = upward(positions)
    if not up.any():
        return False
    top = positions[up]
    low, high = top.reshape(-1, 3).min(axis=0), top.reshape(-1, 3).max(axis=0)
    size = high - low
    if min(size[0], size[1]) < GROUND_SIDE or size[0] * size[1] < GROUND_AREA:
        return False
    # Within FLAT of one plane: the convex shapes already are exact.
    points = top.reshape(-1, 3)
    design = np.column_stack([points[:, :2] - low[:2], np.ones(len(points))])
    solution, *_ = np.linalg.lstsq(design, points[:, 2], rcond=None)
    if np.abs(design @ solution - points[:, 2]).max() <= FLAT:
        return False
    spacing = max(np.sqrt(size[0] * size[1] / CHECK_SAMPLES), 1e-3)
    columns = int(size[0] / spacing) + 1
    rows = int(size[1] / spacing) + 1
    top_z, second = rasterize(top, low[0], low[1], spacing, spacing, columns, rows)
    covered = np.isfinite(top_z)
    return bool(covered.any() and np.isfinite(second).sum() <= LAYERED * covered.sum())


def spacing_for(areas):
    """Grid spacing that keeps every ground's samples within the scene's budget."""
    total = float(sum(areas))
    return max(MIN_SPACING, np.sqrt(total / MAX_SCENE_SAMPLES) * 1.02)


def build_ground(positions, spacing):
    """A ground's heightfield from its triangles (T, 3, 3) in world coordinates."""
    from scipy.ndimage import distance_transform_edt

    up = positions[upward(positions)]
    corners = up.reshape(-1, 3)
    low, high = corners.min(axis=0), corners.max(axis=0)
    columns = min(MAX_SIDE, max(2, int(np.ceil((high[0] - low[0]) / spacing)) + 1))
    rows = min(MAX_SIDE, max(2, int(np.ceil((high[1] - low[1]) / spacing)) + 1))
    spacing_x = max((high[0] - low[0]) / (columns - 1), 1e-6)
    spacing_y = max((high[1] - low[1]) / (rows - 1), 1e-6)
    top, _ = rasterize(up, low[0], low[1], spacing_x, spacing_y, columns, rows)
    missing = ~np.isfinite(top)
    outside = float(missing.mean())
    if missing.all():
        raise ValueError("The ground has no upward faces to stand on.")
    if missing.any():
        distance, (nearest_r, nearest_c) = distance_transform_edt(missing, return_indices=True)
        lowest = float(np.nanmin(top))
        filled = top[nearest_r, nearest_c]
        # Cracks between faces take the height around them; open ground beyond the
        # mesh's outline lies at its lowest height.
        top = np.where(missing, np.where(distance <= CRACK, filled, lowest), top)
    return Ground(float(low[0]), float(low[1]), spacing_x, spacing_y, top, outside)


def big_enough(size):
    return min(size[0], size[1]) >= GROUND_SIDE and size[0] * size[1] >= GROUND_AREA


def find_grounds(positions, forced=None):
    """Split an object's triangles (T, 3, 3) into ground and the rest: a list of triangle
    index arrays, one per ground, and the indices that stay convex shapes. `forced`
    (the object's `workshop_ground`) makes all of it one ground, or none."""
    everything = np.arange(len(positions))
    corners = positions.reshape(-1, 3)
    if forced is False or not len(positions):
        return [], everything
    if forced:
        if not upward(positions).any():
            raise ValueError("An object tagged workshop_ground has no faces facing up.")
        return [everything], np.empty(0, dtype=np.int64)
    if not big_enough(corners.max(axis=0) - corners.min(axis=0)):
        return [], everything
    labels = face_components(positions)
    order = np.argsort(labels, kind="stable")
    starts = np.flatnonzero(np.diff(labels[order], prepend=-1))
    flat = positions[order].reshape(len(order), 9)
    low = np.minimum.reduceat(
        np.minimum(np.minimum(flat[:, 0:3], flat[:, 3:6]), flat[:, 6:9]), starts
    )
    high = np.maximum.reduceat(
        np.maximum(np.maximum(flat[:, 0:3], flat[:, 3:6]), flat[:, 6:9]), starts
    )
    grounds, rest = [], []
    for index, begin in enumerate(starts):
        rows = order[begin : starts[index + 1] if index + 1 < len(starts) else len(order)]
        if big_enough(high[index] - low[index]) and is_ground(positions[rows]):
            grounds.append(np.sort(rows))
        else:
            rest.append(rows)
    return grounds, np.sort(np.concatenate(rest)) if rest else np.empty(0, dtype=np.int64)


def column_heights(grounds, xs, ys):
    """Each grid point's ground height and how level it is, from all grounds (the highest
    where they overlap): (heights, level) arrays of shape (len(xs), len(ys)), NaN off ground."""
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    heights = np.full(gx.shape, np.nan)
    level = np.full(gx.shape, np.nan)
    for ground in grounds:
        z = ground.at(gx, gy)
        upper = np.isfinite(z) & ~(z <= heights)
        heights = np.where(upper, z, heights)
        level = np.where(upper, ground.slope(gx, gy), level)
    return heights, level
