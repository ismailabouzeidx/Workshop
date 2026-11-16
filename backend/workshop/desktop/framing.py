"""Where a view's camera stands so that what it frames is in sight.

The free camera orbits what it looks at; in a warehouse or a house its orbit can put it behind
a rack or inside a wall. MuJoCo's own rays, cast from the framed entity toward each way the
camera could stand, measure how far each way is clear, and the camera takes the clear way
nearest the one it had.
"""

import mujoco
import numpy as np

AZIMUTHS = np.arange(0.0, 360.0, 15.0)
ELEVATIONS = np.array([-15.0, -25.0, -35.0, -45.0, -55.0, -65.0])
# Kept between the camera and what blocks it, so the near plane clips nothing in front.
MARGIN = 0.15
# A way at least this share as clear as the clearest is good enough; the nearest one wins.
ENOUGH = 0.85


def forward(azimuth, elevation):
    """MuJoCo's free-camera view direction for these angles, in degrees."""
    a, e = np.radians(azimuth), np.radians(elevation)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=-1)


def clearance(model, data, root, size, center, ways, distance):
    """How far the camera can stand from `center` along each of `ways` (unit vectors toward
    the camera), up to `distance`, before anything but the entity whose free joint starts
    at qpos `root` comes between them. Rays leave from the entity's middle, top, bottom
    and sides, so a rack that hides half of it counts."""
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    scratch.qpos[root + 2] -= 1e4  # The framed entity itself blocks nothing.
    mujoco.mj_kinematics(model, scratch)
    half = 0.4 * np.asarray(size, dtype=float)
    side = max(half[0], half[1])
    offsets = [(0, 0, 0), (0, 0, half[2]), (0, 0, -half[2])]
    offsets += [(side, 0, 0), (-side, 0, 0), (0, side, 0), (0, -side, 0)]
    flat = np.ascontiguousarray(ways, dtype=float).ravel()
    n, cutoff = len(flat) // 3, float(distance)
    clear = np.full(n, cutoff)
    geoms = np.zeros(n, dtype=np.int32)
    hits = np.zeros(n)
    for offset in offsets:
        point = np.asarray(center, dtype=float) + offset
        mujoco.mj_multiRay(model, scratch, point, flat, None, 1, -1, geoms, hits, None, n, cutoff)
        clear = np.minimum(clear, np.where(hits < 0, np.inf, hits - MARGIN))
    return np.maximum(clear, 0.0)


def keep_in_sight(model, data, root, size, camera, *, search=True) -> None:
    """Move `camera` (lookat, distance, azimuth, elevation) to the clear way nearest its
    own, at most its distance away, when something blocks its view of the entity. With
    `search` False only a blocked view moves, so a camera that follows keeps the user's
    orbit while it can. A camera that no way shows from farther than the entity is long
    stays where it is."""
    center = np.array(camera.lookat, dtype=float)
    distance = float(camera.distance)
    own = forward(camera.azimuth, camera.elevation)
    if not search and clearance(model, data, root, size, center, [-own], distance)[0] >= (
        ENOUGH * distance
    ):
        return
    azimuths, elevations = np.meshgrid(AZIMUTHS, ELEVATIONS)
    azimuths = np.concatenate([[camera.azimuth], azimuths.ravel()])
    elevations = np.concatenate([[camera.elevation], elevations.ravel()])
    looks = forward(azimuths, elevations)
    clear = clearance(model, data, root, size, center, -looks, distance)
    best = clear.max()
    if best < min(distance, max(size)):
        return
    good = np.flatnonzero(clear >= ENOUGH * best)
    pick = good[np.argmax(looks[good] @ own)]
    if pick:
        camera.azimuth = float(azimuths[pick])
        camera.elevation = float(elevations[pick])
    if clear[pick] < distance:
        camera.distance = float(clear[pick])


def clear_of(model, data, camera, skip) -> None:
    """Move `camera` to the clear way nearest its own when something more than `skip` from
    its lookat hides the lookat: an arm stays where it is bolted, so its own links lie
    within `skip` and the rays start past them. A camera with no clear way keeps its own,
    nearer."""
    center = np.array(camera.lookat, dtype=float)
    distance = float(camera.distance)
    azimuths, elevations = np.meshgrid(AZIMUTHS, ELEVATIONS)
    azimuths = np.concatenate([[camera.azimuth], azimuths.ravel()])
    elevations = np.concatenate([[camera.elevation], elevations.ravel()])
    looks = forward(azimuths, elevations)
    clear = np.full(len(looks), distance)
    geom = np.zeros(1, dtype=np.int32)
    # What is drawn hides (groups 0-2), not collision shapes or decorations.
    groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    for index, look in enumerate(looks):
        way = -look
        hit = mujoco.mj_ray(model, data, center + way * skip, way, groups, 1, -1, geom)
        if 0 <= hit < distance - skip:
            clear[index] = max(skip + hit - MARGIN, 0.0)
    good = np.flatnonzero(clear >= ENOUGH * clear.max())
    pick = good[np.argmax(looks[good] @ looks[0])]
    camera.azimuth = float(azimuths[pick])
    camera.elevation = float(elevations[pick])
    camera.distance = float(min(distance, clear[pick]))
