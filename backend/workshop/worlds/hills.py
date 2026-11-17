"""Rolling hills around a world's flat middle, so the ground meets the sky photo at a
horizon of real ground rather than a straight seam where a flat plane ends.

The hills are one heightfield (MuJoCo's exact ground shape, external.ground), textured like
any surface. Inside `clear` they lie just below the ground plane, which stays the floor
robots and things stand on; beyond it they rise smoothly into hills of fractal noise.
"""

import json

import numpy as np

from ..external.ground import Ground
from ..meshes import MAX_REACH
from ..scene import EntityDefinition, MeshGeometry
from .compose import appearances, collider, credits, finish, matter_for, mean_color

# Samples along each side of the grid.
SAMPLES = 257
# Meters the hills lie below the ground plane inside the clear middle.
SUNK = 0.3
# The noise's features in meters, with their share of the height.
FEATURES = ((48.0, 1.0), (22.0, 0.45), (9.0, 0.2))


def heights(reach, clear, height, seed, samples=SAMPLES):
    """The grid's axis and its heights: below the plane within `clear` of the middle,
    then rising over as far again into hills up to `height`."""
    from scipy.ndimage import map_coordinates

    rng = np.random.default_rng(seed)
    axis = np.linspace(-reach, reach, samples)
    x, y = np.meshgrid(axis, axis)
    noise = np.zeros_like(x)
    for size, share in FEATURES:
        cells = max(2, int(2 * reach / size) + 2)
        coarse = rng.random((cells, cells))
        scale = (cells - 1) / (2 * reach)
        # A coarse random grid smoothly resampled: value noise of this feature size.
        noise += share * map_coordinates(
            coarse, [(y + reach) * scale, (x + reach) * scale], order=3, mode="nearest"
        )
    noise = (noise - noise.min()) / max(float(np.ptp(noise)), 1e-9)
    t = np.clip((np.hypot(x, y) - clear) / max(10.0, clear), 0.0, 1.0)
    rise = t * t * (3 - 2 * t)
    return axis, rise * height * (0.3 + 0.7 * noise) - (1 - rise) * SUNK


def surface(axis, z, tile):
    """The visible hills as triangles split along each cell's diagonal as MuJoCo splits
    them, with smooth normals and texture coordinates `tile` meters apart. They are drawn no
    lower than just under the ground plane, which shows the flat middle, so the two meet
    without a seam; cells wholly under it are left out."""
    spacing = float(axis[1] - axis[0])
    # Just under the plane where they are below it, so their edge hides beneath it rather
    # than showing the grid's steps.
    shown = np.maximum(z, -0.01)
    gy, gx = np.gradient(shown, spacing)
    normal = np.dstack([-gx, -gy, np.ones_like(z)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    x, y = np.meshgrid(axis, axis)
    points = np.dstack([x, y, shown])
    corners = np.maximum.reduce([z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]])
    rows, columns = np.nonzero(corners > -0.005)
    a = (rows, columns)
    b = (rows, columns + 1)
    c = (rows + 1, columns + 1)
    d = (rows + 1, columns)
    triangles = np.concatenate(
        [
            np.stack([points[a], points[b], points[c]], 1),
            np.stack([points[a], points[c], points[d]], 1),
        ]
    )
    normals = np.concatenate(
        [
            np.stack([normal[a], normal[b], normal[c]], 1),
            np.stack([normal[a], normal[c], normal[d]], 1),
        ]
    )
    return triangles, normals, triangles[..., :2] / tile


def hills_entity(
    store,
    entity_id,
    look_value,
    *,
    center=(0.0, 0.0),
    clear=15.0,
    height=6.0,
    reach=90.0,
    seed=0,
    tile=None,
    matter=None,
):
    """Hills around `center` as a static heightfield entity covered in `look_value` (a
    fetched ground texture or a paint)."""
    look = finish(look_value, tile, matter)
    axis, z = heights(reach, clear, height, seed)
    spacing = float(axis[1] - axis[0])
    field = Ground(-reach, -reach, spacing, spacing, z).field()
    size = getattr(look, "tile", None) or 4.0
    triangles, normals, uvs = surface(axis, z, size)
    rendered = appearances(store, look, triangles, normals, uvs)
    # Shown only where the textures are missing, and kept within the reach meshes may have;
    # the heightfield is what collides.
    side = min(reach, MAX_REACH / 2)
    proxy = collider([[x, y, h] for x in (-side, side) for y in (-side, side) for h in (-SUNK, 0)])
    return EntityDefinition(
        id=entity_id,
        name="Hills",
        label="hills",
        shape="mesh",
        size=(2 * reach, 2 * reach, max(float(np.ptp(z)), 0.01)),
        position=(float(center[0]), float(center[1]), 0.0),
        color=mean_color(look),
        mass=0,
        mesh=MeshGeometry(visual=proxy, colliders=(), heightfield=field, surfaces=tuple(rendered)),
        friction=matter_for(look).friction,
        source="hills",
        credit=credits([look]),
        recipe=json.dumps(
            {
                "hills": {"clear": clear, "height": height, "reach": reach, "seed": seed},
                "surfaces": {"ground": look_value},
                "tile": tile,
            }
        ),
    )
