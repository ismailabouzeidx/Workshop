"""Static boxes lying flat on the ground, as floors: slabs too thin to stand apart from
the ground, and the floor height robots and task objects start on.

Feet sink up to about 2 cm into the ground under a robot's weight (a Go2's sink 13 mm).
A slab on the ground whose top is lower than this gives each foot two floors at once,
and mujoco_warp's solver then returns NaN: an agent's 4 mm football pitch made 0.3% of
training steps blow up, and the policy learned nothing. A thicker floor is sound, and
whatever starts over it starts on its top rather than inside it.
"""

SLAB = 0.03
# Flat boxes on the ground count as floor up to this high: mats and platforms, not
# walls, posts or tables.
FLOOR = 0.3


def rows(quaternion):
    """The rotation matrix of a wxyz quaternion, by rows."""
    w, x, y, z = quaternion
    n = w * w + x * x + y * y + z * z
    return (
        (1 - 2 * (y * y + z * z) / n, 2 * (x * y - w * z) / n, 2 * (x * z + w * y) / n),
        (2 * (x * y + w * z) / n, 1 - 2 * (x * x + z * z) / n, 2 * (y * z - w * x) / n),
        (2 * (x * z - w * y) / n, 2 * (y * z + w * x) / n, 1 - 2 * (x * x + y * y) / n),
    )


def lying(scene):
    """Static boxes resting on the ground, with the height of their top and rotation."""
    for e in scene.entities:
        if e.shape != "box" or e.mass:
            continue
        matrix = rows(e.quaternion)
        # How far the box reaches up and down from its center: world z in box axes,
        # weighing each half size.
        reach = sum(abs(axis) * size / 2 for axis, size in zip(matrix[2], e.size, strict=True))
        if e.position[2] - reach <= 0.005:
            yield e, e.position[2] + reach, matrix


def thin_slabs(scene):
    """Static boxes lying on the ground whose top a standing foot would sink past."""
    return [(e.id, top) for e, top, _ in lying(scene) if 0 < top < SLAB]


def floor_under(scene, x, y):
    """The floor's height at (x, y): the top of a flat box lying on the ground there, up
    to FLOOR high, or the ground's 0."""
    tops = [0.0]
    for e, top, matrix in lying(scene):
        if top > FLOOR or abs(matrix[2][2]) < 0.99:
            continue
        dx, dy = x - e.position[0], y - e.position[1]
        # The point in the box's own horizontal axes: inside when within its half sizes.
        across = matrix[0][0] * dx + matrix[1][0] * dy, matrix[0][1] * dx + matrix[1][1] * dy
        if all(abs(d) <= size / 2 for d, size in zip(across, e.size[:2], strict=True)):
            tops.append(top)
    return max(tops)
