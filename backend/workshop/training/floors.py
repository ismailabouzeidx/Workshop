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


def boxes(scene):
    """Static boxes with the heights of their bottom and top, and their rotation."""
    for e in scene.entities:
        if e.shape != "box" or e.mass:
            continue
        matrix = rows(e.quaternion)
        # How far the box reaches up and down from its center: world z in box axes,
        # weighing each half size.
        reach = sum(abs(axis) * size / 2 for axis, size in zip(matrix[2], e.size, strict=True))
        yield e, e.position[2] - reach, e.position[2] + reach, matrix


def covers(e, matrix, x, y):
    """Whether a flat box's footprint covers (x, y)."""
    dx, dy = x - e.position[0], y - e.position[1]
    # The point in the box's own horizontal axes: inside when within its half sizes.
    across = matrix[0][0] * dx + matrix[1][0] * dy, matrix[0][1] * dx + matrix[1][1] * dy
    return all(abs(d) <= size / 2 for d, size in zip(across, e.size[:2], strict=True))


def floors_at(scene, x, y):
    """The flat boxes lying on the ground at (x, y), up to FLOOR high, with their tops."""
    for e, bottom, top, matrix in boxes(scene):
        if bottom > 0.005 or top > FLOOR or abs(matrix[2][2]) < 0.99:
            continue
        if covers(e, matrix, x, y):
            yield e, top


def floor_under(scene, x, y):
    """The floor's height at (x, y): the top of a flat box lying on the ground there or of
    a model or structure's floor up to FLOOR high (a room's floor, a rug, a platform), or
    the ground's 0."""
    from ..worlds.compose import support_height

    boxes_top = max((top for _, top in floors_at(scene, x, y)), default=0.0)
    return max(boxes_top, support_height(scene.entities, x, y, below=FLOOR))


def support_under(scene, x, y, below):
    """The top of the highest static thing under (x, y) that lies below `below`: a flat
    box, a model or a structure (not a ceiling), or the ground's 0. Tables and counters
    count, as they hold what an arm works with."""
    from ..worlds.compose import support_height

    tops = (
        top
        for e, _, top, matrix in boxes(scene)
        if abs(matrix[2][2]) >= 0.99 and top <= below + 1e-6 and covers(e, matrix, x, y)
    )
    return max(max(tops, default=0.0), support_height(scene.entities, x, y, below=below))


def thin_slabs(scene):
    """Static boxes too thin to stand apart from what they lie on, the ground or a floor:
    each with what it lies on and how thick it is."""
    found = []
    for e, bottom, top, matrix in boxes(scene):
        if bottom <= 0.005:
            if 0 < top < SLAB:
                found.append((e.id, "the ground", top))
        elif top - bottom < SLAB and abs(matrix[2][2]) >= 0.99:
            under = [
                f for f, f_top in floors_at(scene, *e.position[:2]) if abs(bottom - f_top) <= 0.005
            ]
            if under:
                found.append((e.id, f"'{under[0].id}'", top - bottom))
    return found
