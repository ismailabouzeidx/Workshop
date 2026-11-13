"""Where the editor captures what surfaces reflect: one probe per room.

A probe a meter above the first spawn captures the room the robot stands in. Each part
of the floor plan that probe cannot see (another room, behind a wall) gets a probe of
its own, placed where it sees the most of that part, so a kitchen reflects the kitchen
rather than the living room. Every floor-plan cell then names the probe it sees nearest;
the view gives each surface the probe of the cell in front of it. An open scene keeps
the one probe: its sky is what every surface reflects.

Rooms are read at probe height on the first spawn's level: a gallery above it shares
the probes below.
"""

import math
from collections import deque

from .previews import roofed
from .validation import Sightlines

PROBE_HEIGHT = 1.0  # Meters above the spawn point.
STEP = 0.5  # Floor-plan cell size, grown for big scenes to stay within MAX_CELLS.
MAX_CELLS = 4096
MAX_PROBES = 6
REACH = 12.0  # How far a probe's capture still stands for a surface.
# A part of the plan smaller than this many cells (a closet, a gap in a wall) gets no
# probe of its own.
MIN_ROOM = 8
# Where a new probe may stand, and the cells it is scored on seeing.
CANDIDATES, TARGETS = 48, 160


def spread(items, count):
    """At most `count` items, evenly spaced through the list."""
    if len(items) <= count:
        return list(items)
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def reflection_probes(entities, source):
    """{"points": probe positions, first above the spawn; "rooms": the floor plan as
    {"origin", "step", "nx", "ny", "cells"}, each cell the index of its probe, or None
    for an open scene with its one probe}."""
    sx, sy, sz = source.spawn_points[0]
    z = sz + PROBE_HEIGHT
    first = [float(sx), float(sy), float(z)]
    (x0, y0, z0), (x1, y1, _) = source.bounds
    floor = 0.0 if z0 <= 0 else z0
    # The probe world brings its own ground; robots and movable props are not rooms.
    static = [e for e in entities if not e.mass and e.shape not in ("robot", "plane")]
    if not roofed(_Asset(static), (sx, sy), floor):
        return {"points": [first], "rooms": None}
    step = max(STEP, math.sqrt((x1 - x0) * (y1 - y0) / MAX_CELLS))
    nx, ny = max(1, math.ceil((x1 - x0) / step)), max(1, math.ceil((y1 - y0) / step))
    sight = Sightlines(static, source)

    def center(cell):
        return (x0 + (cell % nx + 0.5) * step, y0 + (cell // nx + 0.5) * step, z)

    # Rooms are the open space under the roof: the air between a building's walls and
    # the scene's bounds is no room of its own.
    opened = [
        cell for cell in range(nx * ny) if sight.open(center(cell)) and sight.covered(center(cell))
    ]
    probes, owner, nearest = [first], {}, {}

    def cover(index):
        point = probes[index]
        for cell in opened:
            spot = center(cell)
            distance = math.dist(spot, point)
            if distance <= REACH and distance < nearest.get(cell, math.inf):
                if sight.sees(spot, point):
                    owner[cell], nearest[cell] = index, distance

    cover(0)
    while len(probes) < MAX_PROBES:
        left = [cell for cell in opened if cell not in owner]
        if len(left) < MIN_ROOM:
            break
        targets = [center(cell) for cell in spread(left, TARGETS)]

        def seen(cell):
            spot = center(cell)
            return sum(math.dist(spot, t) <= REACH and sight.sees(spot, t) for t in targets)

        probes.append(center(max(spread(left, CANDIDATES), key=seen)))
        cover(len(probes) - 1)
    if len(probes) == 1:
        return {"points": [first], "rooms": None}
    # Open cells no probe sees take the closest probe; cells inside walls take the room
    # of the open cell nearest them, though the view looks in front of a surface first.
    for cell in opened:
        if cell not in owner:
            owner[cell] = min(range(len(probes)), key=lambda i: math.dist(center(cell), probes[i]))
    cells = [-1] * (nx * ny)
    queue = deque(owner)
    for cell, index in owner.items():
        cells[cell] = index
    while queue:
        cell = queue.popleft()
        i, j = cell % nx, cell // nx
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if 0 <= i + di < nx and 0 <= j + dj < ny:
                other = (j + dj) * nx + i + di
                if cells[other] < 0:
                    cells[other] = cells[cell]
                    queue.append(other)
    return {
        "points": [[float(v) for v in p] for p in probes],
        "rooms": {
            "origin": [float(x0), float(y0)],
            "step": step,
            "nx": nx,
            "ny": ny,
            "cells": cells,
        },
    }


class _Asset:
    """The entities `roofed` reads, without a whole asset."""

    def __init__(self, entities):
        self.entities = entities
