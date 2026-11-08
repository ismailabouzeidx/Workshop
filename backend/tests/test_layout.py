"""Layout judgements from a scene export: what floats, overlaps, sinks or strays."""

import numpy as np
from workshop.external.importer import layout_report


def box(center, size):
    """Twelve triangles of an axis-aligned box, as the sandbox exports them."""
    low = np.asarray(center, float) - np.asarray(size, float) / 2
    high = low + np.asarray(size, float)

    def corner(i):
        return [
            high[0] if i & 1 else low[0],
            high[1] if i & 2 else low[1],
            high[2] if i & 4 else low[2],
        ]

    faces = [
        (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
        (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
    ]  # fmt: skip
    return np.array([[corner(i) for i in face] for face in faces])


def export(objects):
    """A scene description and geometry arrays from (name, root, asset, center, size)."""
    instances, positions, owners = [], [], []
    for index, (name, root, asset, center, size) in enumerate(objects):
        triangles = box(center, size)
        instances.append({"name": name, "root": root, "asset": asset, "triangles": 12})
        positions.append(triangles)
        owners.append(np.full(len(triangles), index))
    return {"instances": instances}, {
        "positions": np.concatenate(positions),
        "instances": np.concatenate(owners),
    }


def test_layout_reports_floating_sunk_overlapping_and_stray_props():
    scene, geometry = export(
        [
            ("floor", "floor", None, (0, 0, -0.1), (8, 8, 0.2)),
            ("wall", "wall", None, (4.1, 0, 1.35), (0.2, 8, 2.7)),
            # A crate on the floor, its lid as a second part of the same placed model.
            ("crate_body", "crate_a", "crate", (1, 1, 0.25), (0.5, 0.5, 0.5)),
            ("crate_lid", "crate_a", "crate", (1, 1, 0.52), (0.5, 0.5, 0.04)),
            ("lamp", "lamp", "lamp", (1, 1, 0.74), (0.2, 0.2, 0.4)),  # On the crate.
            ("crate_b", "crate_b", "crate", (-2, 1, 0.65), (0.5, 0.5, 0.5)),  # Floats.
            ("crate_c", "crate_c", "crate", (1.1, 1.1, 0.25), (0.5, 0.5, 0.5)),  # In crate_a.
            ("crate_d", "crate_d", "crate", (6, 0, 0.25), (0.5, 0.5, 0.5)),  # Off the floor.
            ("barrel", "barrel", "barrel", (-2, -2, 0.3), (0.6, 0.6, 0.9)),  # Sunk.
            ("rug", "rug", None, (0, -1, 0.005), (2, 1.5, 0.01)),
            ("chair", "chair", "chair", (0, -1, 0.45), (0.5, 0.5, 0.9)),  # On the rug.
            ("frame", "frame", "frame", (3.97, 2, 1.5), (0.05, 0.6, 0.4)),  # Hung on the wall.
            ("lintel", "lintel", None, (4.1, -2, 2.45), (0.2, 1.2, 0.5)),  # Over a doorway.
            ("pegboard", "pegboard", None, (3.97, -1, 1.5), (0.02, 1.0, 0.8)),  # On the wall.
            ("hammer", "hammer", "hammer", (3.94, -1, 1.4), (0.04, 0.1, 0.3)),  # On the pegboard.
            ("ceiling", "ceiling", None, (0, 0, 2.825), (8, 8, 0.25)),
            ("lamp_hung", "lamp_hung", "lamp", (-1, 2, 2.4), (0.3, 0.3, 0.6)),  # Hangs from it.
            ("strip", "strip", "light", (2, 2, 2.72), (1.2, 0.2, 0.1)),  # Set into it.
            (
                "frame_off",
                "frame_off",
                "frame",
                (3.925, 0.5, 1.5),
                (0.05, 0.6, 0.4),
            ),  # Off the wall.
        ]
    )
    report = layout_report(scene, geometry)
    assert report.floor_z == 0 and report.models == 7 and report.placements == 12
    assert report.primitives == 6  # Floor, wall, rug, lintel, pegboard and ceiling.
    assert report.floating == (
        "crate_b floats 0.40 m above floor",
        "frame_off floats 1.30 m above floor, 0.05 m off wall",
    )
    assert report.sunk == ("barrel is sunk 0.15 m into the floor",)
    assert report.overlapping == ("crate_a and crate_c overlap (64% of the smaller)",)
    assert report.outside == ("crate_d stands outside the floor",)
    assert report.heaviest[0] == "crate: 60 triangles" and len(report.heaviest) == 6
    assert len(report.lines()) == 5  # Frame, lintel, pegboard, hammer and lamps are held or hung.


def test_layout_without_a_floor_or_models_judges_nothing():
    scene, geometry = export([("rock", "rock", None, (0, 0, 0.5), (1, 1, 1))])
    report = layout_report(scene, geometry)
    assert report.floor_z is None and report.lines() == () and report.primitives == 1
    assert report.heaviest == ("rock: 12 triangles",)
