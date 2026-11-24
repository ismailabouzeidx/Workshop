"""Furnished interiors whose activity takes place away from a stock counter."""

from dataclasses import dataclass

from workshop.scene import LightDefinition, SceneLook
from workshop.worlds.compose import contact_base
from workshop.worlds.structures import StructureSpec

from .fixtures import fixture, piece


@dataclass(frozen=True)
class InteriorBrief:
    name: str
    family: str
    task: str
    accent: str


INTERIORS = [
    InteriorBrief(
        "Neighborhood Screening Room", "theater", "Return the programs to the lobby tray", "#5f424a"
    ),
    InteriorBrief(
        "Geology Classroom", "classroom", "Gather specimens from the students' desks", "#3f625d"
    ),
    InteriorBrief("Chess Club", "dining", "Collect card decks after the tournament", "#5a5848"),
    InteriorBrief(
        "Sunday Breakfast Room", "dining", "Clear the cups to the service tray", "#6a7866"
    ),
    InteriorBrief(
        "Ceramics Gallery", "gallery", "Gather the samples beside the exhibited vessels", "#915c4f"
    ),
    InteriorBrief(
        "Local History Reading Room",
        "library",
        "Return requested volumes to the reading desk",
        "#505c4b",
    ),
    InteriorBrief(
        "Twin Guest Room", "bedroom", "Collect folded linens for the service tray", "#66798c"
    ),
    InteriorBrief(
        "Broadcast Listening Lounge",
        "lounge",
        "File the tapes after the listening session",
        "#766150",
    ),
]


def compose(b, project, sky):
    r = b.room
    family = r.family
    zone = (0, 0, 0)
    large = family in ("theater", "classroom", "dining", "gallery")
    w, d = (8.6, 7.2) if large else (7.8, 6.8)
    stone = family in ("gallery", "classroom")
    b.structure(
        "room",
        "room",
        StructureSpec(
            size=(w, d),
            height=3.15,
            ceiling=True,
            panel_height=0.78,
            openings=[
                dict(wall="-y", offset=-0.33, width=1.32, height=2.18),
                dict(wall="-x", offset=0.38, width=2.36, height=1.1, sill=1.28, panes=4),
                dict(wall="+x", offset=0.40, width=2.36, height=1.1, sill=1.28, panes=4),
            ],
        ),
        (0, 0, 0),
        0,
        dict(
            floor={"look": "rock_tile_floor_02" if stone else "acg_woodfloor012", "tile": 2.4},
            walls="#dfd8c6" if family != "theater" else "#a69a90",
            trim=r.accent,
            ceiling="#e6e2d8",
        ),
    )

    def place(id, kind, x, y, heading=0):
        return b.stock(id, kind, (x, y, heading), 0, 0, 0.01)

    def top(id, kind, table, x=0, y=0, *, mass=0, color=0):
        # All work surfaces here stand square to the room.
        return b.stock(
            id,
            kind,
            zone,
            table.position[0] + x,
            table.position[1] + y,
            table.position[2] + table.size[2] + (0.002 if mass else 0),
            0,
            color,
            mass,
            table.id,
        )

    if family in ("theater", "classroom"):
        desk = place("instructor", "metal_office_desk", 0, 2.65)
        top("teaching_aid", "microscope" if stone else "speaker", desk, -0.45)
        top("schedule", "binder_notebook", desk, 0.27)
        if family == "theater":
            b.structure(
                "screen",
                "sign",
                StructureSpec(
                    width=2.96,
                    height=1.2,
                    thickness=0.04,
                    sign=dict(
                        title="MATINEE",
                        lines=["LOCAL FILM SOCIETY", "Doors at 16.30"],
                        paper="#dedcd0",
                        ink="#454945",
                    ),
                ),
                (0, d / 2 - 0.10, 1.38),
                0,
                dict(frame="#383938"),
            )
            for row, y in enumerate((-1.63, -0.39, 0.85)):
                for col, x in enumerate((-2.79, -1.84, -0.89, 0.89, 1.84, 2.79)):
                    place(f"seat_{row}_{col}", "abo_B0746GYJJD", x, y, 180)
                side = place(f"programs_{row}", "side_table_01", 3.58, y)
                top(f"film_program_{row}", "map_folio", side, -0.11, mass=0.08)
                top(f"program_stack_{row}", "map_folio", side, 0.14, mass=0.08)
        else:
            for row, y in enumerate((-1.60, -0.04, 1.54)):
                for col, x in enumerate((-2.45, 0, 2.45)):
                    table = place(f"desk_{row}_{col}", "wooden_table_02", x, y)
                    place(f"chair_{row}_{col}", "dining_chair_02", x, y - 0.72, 180)
                    top(f"field_notes_{row}_{col}", "bound_book", table, -0.26, mass=0.11)
                    top(f"specimen_{row}_{col}", "stone_01", table, 0.16)
    elif family == "dining":
        chess = r.name == "Chess Club"
        for i, (x, y) in enumerate(
            [(-2.54, -1.25), (0, -1.25), (2.54, -1.25), (-2.54, 1.25), (0, 1.25), (2.54, 1.25)]
        ):
            table = place(f"table_{i}", "abo_B075YV7SKC", x, y)
            for j, sign in enumerate((-1, 1)):
                place(
                    f"chair_{i}_{j}", "dining_chair_02", x + sign * 0.87, y, 90 if sign < 0 else -90
                )
            top(f"setting_{i}", "game_board" if chess else "carved_wooden_plate", table)
            for j, sign in enumerate((-1, 1)):
                top(
                    f"item_{i}_{j}",
                    "card_deck" if chess else "simready_dishware_mug_a01",
                    table,
                    sign * 0.31,
                    0.06,
                    mass=0.12,
                    color=(i + j) % 6,
                )
    elif family == "gallery":
        works = (
            "brass_vase_03",
            "ceramic_vase_01",
            "clay_bowl",
            "ceramic_vase_04",
            "brass_pot_01",
            "antique_ceramic_vase_01",
        )
        for i, (x, y) in enumerate(
            [(-2.62, -0.75), (0, -1.52), (2.62, -0.75), (-2.62, 1.63), (0, 1.31), (2.62, 1.63)]
        ):
            plinth = b.structure(
                f"plinth_{i}",
                "fixture",
                fixture(
                    "Exhibition plinth",
                    [
                        piece("stone", (0, 0, 0.41), (0.75, 0.75, 0.82)),
                        piece("oak", (0, 0, 0.841), (0.78, 0.78, 0.042)),
                    ],
                ),
                (x, y, 0.01),
                0,
                dict(stone="#d7d2c3", oak="oak_veneer_01"),
            )
            top(f"exhibit_{i}", works[i], plinth, 0, 0.09)
            for j, sign in enumerate((-1, 1)):
                top(
                    f"sample_{i}_{j}",
                    "glaze_tile",
                    plinth,
                    sign * 0.20,
                    -0.23,
                    mass=0.1,
                    color=(i + j) % 6,
                )
        place("viewing_bench", "painted_wooden_bench", 0, 2.73, 0)
    elif family == "bedroom":
        for i, x in enumerate((-1.70, 1.70)):
            bed = b.structure(
                f"bed_{i}",
                "fixture",
                fixture(
                    "Made single bed",
                    [
                        piece("wood", (0, 0, 0.21), (1.24, 2.12, 0.36), bevel=0.02),
                        piece("linen", (0, 0, 0.46), (1.22, 2.07, 0.19), bevel=0.055),
                        piece("cover", (0, -0.28, 0.574), (1.23, 1.46, 0.07), bevel=0.024),
                        piece("linen", (0, 0.69, 0.609), (0.82, 0.43, 0.129), "ellipsoid"),
                        piece("wood", (0, 1.07, 0.61), (1.26, 0.075, 1.13), bevel=0.025),
                    ],
                ),
                (x, 0.93, 0.01),
                0,
                dict(wood="oak_veneer_01", linen="rough_linen", cover=r.accent),
            )
            side = place(
                f"bedside_{i}", "ClassicNightstand_01", x + (-1 if i == 0 else 1) * 0.99, 1.61
            )
            top(f"lamp_{i}", "abo_B07DBK7KH8", side)
            cloth = b.stock(
                f"linen_{i}", "folded_cloth", zone, x, bed.position[1] - 0.55, 0, support=bed.id
            )
            b.entities[-1] = cloth.model_copy(
                update={"position": (*cloth.position[:2], contact_base(cloth, bed))}
            )
        for i, x in enumerate((-2.72, 0, 2.72)):
            dresser = place(f"luggage_bench_{i}", "wooden_table_02", x, -1.71)
            for j in range(3):
                top(
                    f"folded_{i}_{j}",
                    "folded_cloth",
                    dresser,
                    (j - 1) * 0.32,
                    -0.06,
                    mass=0.18,
                    color=(i + j) % 6,
                )
        place("wardrobe", "painted_wooden_cabinet", 0, 2.56)
    else:
        reading = family == "library"
        for i, x in enumerate((-2.45, -0.82, 0.82, 2.45)):
            place(f"wall_collection_{i}", "bookcase" if reading else "abo_B074KMW499", x, 2.83)
        for i, (x, y) in enumerate([(-2.03, 0.66), (1.75, 0.66), (-2.03, -1.62), (1.75, -1.62)]):
            t = place(f"table_{i}", "modern_coffee_table_01", x, y)
            for j, sign in enumerate((-1, 1)):
                place(
                    f"seat_{i}_{j}", "abo_B0746GYJJD", x + sign * 1.14, y, 90 if sign < 0 else -90
                )
                top(
                    f"loan_{i}_{j}",
                    "bound_book" if reading else "cassette",
                    t,
                    sign * 0.20,
                    -0.09,
                    mass=0.09,
                    color=(i + j) % 6,
                )
            top(f"notes_{i}", "map_folio" if reading else "record_sleeve", t, 0, 0.12)
        if not reading:
            for i, x in enumerate((-2.45, -0.82, 0.82, 2.45)):
                surface = next(e for e in b.entities if e.id == f"wall_collection_{i}")
                top(f"audio_{i}", ("speaker", "turntable", "boombox", "speaker")[i], surface)
    # A service trolley by the entrance receives items returned from the activity.
    from .fixtures import shelving, tray

    cart = b.furniture(
        "returns",
        shelving(1.28, 0.64, (0.24, 0.76), "studio"),
        (-2.88, -d / 2 + 0.44, 0),
        dict(frame=r.accent, board="oak_veneer_01"),
    )
    b.structure(
        "receiving_tray",
        "fixture",
        tray(),
        (cart.position[0], cart.position[1], 0.77),
        0,
        dict(body="#baa179", rim=r.accent),
    )
    look = SceneLook(
        sky=sky(b.store, "german_town_street"),
        lights=(
            LightDefinition(id="day", kind="sun", direction=(0.64, 0.09, -0.63), intensity=48000),
            *(
                LightDefinition(
                    id=f"light_{i}",
                    kind="spot",
                    direction=(0, 0, -1),
                    cutoff=72,
                    position=(x, y, 2.69),
                    intensity=900,
                    radius=0.6,
                    shadows=False,
                )
                for i, (x, y) in enumerate([(-2, 1.3), (2, 1.3), (0, -2.3)])
            ),
        ),
    )
    return project.document.scene.model_copy(
        update={"entities": tuple(b.entities), "look": look, "version": 1}
    )
