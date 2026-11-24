"""Four distinct interiors. Metric stations share a local frame with the things used there."""

from .dispatch import dispatch
from .studio import Studio, block


def repeated(finish, center, size, offsets, **opts):
    return block(finish, center, size, copies=offsets, **opts)


def wheel():
    parts = [
        block(
            "rubber",
            (0, 0, 0.343),
            (0.680, 0.680, 0.033),
            shape="tube",
            wall=0.020,
            rotation=(90, 0, 0),
        ),
        block(
            "alloy",
            (0, 0, 0.343),
            (0.642, 0.642, 0.024),
            shape="tube",
            wall=0.012,
            rotation=(90, 0, 0),
        ),
        block("alloy", (0, 0, 0.343), (0.05, 0.05, 0.105), shape="cylinder", rotation=(90, 0, 0)),
    ]
    for j in range(14):
        a = j * 180 / 14
        parts.append(block("spokes", (0, 0, 0.343), (0.004, 0.005, 0.628), rotation=(0, a, 0)))
    return parts


def cycle(s):
    s.task = "True the wheel, check spoke tension, then return the wrench to the parts tray."
    s.approaches = {"truing stand": (-0.66, 0.59), "spare parts": (2.29, 0.83)}
    w, d, h = 6.6, 4.75, 3.14
    s.shell(
        (w, d),
        h,
        {"look": "hangar_concrete_floor", "tile": 2.3},
        {"look": "brick_wall_02", "tile": 2.7},
        "#536565",
        "#d4cebf",
        [
            ("-y", -0.80, 1.45, 2.23, 0, 0),
            ("+y", -0.8, 3.45, 1.38, 1.34, 6),
            ("-x", 0.14, 2.78, 1.33, 1.08, 4),
        ],
    )
    s.station("Wheel truing and measurement", (-0.93, 1.61))
    s.model("bench", "painted_wooden_table", 0, 0)
    # A forked stand cradles the axle. The wheel is independently selectable.
    s.fixture(
        "truing_stand",
        "Bench wheel truing stand",
        (-0.16, -0.04, 0.968),
        dict(base="#303e40", uprights="#9f4b2d", knob="#232725"),
        [
            block("base", (0, 0, 0.027), (0.39, 0.31, 0.054), bevel=0.012),
            repeated("uprights", (0, -0.069, 0.27), (0.043, 0.030, 0.47), [(0, 0.138, 0)]),
            repeated("knob", (0, -0.105, 0.455), (0.075, 0.042, 0.058), [(0, 0.21, 0)]),
        ],
        mount="bench",
    )
    s.fixture(
        "true_wheel",
        "Spoked road wheel",
        (-0.16, -0.04, 1.080),
        dict(rubber="#292b29", alloy="#aaa9a3", spokes="#b6b9b7"),
        wheel(),
        mount="truing_stand",
    )
    s.model("gauge", "measuring_tape_01", -0.74, -0.22, 19, on="bench", mass=0.14)
    s.model("spoke_tool", "combination_wrench", 0.25, -0.27, -36, on="bench", mass=0.13)
    s.model("service_oil", "small_oil_can_01", 0.65, 0.26, 13, on="bench")
    s.model(
        "spare_spanner", "adjustable_wrench", 0.37, 0.02, 68, on="bench", rest_on="back", mass=0.14
    )
    s.model("order_sheet", "binder_notebook", -0.81, 0.18, 8, on="bench", member="binder_notebook")
    s.fixture(
        "parts_tray",
        "Magnetic parts tray",
        (0.84, -0.20, 0.968),
        dict(tin="#49595a"),
        [
            block("tin", (0, 0, 0.01), (0.29, 0.19, 0.02), bevel=0.007),
            repeated("tin", (0, -0.09, 0.021), (0.29, 0.01, 0.034), [(0, 0.18, 0)]),
            repeated("tin", (-0.14, 0, 0.02), (0.01, 0.17, 0.033), [(0.28, 0, 0)]),
        ],
        mount="bench",
    )
    s.model("mechanics_seat", "abo_B07R1PVS26", -0.87, -0.85, 17)
    s.station(
        "Bicycle and inflation", (-0.62 + s.rng.uniform(-0.16, 0.12), -0.24), s.rng.uniform(-21, -9)
    )
    s.model("bicycle", "obj_b5a04eef008e4655bbc48fb616aac401", 0, 0)
    s.model("floor_pump", "tire_pump", 0.85, -0.37, 14)
    s.station("Tools and spares", (2.32, 1.62))
    s.model("replacement_drawers", "metal_tool_chest", -0.05, 0)
    s.model("drivers", "screwdrivers_02", -0.02, -0.03, 4, on="replacement_drawers")
    s.model("shop_rag_tin", "cleaner_tin_01", 0.18, -0.07, on="replacement_drawers")
    s.model("drill_bench", "obj_9903d3f3a9c94c478cca7eee8ba9e6ab", -1.18, 0.30)
    s.model("carry_box", "metal_toolbox", 0.54, -0.23, -5)
    s.station("Receiving and stock", (-2.50, -1.20))
    s.model("spares_cart", "abo_B07T9FMSSP", 0, 0, 85)
    s.model(
        "inner_tubes", "cardboard_box_01", 0.05, 0.02, 85, on="spares_cart", level=1, scale=0.39
    )
    s.model("chain_lube", "lubricant_spray", -0.05, 0.10, 9, on="spares_cart")
    s.model("oil_stock", "oil_tin", 0.04, -0.09, 9, on="spares_cart")
    s.station("Signs and electric fittings")
    s.plaque(
        "shop_name",
        "VELO SERVICE",
        ["WHEEL BUILDING   /   REPAIRS"],
        (1.92, 2.35, 1.98),
        1.82,
        0.47,
        paper="#234741",
    )
    s.model("clock", "wall_clock", -0.88, 2.35, 0, z=2.83, mount="room", scale=0.82)
    for i, x in enumerate((-1.55, 1.45)):
        s.model(f"pendant_{i}", "caged_hanging_light", x, 0.29, z=h - 0.75, mount="room")
        s.spot(f"bench_light_{i}", (x, 0.22, 2.52), (0, 0.22, -1), 590)
    s.spot("window_light", (-3.05, 0.0, 2.14), (1, 0.15, -0.48), 1700, (0.88, 0.95, 1), 66)
    s.camera("Room", (2.50, -2.05, 1.57), (-0.65, 0.80, 1.00), 61)
    s.camera("Work", (0.15, -0.15, 1.74), (-0.98, 1.58, 1.39), 49)
    s.camera("Aisle", (-2.91, -1.97, 1.52), (0.72, 0.86, 0.98), 63)
    return s.finish("quadrangle_sunny", (0.72, -0.48, -0.42))


def bakery(s):
    s.task = "Box the breakfast pastries at the till while the next batch cools behind the counter."
    s.approaches = {"order counter": (0.31, -0.68), "baker": (-0.33, 1.11)}
    w, d, h = 7.15, 5.60, 3.22
    s.shell(
        (w, d),
        h,
        "terracotta_floor_tiles",
        {"look": "white_plaster_02", "tile": 2.4},
        "#294f49",
        "#ede6d7",
        [
            ("-y", -0.9, 1.35, 2.36, 0, 0),
            ("-x", 0.18, 3.55, 1.87, 0.68, 5),
            ("+y", 1.90, 2.0, 1.42, 1.26, 3),
        ],
        panel=0.80,
    )
    s.station("Serving, wrapping and payment", (-0.78, 0.23))
    s.fixture(
        "counter",
        "Fluted oak pastry counter",
        (0, 0, 0.01),
        dict(
            wood="oak_veneer_01",
            stiles="#345650",
            stone={"look": "acg_marble001", "tile": 1.8},
            brass="#a88c55",
        ),
        [
            block("stiles", (0, 0, 0.48), (3.67, 0.76, 0.94)),
            block("stone", (0, 0, 0.97), (3.78, 0.87, 0.075), bevel=0.015),
            repeated(
                "wood",
                (-1.77, -0.401, 0.49),
                (0.085, 0.058, 0.77),
                [(i * 0.118, 0, 0) for i in range(1, 31)],
                bevel=0.012,
            ),
            block("brass", (0, -0.434, 0.12), (3.62, 0.023, 0.027)),
            block("brass", (0, -0.434, 0.89), (3.62, 0.023, 0.024)),
        ],
    )
    s.model("till", "CashRegister_01", 1.38, 0.03, -7, on="counter", scale=0.70)
    for k, x in enumerate((-1.28, -0.57)):
        s.model(f"board_{k}", "wooden_cutting_board", x, 0.007, 2 - 6 * k, on="counter", scale=1.42)
        for j, (u, v) in enumerate(
            ((-0.17, 0.065), (0.04, 0.080), (-0.09, -0.075), (0.17, -0.059))
        ):
            if k == 1 and j > 1:
                continue
            s.model(
                f"croissant_{k}_{j}",
                "croissant",
                x + u,
                v,
                s.rng.uniform(-17, 17),
                on=f"board_{k}",
                mass=0.065,
                scale=0.89,
            )
    # Open folding carton, waiting at the service end of the counter.
    s.fixture(
        "order_box",
        "Folded pastry carton",
        (0.54, -0.04, 1.006),
        dict(card="acg_cardboard002", paper="#ead7b3"),
        [
            block("paper", (0, 0, 0.007), (0.36, 0.25, 0.014)),
            repeated("card", (0, -0.122, 0.044), (0.36, 0.007, 0.08), [(0, 0.244, 0)]),
            repeated("card", (-0.177, 0, 0.04), (0.007, 0.24, 0.075), [(0.354, 0, 0)]),
            block("card", (0, 0.164, 0.142), (0.35, 0.009, 0.20), rotation=(-21, 0, 0)),
        ],
        mount="counter",
    )
    s.model("boxed_pastry", "croissant", 0.54, -0.03, 7, z=1.022, mass=0.07)
    s.model("cake_plate", "carved_wooden_plate", 0.00, 0.02, on="counter")
    s.model("cake", "carrot_cake", 0.00, 0.02, 7, on="cake_plate")
    s.station("Baking, cooling and coffee", (-0.55, 2.05))
    s.model("espresso_station", "CoffeeCart_01", -1.68, 0.025)
    s.model("back_table", "painted_wooden_table", 0.74, 0.04)
    for i, (x, y, a) in enumerate(
        ((0.12, 0.18, -6), (0.47, 0.16, 12), (0.25, -0.08, 4), (0.67, -0.08, -15))
    ):
        s.model(f"cooling_{i}", "croissant", x, y, a, on="back_table", mass=0.07)
    s.model("mixing_bowl", "wooden_bowl_01", 1.45, 0.095, on="back_table")
    s.model("wooden_spoon", "wooden_spoon", 1.29, -0.23, 55, on="back_table")
    s.model("cream_jug", "jug_01", 0.91, 0.23, -11, on="back_table")
    s.model("fridge", "obj_19bfa41ec7f04b6488889f9dd3e44d2b", 2.81, 0.095, 0)
    s.station("Breakfast at the window", (-2.65, -1.59))
    s.model("cafe_table", "round_wooden_table_02", 0, 0)
    s.model("chair_in", "dining_chair_02", 0.08, 0.65, 179)
    s.model("chair_out", "dining_chair_02", 0.67, -0.16, -76)
    s.model("cup", "simready_dishware_mug_a01", 0.14, -0.06, 33, on="cafe_table", mass=0.23)
    s.model("breakfast_plate", "carved_wooden_plate", -0.11, 0.13, on="cafe_table", scale=0.81)
    s.model("breakfast", "croissant", -0.11, 0.13, 12, on="breakfast_plate", scale=0.82)
    s.station("Pickup and wayfinding")
    s.model("order_bench", "painted_wooden_bench", 2.94, -0.40, -90)
    s.model("door_plant", "potted_plant_01", 2.78, -1.48)
    s.plaque(
        "wall_menu",
        "BOULANGERIE",
        ["CROISSANTS   /   BRIOCHE   /   CAFE"],
        (-0.90, 2.77, 1.91),
        2.63,
        0.55,
        paper="#36554a",
    )
    for i, x in enumerate((-2.06, -0.80, 0.48)):
        s.model(f"shade_{i}", "modern_ceiling_lamp_01", x, 0.22, z=h - 0.95, mount="room")
        s.spot(f"pendant_{i}", (x, 0.22, 2.30), (0, 0, -1), 250)
    s.spot("window_light", (-3.31, -0.75, 2.03), (1, 0.32, -0.46), 1650, (1, 0.91, 0.78))
    s.camera("Room", (1.79, -2.44, 1.54), (-0.76, 0.83, 1.02), 62)
    s.camera("Work", (0.93, -1.10, 1.48), (-0.65, 0.26, 1.0), 53)
    s.camera("Aisle", (-3.13, -2.47, 1.54), (0.20, 0.72, 1.14), 63)
    return s.finish("quadrangle_sunny", (0.86, 0.16, -0.47), lux=78000)


def reading(s):
    s.task = (
        "Collate the requested atlases at the reading desk before returning them to the open shelf."
    )
    s.approaches = {"desk": (-0.56, -1.27), "catalog": (-1.54, 1.14)}
    w, d, h = 6.65, 5.08, 3.12
    s.shell(
        (w, d),
        h,
        {"look": "acg_woodfloor012", "tile": 2.4},
        "beige_wall_002",
        "#51463b",
        "white_stucco",
        [
            ("-y", -1.25, 1.08, 2.12, 0, 0),
            ("-x", 0.09, 3.05, 1.60, 0.88, 4),
            ("+x", 0.60, 1.50, 1.22, 1.17, 3),
        ],
        panel=1.03,
    )
    s.station("Reference stacks", (0, 1.99))
    # Two cases flank the clock. Books occupy real shelf levels in short runs. There is
    # room for a hand at each run's end and a separate horizontal pile of oversize atlases.
    for k, x in enumerate((-1.60, 1.52)):
        case = f"case_{k}"
        s.model(case, "wooden_bookshelf_worn", x, 0)
        for level, start, count in (
            (1, -0.52, 37),
            (2, -0.45, 30),
            (3, -0.50, 29),
            (4, -0.49, 40),
            (5, -0.45, 25),
            (6, -0.48, 17),
        ):
            widths = (0.039, 0.028, 0.023, 0.025, 0.019, 0.018)
            for j in range(count):
                n = (j + k + level) % 6
                width = widths[n]
                s.model(
                    f"volume_{k}_{level}_{j}",
                    "book_encyclopedia_set_01",
                    x + start + width / 2,
                    -0.115 + (j % 3) * 0.003,
                    on=case,
                    level=level,
                    member=f"book{n + 1:02}",
                    label="bound reference volume",
                    scale=0.85,
                )
                start += width * 0.85 + 0.0015
        for j in range(3):
            s.model(
                f"folio_{k}_{j}",
                "book_encyclopedia_set_01",
                x + 0.37,
                -0.06,
                6 - j * 3,
                rest_on="right",
                member=f"book{j + 1:02}",
                on=case if j == 0 else f"folio_{k}_{j - 1}",
                level=3 if j == 0 else "top",
            )
    s.model("longcase_clock", "vintage_grandfather_clock_01", -0.01, 0.04)
    s.flush(group_label="bound reference volume")
    s.station("Reader's desk", (-1.18, -0.21), s.rng.uniform(-11, -5))
    s.model("desk", "abo_B07B86VTX4", 0, 0)
    s.model("desk_chair", "painted_wooden_chair_01", -0.15, -0.80, 179)
    s.model("folio_open", "binder_notebook", -0.09, -0.16, 4, on="desk", member="binder_notebook")
    s.model("desk_lamp", "abo_B07DBK7KH8", -0.48, 0.20, -15, on="desk")
    for j in range(3):
        s.model(
            f"atlas_{j}",
            "book_encyclopedia_set_01",
            0.43,
            0.15,
            7 - j * 5,
            rest_on="right",
            member=f"book{j + 1:02}",
            on="desk" if j == 0 else f"atlas_{j - 1}",
            mass=0.32,
        )
    s.model("return_cart", "abo_B07WMQ8P8Q", 1.22, -0.12, 3)
    for j in range(3):
        s.model(
            f"returned_{j}",
            "book_encyclopedia_set_01",
            1.22,
            -0.12,
            -5 + j * 3,
            rest_on="right",
            member=f"book{j + 1:02}",
            on="return_cart" if j == 0 else f"returned_{j - 1}",
        )
    s.station("Consultation by the window", (1.66, -0.87))
    s.model("rug", "abo_B075Z99LDZ", 0, 0.02, 0)
    s.model("guest_chair", "abo_B082VLJR5V", 0.62, 0.20, -58, on="rug")
    s.model("lamp_table", "side_table_01", -0.26, 0.38, 3, on="rug")
    s.model("table_lamp", "abo_B07DBK7KH8", -0.28, 0.38, 11, on="lamp_table")
    s.model("cup", "simready_dishware_mug_a01", -0.12, 0.27, 22, on="lamp_table", mass=0.22)
    s.model("footstool", "Ottoman_01", 0.15, -0.51, 13, on="rug", scale=0.55)
    s.station("Gallery molding and lamps")
    s.plaque("stacks_label", "READING ROOM", [], (-0.02, 2.52, 2.29), 1.09, 0.20, paper="#4b4235")
    s.model("pendant", "Chandelier_03", -0.65, -0.15, z=h - 1.04, mount="room")
    s.spot("reading_lamp", (-1.57, 0.02, 1.16), (0.12, -0.13, -1), 165)
    s.spot("pendant_glow", (-0.65, -0.15, 2.18), (0, 0.2, -1), 380)
    s.spot("daylight", (-3.12, -0.45, 2.08), (1, 0.34, -0.40), 1450, (1, 0.92, 0.81))
    s.camera("Room", (2.87, -2.12, 1.64), (-0.66, 0.64, 1.12), 62)
    s.camera("Work", (-2.55, -1.63, 1.49), (-0.72, 0.37, 0.89), 57)
    s.camera("Aisle", (-2.90, 1.43, 1.57), (1.56, -0.65, 0.88), 65)
    return s.finish("charolettenbrunn_park", (0.89, 0.25, -0.40), lux=64000)


def nursery(s):
    s.task = "Move the rooted cuttings from the propagation bench to the collection tray."
    s.approaches = {"propagation": (-0.1, 0.65), "plant staging": (1.16, 0.43)}
    w, d, h = 6.48, 4.88, 3.08
    s.shell(
        (w, d),
        h,
        {"look": "concrete_floor_worn_001", "tile": 2.1},
        "white_stucco",
        "#3c5549",
        "#e2e5db",
        [
            ("-y", -1.10, 1.36, 2.28, 0, 0),
            ("-x", 0, 3.95, 1.93, 0.72, 6),
            ("+y", 0, 5.8, 1.97, 0.73, 8),
            ("+x", 0.53, 2.65, 1.73, 0.88, 4),
        ],
    )
    s.station("Propagation by the north windows", (-0.87, 1.66))
    s.model("potting_table", "painted_wooden_table", 0, 0)
    # A partly pricked-out plug flat sits behind the larger cuttings ready to go.
    cells = [(j * 0.069, i * 0.066, 0) for i in range(3) for j in range(7)]
    shoots = [cells[i] for i in (0, 1, 3, 6, 7, 8, 10, 12, 14, 16, 17, 19, 20)]
    s.fixture(
        "plug_flat",
        "Seed-starting plug flat",
        (-0.75, 0.18, 0.968),
        dict(
            recycled="#41433c",
            mix={"look": "forest_ground_05", "tile": 0.14},
            seedling="#79924c",
            marker="#e0d3b2",
        ),
        [
            block("recycled", (0, 0, 0.031), (0.52, 0.235, 0.062), bevel=0.005),
            repeated(
                "mix", (-0.207, -0.066, 0.061), (0.059, 0.056, 0.012), cells[1:], shape="ellipsoid"
            ),
            *[
                repeated(
                    "seedling",
                    (-0.207 + dx, -0.066, 0.071),
                    (0.025, 0.009, 0.010),
                    shoots[1:],
                    shape="ellipsoid",
                    rotation=(0, -16, angle),
                )
                for dx, angle in ((-0.008, -25), (0.008, 25))
            ],
            repeated(
                "marker",
                (-0.218, 0.096, 0.076),
                (0.038, 0.004, 0.101),
                [(0.207, 0, 0), (0.414, 0, 0)],
                rotation=(-12, 0, 0),
            ),
        ],
        mount="potting_table",
    )
    for i, (x, y, a) in enumerate(((-0.96, -0.17, 8), (-0.74, -0.15, -14), (-0.51, -0.16, 17))):
        s.model(
            f"seedling_{i}",
            "potted_plant_04",
            x,
            y,
            a,
            on="potting_table",
            mass=0.35,
            label="rooted cutting",
        )
    s.model("soil_bowl", "wooden_bowl_01", -0.05, 0.17, 11, on="potting_table")
    s.model("watering_jug", "jug_01", 0.34, 0.24, -25, on="potting_table")
    s.model(
        "cutting_book",
        "binder_notebook",
        -0.02,
        -0.26,
        6,
        on="potting_table",
        member="binder_notebook",
    )
    s.fixture(
        "collection_tray",
        "Nursery flat",
        (0.78, -0.13, 0.968),
        dict(wood="plywood", rail="#657867"),
        [
            block("wood", (0, 0, 0.012), (0.57, 0.36, 0.024)),
            repeated("rail", (0, -0.169, 0.036), (0.57, 0.018, 0.072), [(0, 0.338, 0)]),
            repeated("rail", (-0.275, 0, 0.036), (0.018, 0.32, 0.072), [(0.55, 0, 0)]),
        ],
        mount="potting_table",
    )
    s.model("stool", "wooden_stool_01", -0.16, -0.82, 13)
    s.station("Specimen steps and stock", (2.21, 0.68), -90)
    s.fixture(
        "plant_steps",
        "Three-tier plant staging",
        (0, 0, 0.01),
        dict(top="oak_veneer_01", legs="#435b50"),
        [
            block("top", (0, -0.48, 0.25), (2.46, 0.39, 0.055)),
            block("top", (0, -0.05, 0.59), (2.46, 0.40, 0.055)),
            block("top", (0, 0.38, 0.93), (2.46, 0.39, 0.055)),
            *[
                repeated("legs", (-1.13, y, z / 2), (0.067, 0.10, z), [(2.26, 0, 0)])
                for y, z in ((-0.48, 0.23), (-0.05, 0.57), (0.38, 0.91))
            ],
        ],
    )
    for i, (x, y, scale) in enumerate(
        (
            (-0.89, 0.38, 0.78),
            (-0.22, 0.38, 0.52),
            (0.45, 0.38, 0.57),
            (-0.86, -0.05, 0.43),
            (0.17, -0.05, 0.64),
            (0.83, -0.05, 0.48),
            (-0.44, -0.48, 0.83),
            (0.02, -0.48, 1),
            (0.46, -0.48, 0.85),
        )
    ):
        asset = (
            "potted_plant_04"
            if i >= 6
            else ("potted_plant_02" if i % 2 else "obj_1ab9bf841df04c07b1819be596327629")
        )
        s.model(f"specimen_{i}", asset, x, y, i * 39, on="plant_steps", scale=scale)
    s.station("Watering and pot returns", (-2.23, -0.96), 18)
    s.model("returns", "wooden_table_02", 0, 0)
    s.model("unglazed_pot", "obj_80d295fafda644479918ad9c942bd1b7", 0.14, -0.12, on="returns")
    s.model("mixing_pot", "ceramic_pot", -0.23, 0.10, on="returns", scale=0.55)
    s.model("rain_bucket", "wooden_bucket_01", 0.83, 0.05)
    s.model("supply_crate", "wooden_crate_01", -0.55, 0.57, 84, scale=0.56)
    s.station("Collection counter", (-0.02, -1.57), s.rng.uniform(-11, -4))
    s.model("handover", "WoodenTable_03", 0, 0)
    s.model("ready_plant", "potted_plant_04", 0.45, 0.055, 20, on="handover", mass=0.33)
    s.flush()
    pickup_table = next(e for e in s.scene.entities if e.id == "handover")
    s.fixture(
        "seed_envelopes",
        "Seed envelopes for collection",
        (0.04, -0.03, pickup_table.position[2] + pickup_table.size[2]),
        dict(paper="acg_cardboard002"),
        [block("paper", (0, 0, 0.004), (0.12, 0.16, 0.008), bevel=0.002)],
        marks=[
            dict(
                title="BASIL",
                lines=["LOT 18"],
                center=(0, 0, 0.0083),
                width=0.094,
                height=0.13,
                paper="#e5d49e",
                ink="#34513c",
            )
        ],
        mount="handover",
    )
    s.model(
        "pot_labels", "binder_notebook", -0.36, 0.05, 4, on="handover", member="binder_notebook"
    )
    s.model("plant_for_pickup", "potted_plant_01", -0.99, -0.01)
    s.station("Window piers and lighting")
    for i, x in enumerate((-2.1, 0, 2.1)):
        s.fixture(
            f"rafter_{i}",
            "Greenhouse roof beam",
            (x, 0, h - 0.16),
            dict(steel="#566a5b"),
            [
                block("steel", (0, 0, 0.078), (0.080, d, 0.16)),
                block("steel", (0, 0, 0.011), (0.18, d, 0.022)),
            ],
            mount="room",
        )
    s.model("hose", "garden_hose_wall_mounted_01", -3.11, -2.05, 90, z=0.70, mount="room")
    s.spot("sun_fill", (-2.95, 0.15, 2.3), (1, -0.15, -0.48), 1220, (1, 0.95, 0.83))
    s.camera("Room", (2.77, -2.04, 1.56), (-0.47, 0.76, 1.12), 67)
    s.camera("Work", (0.33, 0.08, 1.55), (-0.90, 1.73, 1.02), 56)
    s.camera("Aisle", (-2.8, -1.83, 1.53), (1.37, 0.83, 1.03), 65)
    return s.finish("pretoria_gardens", (0.66, -0.64, -0.44), lux=74000)


SETTINGS = {
    "biscuit_dispatch": dispatch,
    "cycle_service": cycle,
    "morning_bakery": bakery,
    "reading_room": reading,
    "plant_nursery": nursery,
}


def build(store, scene, setting, seed=0, cancel=None):
    s = Studio(store, scene, seed, cancel)
    return SETTINGS[setting](s), s
