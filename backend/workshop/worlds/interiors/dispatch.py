"""A workcell for packing the bakery's two biscuit varieties. Dimensions in meters."""

from .studio import block


def dispatch(s):
    s.task = "Pick a wrapped biscuit from the inspection belt and pack the matching carton."
    s.arm_setup = {
        "robot": "Panda",
        "base_position": (-0.436, 0, 0.84),
        "belt": "stationary",
        "transfers": [("packet_3", "shortbread_tray"), ("packet_2", "cocoa_tray")],
        "grasp_offset": (0, 0, 0.0195),
        "release_offset": (0, 0, 0.09),
        "clearance": 0.131,
    }
    s.approaches = {"infeed": (0.14, -1.60), "dispatch": (1.40, -0.59)}
    s.shell(
        (6.1, 5.14),
        3.18,
        {"look": "concrete_floor_03", "tile": 1.8},
        "white_stucco",
        "#648781",
        "#ebe6d9",
        [
            ("-y", -0.90, 1.32, 2.28, 0, 0),
            ("+y", -0.79, 2.58, 1.35, 1.49, 4),
            ("-x", 0.20, 2.54, 1.38, 1.31, 4),
        ],
        panel=1.0,
    )
    s.station("Inspection and sorting")
    legs = [(1.25, 0, 0), (0, 1.92, 0), (1.25, 1.92, 0)]
    s.fixture(
        "bench",
        "Inspection bench",
        (0, 0, 0.01),
        dict(timber="oak_veneer_01", steel="#526b6c", rubber="#343733"),
        [
            block("timber", (0, 0, 0.806), (1.40, 2.08, 0.048), bevel=0.005),
            block("steel", (-0.625, -0.96, 0.396), (0.052, 0.052, 0.772), copies=legs),
            block(
                "rubber",
                (-0.625, -0.96, 0.008),
                (0.072, 0.072, 0.016),
                shape="cylinder",
                copies=legs,
            ),
            block("steel", (-0.625, 0, 0.743), (0.049, 1.88, 0.07), copies=[(1.25, 0, 0)]),
            block("steel", (0, -0.96, 0.743), (1.2, 0.05, 0.07), copies=[(0, 1.92, 0)]),
        ],
    )
    s.fixture(
        "infeed",
        "Inspection belt",
        (0.27, 0, 0.84),
        dict(belt="#24645b", alloy="#bebdb3", feet="#36514f", motor="#43616c"),
        [
            block("belt", (0, 0, 0.162), (0.226, 1.38, 0.021), bevel=0.009),
            block(
                "alloy",
                (0, -0.686, 0.151),
                (0.042, 0.042, 0.23),
                shape="cylinder",
                rotation=(0, 90, 0),
                copies=[(0, 1.372, 0)],
            ),
            block(
                "alloy",
                (-0.124, 0, 0.141),
                (0.022, 1.424, 0.061),
                bevel=0.006,
                copies=[(0.248, 0, 0)],
            ),
            block(
                "alloy",
                (-0.11, -0.54, 0.061),
                (0.028, 0.035, 0.11),
                copies=[(0.22, 0, 0), (0, 1.08, 0), (0.22, 1.08, 0)],
            ),
            block(
                "feet",
                (-0.11, -0.54, 0.006),
                (0.05, 0.07, 0.012),
                copies=[(0.22, 0, 0), (0, 1.08, 0), (0.22, 1.08, 0)],
            ),
            block("motor", (0.164, 0.567, 0.126), (0.07, 0.125, 0.078), bevel=0.009),
        ],
        mount="bench",
    )
    for y, flavor, ink in ((-0.176, "shortbread", "#ac4936"), (0.176, "cocoa", "#593633")):
        s.fixture(
            flavor + "_tray",
            flavor.capitalize() + " packing carton",
            (-0.048, y, 0.84),
            dict(card="acg_cardboard002", liner="#cfb58c"),
            [
                block("liner", (0, 0, 0.003), (0.245, 0.319, 0.006)),
                block("card", (-0.122, 0, 0.033), (0.005, 0.324, 0.066), copies=[(0.244, 0, 0)]),
                block("card", (0, -0.161, 0.033), (0.239, 0.005, 0.066), copies=[(0, 0.322, 0)]),
            ],
            marks=[
                dict(
                    title=flavor.upper(),
                    width=0.115,
                    height=0.038,
                    face="front",
                    center=(0, -0.1642, 0.034),
                    paper=ink,
                    ink="#fff3d7",
                )
            ],
            mount="bench",
        )
    for i, y in enumerate((-0.48, -0.225, 0.025, 0.27, 0.53), 1):
        light = i % 2 == 1
        s.fixture(
            f"packet_{i}",
            "Shortbread biscuit" if light else "Cocoa biscuit",
            (0.239, y, 1.013),
            dict(wrap="#cb9d61" if light else "#664636", crimp="#a28c72"),
            [
                block("wrap", (0, 0, 0.015), (0.09, 0.06, 0.030), bevel=0.007),
                block(
                    "crimp",
                    (-0.051, 0, 0.008),
                    (0.014, 0.06, 0.006),
                    bevel=0.0015,
                    copies=[(0.102, 0, 0)],
                ),
            ],
            mass=0.042,
            yaw=s.rng.uniform(-5, 5) if i != 3 else -4,
            marks=[
                dict(
                    title="BEURRE" if light else "CACAO",
                    lines=["BISCUITERIE"],
                    width=0.070,
                    height=0.043,
                    center=(0, 0, 0.0303),
                    paper="#a34735" if light else "#513839",
                    ink="#fff2ce",
                )
            ],
        )
    s.station("Cooling at the ovens", (-0.56, 1.86))
    s.model("bakers_table", "painted_wooden_table", 0.22, 0)
    for j, x in enumerate((-0.40, 0.34)):
        s.model(f"board_{j}", "wooden_cutting_board", x, 0, on="bakers_table", scale=1.15)
        for n, (dx, dy) in enumerate(((-0.12, -0.04), (0.12, 0.05))):
            s.model(
                f"bake_{j}_{n}",
                "croissant",
                x + dx,
                dy,
                10 - j * 18,
                on=f"board_{j}",
                mass=0.07,
                scale=0.88,
            )
    s.model("mixing_bowl", "wooden_bowl_01", 1.0, 0.02, on="bakers_table")
    s.model("oven", "electric_stove", -1.40, 0)
    s.model("milk_fridge", "obj_19bfa41ec7f04b6488889f9dd3e44d2b", -2.00, -0.92, 90)
    s.station("Outgoing orders", (2.38, 0.15), -90)
    s.model("packing_desk", "metal_office_desk", 0, 0)
    s.model(
        "delivery_note",
        "binder_notebook",
        -0.42,
        -0.21,
        6,
        on="packing_desk",
        member="binder_notebook",
    )
    for j, (x, y) in enumerate(((0.52, 0.08), (0.06, 0.12))):
        s.model(f"outgoing_{j}", "cardboard_box_01", x, y, 7 * j, on="packing_desk", scale=0.76)
    s.model("sack_truck", "hand_truck", 1.53, -0.12, 9)
    s.station("Packing-room fittings")
    s.plaque("wall_sign", "BISCUITERIE", ["ATELIER D'EMBALLAGE"], (1.58, 2.54, 1.78), 1.65, 0.43)
    for i, y in enumerate((-0.68, 1.20)):
        s.model(f"task_light_{i}", "caged_hanging_light", 0, y, z=2.43, mount="room")
        s.spot(f"downlight_{i}", (0, y, 2.47), (0, 0, -1), 550)
    s.spot("daylight", (-2.83, 0.1, 2.11), (1, 0.18, -0.45), 1600, (0.91, 0.96, 1))
    s.camera("Room", (2.10, -2.22, 1.67), (-0.35, 0.68, 1.08), 61)
    s.camera("Work", (-0.67, -1.32, 2.19), (-0.025, 0, 1.0), 46)
    s.camera("Aisle", (-2.56, -1.78, 1.59), (0.42, 0.66, 0.99), 61)
    return s.finish("quadrangle_sunny", (0.76, -0.32, -0.55))
