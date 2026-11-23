"""Dimensioned furniture and stock that have no appropriate local catalog mesh."""

from workshop.worlds.structures import Fixture, FixturePiece, StructureSpec


def piece(finish, xyz, size, shape="box", **options):
    return FixturePiece(surface=finish, center=xyz, size=size, shape=shape, **options)


def fixture(label, pieces):
    return StructureSpec(fixture=Fixture(label=label, pieces=pieces))


def shelving(width, depth, levels, style):
    top = levels[-1]
    uprights = [(x, y, 0) for x in (0, width - 0.075) for y in (0, depth - 0.075)]
    pieces = [
        piece(
            "frame",
            ((0.075 - width) / 2, (0.075 - depth) / 2, top / 2),
            (0.045, 0.045, top),
            copies=uprights[1:],
        )
    ]
    pieces.extend(piece("board", (0, 0, z - 0.018), (width, depth, 0.036)) for z in levels)
    if len(levels) > 2:
        pieces.append(
            piece("frame", (0, depth / 2 - 0.038, top - 0.105), (width - 0.08, 0.030, 0.14))
        )
    if style in ("archive", "home", "listening"):
        pieces.append(piece("board", (0, depth / 2 - 0.014, top / 2), (width, 0.024, top)))
        for x in (-width / 2 + 0.014, width / 2 - 0.014):
            pieces.append(piece("board", (x, 0, top / 2), (0.028, depth, top)))
    if len(levels) == 2 and style in ("food", "archive", "home", "studio", "science"):
        for x in (-width / 3, 0, width / 3):
            pieces.append(
                piece(
                    "frame", (x, -depth / 2 + 0.025, top - 0.115), (width / 3 - 0.032, 0.041, 0.155)
                )
            )
            pieces.append(
                piece("board", (x, -depth / 2 - 0.010, top - 0.105), (0.10, 0.027, 0.015))
            )
    if len(levels) > 2 and style in ("market", "food"):
        for z in levels:
            pieces.append(piece("frame", (0, -depth / 2 + 0.009, z + 0.018), (width, 0.018, 0.052)))
    if style == "workshop" and len(levels) > 2:
        pieces.append(piece("frame", (0, depth / 2 - 0.014, top / 2), (width, 0.014, top)))
    return fixture(
        "Open stock shelving" if len(levels) > 2 else "Worktable with a lower shelf", pieces
    )


def tray():
    return fixture(
        "Receiving tray",
        [
            piece("body", (0, 0, 0.009), (0.44, 0.32, 0.018)),
            piece("rim", (0, -0.154, 0.033), (0.44, 0.012, 0.05), copies=[(0, 0.308, 0)]),
            piece("rim", (-0.214, 0, 0.033), (0.012, 0.296, 0.05), copies=[(0.428, 0, 0)]),
        ],
    )


def product(kind):
    """Shapes are defined around a base at z=0 and face local -y."""
    books = {
        "map_folio": (0.25, 0.18, 0.023),
        "paper_ream": (0.21, 0.29, 0.056),
        "bound_book": (0.17, 0.22, 0.037),
        "record_sleeve": (0.25, 0.038, 0.25),
        "cassette": (0.11, 0.073, 0.022),
        "parcel": (0.26, 0.17, 0.12),
        "mailer": (0.23, 0.15, 0.020),
        "seed_packet": (0.105, 0.035, 0.137),
        "parts_case": (0.16, 0.11, 0.045),
        "watch_box": (0.10, 0.09, 0.06),
        "mineral_box": (0.16, 0.12, 0.055),
        "game_box": (0.23, 0.19, 0.075),
        "card_deck": (0.095, 0.067, 0.025),
        "chocolate": (0.15, 0.074, 0.021),
        "folded_cloth": (0.24, 0.18, 0.055),
        "game_board": (0.40, 0.40, 0.016),
    }
    tins = {
        "tea_tin": (0.093, 0.143),
        "preserve_jar": (0.083, 0.115),
        "seed_jar": (0.075, 0.117),
        "dye_jar": (0.077, 0.106),
        "pigment_tin": (0.11, 0.118),
        "patch_tin": (0.085, 0.035),
        "ink_tin": (0.11, 0.075),
        "lens": (0.08, 0.091),
    }
    if kind in books:
        w, d, h = books[kind]
        pieces = [piece("body", (0, 0, h / 2), (w, d, h), bevel=min(0.003, h / 8))]
        if kind in ("record_sleeve", "seed_packet"):
            pieces += [
                piece("band", (0, -d / 2, h * 0.6), (w * 0.75, 0.003, h * 0.19)),
                piece("ink", (0, -d / 2 - 0.002, h * 0.27), (w * 0.44, 0.002, h * 0.035)),
            ]
        elif kind == "game_board":
            for y in range(8):
                for x in range(y % 2, 8, 2):
                    pieces.append(
                        piece(
                            "band",
                            ((x - 3.5) * 0.047, (y - 3.5) * 0.047, h + 0.001),
                            (0.047, 0.047, 0.002),
                        )
                    )
        else:
            pieces += [
                piece("band", (-w * 0.18, 0, h + 0.001), (w * 0.28, d * 0.98, 0.002)),
                piece("paper", (w * 0.14, 0.01, h + 0.001), (w * 0.32, d * 0.45, 0.002)),
                piece("ink", (w * 0.14, 0.01, h + 0.0025), (w * 0.19, 0.003, 0.002)),
            ]
    elif kind in tins:
        d, h = tins[kind]
        pieces = [
            piece("body", (0, 0, h * 0.48), (d, d, h * 0.96), "cylinder"),
            piece("band", (0, 0, h * 0.95), (d * 1.045, d * 1.045, h * 0.10), "cylinder"),
            piece("paper", (0, -d * 0.48, h * 0.49), (d * 0.56, 0.007, h * 0.38)),
            piece("ink", (0, -d * 0.52, h * 0.5), (d * 0.32, 0.002, max(0.002, h * 0.034))),
        ]
    elif kind == "spool":
        pieces = [
            piece("wood", (0, 0, 0.006), (0.078, 0.078, 0.012), "cylinder", copies=[(0, 0, 0.090)]),
            piece("body", (0, 0, 0.05), (0.062, 0.062, 0.087), "cylinder"),
            piece(
                "band",
                (0, 0, 0.05),
                (0.064, 0.064, 0.006),
                "cylinder",
                copies=[(0, 0, 0.009), (0, 0, -0.012)],
            ),
        ]
    elif kind == "glaze_tile":
        pieces = [
            piece("wood", (0, 0, 0.009), (0.088, 0.066, 0.018)),
            piece("wood", (0, 0.012, 0.053), (0.083, 0.012, 0.092)),
            piece("body", (0, 0.005, 0.071), (0.080, 0.003, 0.055)),
        ]
    elif kind == "weight":
        pieces = [
            piece("body", (0, 0, 0.033), (0.072, 0.072, 0.066), "cylinder"),
            piece("band", (0, 0, 0.080), (0.031, 0.031, 0.028), "cylinder"),
        ]
    elif kind == "camera":
        pieces = [
            piece("ink", (0, 0, 0.042), (0.133, 0.052, 0.084), bevel=0.005),
            piece("body", (0, 0, 0.086), (0.132, 0.051, 0.014)),
            piece(
                "ink", (0, -0.034, 0.047), (0.049, 0.049, 0.035), "cylinder", rotation=(90, 0, 0)
            ),
            piece("band", (0.039, 0, 0.096), (0.020, 0.020, 0.008), "cylinder"),
        ]
    elif kind == "scale":
        pieces = [
            piece("body", (0, 0, 0.032), (0.27, 0.24, 0.064), bevel=0.008),
            piece("paper", (0, 0.015, 0.078), (0.22, 0.18, 0.026)),
            piece("ink", (0, -0.104, 0.065), (0.09, 0.033, 0.007)),
        ]
    elif kind in ("magnifier", "microscope"):
        pieces = [
            piece("ink", (0, 0, 0.014), (0.16, 0.23, 0.028), bevel=0.006),
            piece("body", (0, 0.07, 0.145), (0.045, 0.045, 0.25)),
            piece("body", (0, 0.025, 0.262), (0.06, 0.12, 0.043)),
            piece("ink", (0, -0.025, 0.247), (0.050, 0.05, 0.12), "cylinder", rotation=(12, 0, 0)),
            piece("band", (0, -0.015, 0.106), (0.135, 0.115, 0.014)),
        ]
    elif kind == "sewing_machine":
        pieces = [
            piece("body", (0, 0, 0.026), (0.41, 0.22, 0.052), bevel=0.012),
            piece("body", (0.13, 0.012, 0.17), (0.078, 0.12, 0.27), bevel=0.012),
            piece("body", (0, 0.012, 0.287), (0.33, 0.12, 0.078), bevel=0.012),
            piece("band", (-0.137, 0, 0.215), (0.055, 0.079, 0.093)),
            piece("ink", (-0.137, 0, 0.136), (0.004, 0.004, 0.081)),
            piece(
                "ink", (0.187, 0.015, 0.267), (0.087, 0.087, 0.023), "cylinder", rotation=(0, 90, 0)
            ),
        ]
    elif kind == "book_press":
        pieces = [
            piece("wood", (0, 0, 0.018), (0.38, 0.30, 0.036)),
            piece("ink", (-0.15, 0, 0.139), (0.022, 0.035, 0.24), copies=[(0.30, 0, 0)]),
            piece("ink", (0, 0, 0.252), (0.33, 0.035, 0.026)),
            piece("wood", (0, 0, 0.108), (0.27, 0.23, 0.028)),
            piece("band", (0, 0, 0.20), (0.025, 0.025, 0.166), "cylinder"),
            piece("ink", (0, 0, 0.286), (0.19, 0.02, 0.018)),
        ]
    elif kind == "turntable":
        pieces = [
            piece("wood", (0, 0, 0.039), (0.40, 0.32, 0.078), bevel=0.008),
            piece("ink", (-0.043, 0, 0.083), (0.24, 0.24, 0.012), "cylinder"),
            piece("band", (-0.043, 0, 0.09), (0.067, 0.067, 0.002), "cylinder"),
            piece("paper", (0.137, 0.001, 0.095), (0.009, 0.18, 0.009), rotation=(0, 0, -12)),
        ]
    elif kind == "speaker":
        pieces = [
            piece("wood", (0, 0, 0.146), (0.16, 0.18, 0.292)),
            piece(
                "ink", (0, -0.092, 0.115), (0.111, 0.111, 0.012), "cylinder", rotation=(90, 0, 0)
            ),
            piece(
                "ink", (0, -0.092, 0.231), (0.056, 0.056, 0.012), "cylinder", rotation=(90, 0, 0)
            ),
        ]
    else:
        return None
    return fixture(kind.replace("_", " ").capitalize(), pieces)
