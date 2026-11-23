"""Editable catalog arrangements for common activities. Coordinates are meters in a
local frame. A room can combine or turn these like any other batch of placements."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .convert import folder
from .tools import ID, ModelPlacement, PlacementFrame, place_batch


class Furnish(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    scene_version: int = Field(ge=0)
    id: str = Field(pattern=ID, max_length=36, description="Unique prefix for the editable pieces.")
    shelf_order: Literal["reference", "lending"] = Field(
        default="reference",
        description="Reference shelves hold series. Lending shelves mix shorter runs and returns.",
    )
    layout: Literal["reading_pair", "reference_bookcase", "radio_repair"]
    frame: PlacementFrame = Field(
        default_factory=PlacementFrame,
        description="At yaw 0 the front/approach is -y. Position the group inside the room.",
    )


def pieces(request):
    def item(role, asset, x, y, yaw=0, *, on=None, **options):
        if on:
            options.setdefault("level", "top")
        return ModelPlacement(
            id=f"{request.id}_{role}",
            asset_id=asset,
            position=(x, y),
            yaw=yaw,
            on=f"{request.id}_{on}" if on else None,
            **options,
        )

    if request.layout == "reading_pair":
        return [
            item("rug", "abo_B075Z99LDZ", 0, -0.02, scale=1.36, label="reading rug"),
            item("table", "modern_coffee_table_01", 0, -0.09),
            item("window_chair", "abo_B082VLJR5V", -0.92, 0.26, 58),
            item("aisle_chair", "abo_B07DBHC337", 0.94, 0.27, -61),
            item(
                "pages",
                "binder_notebook",
                -0.035,
                -0.30,
                -12,
                member="binder_notebook",
                on="table",
                label="open notebook",
            ),
            item("cup", "simready_dishware_mug_a01", 0.14, 0.14, 23, on="table"),
            item("lamp_table", "side_table_01", -1.47, 0.78, 4),
            item(
                "lamp",
                "simready_lamp_table_bedside_a01",
                -1.48,
                0.79,
                10,
                triangles=25_000,
                on="lamp_table",
            ),
        ]
    if request.layout == "radio_repair":
        return [
            item("bench", "painted_wooden_table", 0, 0),
            item("receiver", "vintage_radio_transceiver", 0.22, 0.15, -6, on="bench"),
            item("vise", "bench_vice_01", -0.92, -0.565, 0, on="bench", overhang=True),
            item("wrench", "adjustable_wrench", -0.52, -0.29, -65, rest_on="back", on="bench"),
            item("driver", "screwdriver", 0.22, -0.28, 67, rest_on="back", on="bench"),
            item(
                "service_notes",
                "binder_notebook",
                0.78,
                -0.23,
                9,
                member="binder_notebook",
                on="bench",
                label="service notes",
            ),
            item("parts_box", "metal_toolbox", -0.70, 0.25, 4, on="bench"),
            item("stool", "metal_stool_02", 0.24, -0.94, -12),
        ]
    # Each volume is separately selectable. Bindings sit together in reading order,
    # with space between subjects and a few recent acquisitions stacked on their sides.
    books = [item("case", "wooden_bookshelf_worn", 0, 0)]
    widths = (0.039, 0.028, 0.023, 0.025, 0.019, 0.018)
    if request.shelf_order == "reference":
        sections = (
            (1, -0.57, 28, 0.94),
            (2, -0.56, 35, 0.91),
            (3, -0.57, 31, 0.93),
            (4, -0.16, 24, 1.05),
            (5, -0.57, 37, 1.10),
            (6, -0.51, 21, 1.06),
        )
        stacks = ((1, 0.39, 3), (3, 0.40, 3), (4, -0.42, 3), (6, 0.34, 4))
    else:
        sections = (
            (1, -0.24, 22, 0.89),
            (2, -0.56, 18, 0.94),
            (2, 0.20, 11, 0.89),
            (3, -0.15, 26, 0.91),
            (4, -0.55, 23, 1.06),
            (5, 0.05, 15, 1.13),
            (6, -0.53, 25, 1.04),
        )
        stacks = ((1, -0.45, 3), (3, -0.42, 2), (4, 0.36, 3), (5, -0.36, 4), (6, 0.34, 2))
    for level, x, count, scale in sections:
        for n in range(count):
            edition = (n + level) % len(widths)
            width = widths[edition] * scale
            books.append(
                item(
                    f"vol_{len(books):02}",
                    "book_encyclopedia_set_01",
                    x + width / 2,
                    -0.115 + 0.003 * (n % 3),
                    member=f"book{edition + 1:02}",
                    on="case",
                    level=level,
                    scale=scale,
                    label="reference book",
                )
            )
            x += width + 0.001
    for level, x, count in stacks:
        support = "case"
        for n in range(count):
            role = f"atlas_{len(books)}"
            books.append(
                item(
                    role,
                    "book_encyclopedia_set_01",
                    x + 0.004 * n,
                    -0.07,
                    4 * n - 5,
                    member=f"book{1 + n:02}",
                    rest_on="right",
                    on=support,
                    level=level if n == 0 else "top",
                    label="bound atlas",
                )
            )
            support = role
    return books


def furnish(runtime, request):
    models = pieces(request)
    missing = sorted(
        {m.asset_id for m in models if not (folder(m.asset_id) / "manifest.json").is_file()}
    )
    if missing:
        raise ValueError(
            f"Fetch these model IDs with fetch_asset before furnishing: {', '.join(missing)}."
        )
    return place_batch(
        runtime,
        request.scene_version,
        models,
        request.frame,
        instance_label="reference book" if request.layout == "reference_bookcase" else None,
    )
