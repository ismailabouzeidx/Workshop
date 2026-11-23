"""Indoor production briefs. Each row names real stock, tools and a use for the clear tray."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Room:
    name: str
    family: str
    task: str
    stock: tuple[str, ...]
    bench: tuple[str, str]
    floor: tuple[str, str]
    accent: str


def brief(name, family, task, stock, bench, floor, accent):
    return Room(
        name, family, task, tuple(stock.split()), tuple(bench.split()), tuple(floor.split()), accent
    )


ROOMS = [
    brief(
        "Morning Patisserie",
        "food",
        "Pack the breakfast order",
        "croissant carrot_cake strawberry_chocolate_cake",
        "wooden_cutting_board gso_Black_Decker_Stainless_Steel_Toaster_4_Slice",
        "CoffeeCart_01 fridge",
        "#865336",
    ),
    brief(
        "Citrus Packing Room",
        "market",
        "Select ripe fruit for a mixed box",
        "food_lime_01 orange food_pomegranate_01 food_apple_01",
        "scale wooden_bowl_01",
        "hand_truck wooden_crate_01",
        "#53694b",
    ),
    brief(
        "Tea Blending Counter",
        "food",
        "Match the leaf tins to the tasting flight",
        "tea_tin tea_tin simready_dishware_mug_a01",
        "gso_Threshold_Porcelain_Teapot_White scale",
        "painted_wooden_cabinet dining_chair_02",
        "#3b645a",
    ),
    brief(
        "Preserves Kitchen",
        "food",
        "Pack labeled jars from the cooling shelf",
        "preserve_jar preserve_jar food_apple_01",
        "brass_pot_01 wooden_cutting_board",
        "electric_stove fridge",
        "#8c4b3c",
    ),
    brief(
        "Chocolate Finishing Room",
        "food",
        "Box the wrapped tasting bars",
        "chocolate chocolate chocolate",
        "scale wooden_bowl_01",
        "fridge kitchen_cabinet",
        "#6c4551",
    ),
    brief(
        "Breakfast Pantry",
        "home",
        "Set out coffee and toast for two",
        "simready_dishware_mug_a01 preserve_jar croissant",
        "gso_Black_Decker_Stainless_Steel_Toaster_4_Slice vintage_electric_kettle",
        "fridge dining_chair_02",
        "#426b78",
    ),
    brief(
        "Tailors Cutting Room",
        "studio",
        "Match thread to the fabric swatch",
        "spool folded_cloth spool",
        "sewing_machine folded_cloth",
        "abo_B07HSG7KWF obj_16f84b21656c427da7c7213aadb8d902",
        "#63766d",
    ),
    brief(
        "Yarn Dye Studio",
        "studio",
        "Collect one spool from each dye lot",
        "spool spool dye_jar",
        "scale dye_jar",
        "wooden_bucket_01 folding_wooden_stool",
        "#8c6652",
    ),
    brief(
        "Letterpress Bindery",
        "archive",
        "Collate the printed signatures",
        "paper_ream bound_book paper_ream",
        "book_press binder_notebook",
        "drawer_cabinet wooden_stool_01",
        "#3b5954",
    ),
    brief(
        "Field Map Archive",
        "archive",
        "Transfer the requested map folios",
        "map_folio paper_ream map_folio",
        "map_folio binder_notebook",
        "bookcase abo_B07HSG7KWF",
        "#61594e",
    ),
    brief(
        "Record Listening Room",
        "listening",
        "Return the auditioned records to their sleeves",
        "record_sleeve record_sleeve cassette",
        "turntable speaker",
        "sofa_02 abo_B0828FCNML",
        "#634c50",
    ),
    brief(
        "Community Tape Library",
        "listening",
        "Collect tapes for a listening session",
        "cassette cassette record_sleeve",
        "boombox cassette",
        "mid_century_lounge_chair bookcase",
        "#535d73",
    ),
    brief(
        "Mineral Study Room",
        "science",
        "Arrange hand specimens for comparison",
        "rock_07 stone_01 mineral_box",
        "microscope binder_notebook",
        "drawer_cabinet wooden_stool_01",
        "#456771",
    ),
    brief(
        "Seed Exchange",
        "market",
        "Assemble a gardener's requested seed packets",
        "seed_packet seed_packet seed_jar",
        "scale wooden_bowl_01",
        "potted_plant_02 folding_wooden_stool",
        "#456345",
    ),
    brief(
        "Clockmakers Atelier",
        "studio",
        "Sort labeled movements at the inspection bench",
        "parts_case parts_case watch_box",
        "mantel_clock_01 magnifier",
        "vintage_grandfather_clock_01 abo_B07HSG7KWF",
        "#675245",
    ),
    brief(
        "Cycle Service Bay",
        "workshop",
        "Kit service parts beside the bicycle",
        "parts_case patch_tin parts_case",
        "metal_toolbox combination_wrench",
        "bike tire_pump",
        "#45606c",
    ),
    brief(
        "Camera Rental Counter",
        "archive",
        "Pack a lens with the matching camera body",
        "lens camera lens",
        "camera binder_notebook",
        "abo_B07T9FMSSP drawer_cabinet",
        "#515763",
    ),
    brief(
        "Pigment Mixing Studio",
        "studio",
        "Select labeled pigments for a color match",
        "dye_jar pigment_tin dye_jar",
        "scale paint_can",
        "wooden_ladder_02 painted_wooden_stool",
        "#827048",
    ),
    brief(
        "Parcel Dispatch",
        "market",
        "Group incoming parcels for the next delivery",
        "parcel mailer parcel",
        "scale binder_notebook",
        "hand_truck industrial_storage_cart",
        "#465f71",
    ),
    brief(
        "Radio Service Shop",
        "workshop",
        "Kit parts for the receiver on the bench",
        "parts_case cassette parts_case",
        "vintage_radio_transceiver metal_toolbox",
        "metal_tool_chest metal_stool_02",
        "#53625a",
    ),
    brief(
        "Ceramic Sample Library",
        "archive",
        "Select matching test tiles for a firing",
        "glaze_tile glaze_tile glaze_tile",
        "clay_bowl binder_notebook",
        "painted_wooden_cabinet metal_stool_02",
        "#8a5a45",
    ),
    brief(
        "Instrument Calibration Room",
        "science",
        "Move reference weights to the scale",
        "weight weight parts_case",
        "scale magnifier",
        "metal_tool_chest abo_B07HSG7KWF",
        "#536e78",
    ),
    brief(
        "Board Game Club",
        "home",
        "Collect boxed games for the evening table",
        "game_box game_box card_deck",
        "game_board card_deck",
        "sofa_02 bookcase",
        "#685679",
    ),
    brief(
        "Printmakers Paper Store",
        "archive",
        "Select paper weights for a print run",
        "paper_ream ink_tin paper_ream",
        "book_press ink_tin",
        "drawer_cabinet folding_wooden_stool",
        "#7b5948",
    ),
]

ALIASES = {
    "fridge": "obj_19bfa41ec7f04b6488889f9dd3e44d2b",
    "orange": "obj_cbdf758f21924c168c1c3da1afed9754",
    "kitchen_cabinet": "obj_2d97e1cba6a94242ad02e3a8ca69d036",
    "bike": "obj_1eaa44e6c1904cb1baa60f122e360111",
    "bookcase": "obj_961af2daa6344e4fba0c7a4c92ff91f8",
    "paint_can": "obj_9dec0ba6f4b9475a838f3081c10943fd",
    "clay_bowl": "obj_80d295fafda644479918ad9c942bd1b7",
}
