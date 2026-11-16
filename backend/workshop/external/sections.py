"""One set of catalog sections for every asset source: Poly Haven's own.

Poly Haven files its assets under curated sections (Furniture/Seating, Food & Kitchen/
Tableware, Wood/Boards & Planks...) that agents already browse. The other sources file
theirs their own ways: Amazon by product type, Objaverse by ObjaTHOR's category and the
AI2-THOR type it stands in for, Google's scans by a few broad kinds, ambientCG by material.
Each of their assets goes into a Poly Haven section by the terms below, matched against
its source's most telling field first (a product type, a category, a scan's name), then
its other fields. A few sections Poly Haven lacks hold what the other sources have plenty
of: rugs and textiles, bathroom and cleaning things, packaged goods, aircraft, bows and
arrows, and textures' decals and surface wear.
"""

import re

# (section, terms), an underscore joining a term's words; terms are singular, as a field's
# plurals are made. Within one field the longest term found wins ("coffee table" over
# "coffee"), then the last, as a name ends in what the thing is: a "porcelain coffee mug"
# is a mug, a "lamp table" a table. What comes after "with" or "for" only adds to it: an
# "ottoman with tray" is an ottoman.
MODEL_RULES = (
    (
        "Lighting/Ceiling",
        "chandelier ceiling_light ceiling_lamp light_fixture ceiling_fan pendant_light "
        "pendant_lamp",
    ),
    ("Lighting/Wall", "sconce wall_lamp wall_light"),
    ("Lighting/Street & Outdoor", "streetlight street_light street_lamp lamppost lamp_post"),
    ("Lighting/Floor & Desk", "floor_lamp desk_lamp table_lamp lamp lampshade floorlamp desklamp"),
    ("Lighting/Portable", "lantern candle flashlight torch candlestick candle_holder string_light"),
    ("Lighting/Bulbs & Fittings", "bulb lightbulb light_bulb light_switch"),
    ("Furniture/Beds", "bed headboard mattress bed_frame crib bunk bunk_bed cradle"),
    (
        "Furniture/Seating",
        "chair sofa couch armchair arm_chair stool bench ottoman bean_bag bean_bag_chair recliner "
        "loveseat seat stool_seating footstool sectional chaise",
    ),
    (
        "Furniture/Tables",
        "table desk nightstand console counter countertop counter_top coffee_table side_table "
        "dining_table end_table",
    ),
    (
        "Furniture/Storage Furniture",
        "shelf shelving bookshelf bookcase cabinet dresser wardrobe drawer sideboard cupboard rack "
        "shelving_unit clothes_rack coat_rack storage_rack bottle_rack storage_drawer tv_stand "
        "safe locker jewelry_storage buffet credenza cart trolley handcart hand_truck kitchen_cart "
        "hook storage_hook",
    ),
    (
        "Electronics & Appliances/Audio & Video",
        "television tv speaker headphone headset radio radio_receiver cd disc disk record_player "
        "phonograph phonograph_record cassette videotape tape_player tape_recorder remote_control "
        "camera camera_lens webcam projector gramophone microphone sound_and_recording_equipment "
        "display_mount media_case",
    ),
    (
        "Electronics & Appliances/Computing",
        "laptop computer desktop monitor keyboard mouse cellphone cell_phone phone smartphone "
        "tablet printer router hub cable usb charger hard_drive drive computer_chip circuit "
        "circuit_board motherboard ink_cartridge typewriter game_console videogame_console "
        "nintendo flash_drive floppy_disk electronic_device computer_add_on mouse_pad mousepad "
        "game_cartridge",
    ),
    (
        "Electronics & Appliances/Home Appliances",
        "microwave fridge refrigerator oven stove toaster washing_machine clothes_dryer dryer "
        "dishwasher fan electric_fan air_conditioner dehumidifier humidifier vacuum vacuum_cleaner "
        "coffee_maker coffee_machine blender kettle iron heater pressure_cooker",
    ),
    (
        "Electronics & Appliances/Clocks & Timepieces",
        "clock alarm_clock wall_clock watch wristwatch pocket_watch hourglass",
    ),
    (
        "Electronics & Appliances/Devices & Instruments",
        "microscope telescope scale thermometer calculator meter globe binoculars cash_register "
        "tape_measure measuring_stick",
    ),
    (
        "Decor & Art/Rugs & Textiles",
        "rug carpet pillow cushion curtain blanket throw tapestry doormat furniture_cover placemat "
        "place_mat quilt duvet bedspread mat slipcover",
    ),
    (
        "Decor & Art/Wall Decor",
        "wall_art painting poster frame picture_frame mirror home_mirror picture canvas artwork "
        "photo photograph brass_plaque wreath flag",
    ),
    (
        "Decor & Art/Vases & Vessels",
        "vase planter urn flowerpot flower_pot plant_pot plant_container plant_saucer planter_pot "
        "planter_bowl garden_pot orchid_pot",
    ),
    ("Decor & Art/Sculptures & Figurines", "statue sculpture figurine bust figure character"),
    (
        "Decor & Art/Ornaments",
        "ornament christmas_tree_ornament trophy trophy_cup award medal medallion crystal gemstone "
        "artifact mask house_model gingerbread_house seashell shell fossil crown bead pinecone "
        "cross room_decor table_top_decor",
    ),
    (
        "Bathroom & Cleaning",
        "toilet sink bathtub shower shower_head shower_curtain faucet soap soap_bar soap_bottle "
        "soap_dish toilet_paper paper_towel paper_towel_roll plunger sponge dish_sponge "
        "spray_bottle scrub_brush broom mop detergent toothbrush toothpaste towel hand_towel "
        "bath_sheet washcloth dishtowel towel_holder hand_towel_holder laundry_hamper "
        "janitorial_supply pump_dispenser dish_drainer dish_rack drying_mat shampoo conditioner "
        "lotion serum deodorant razor cosmetic makeup mascara lipstick haircolor hair_color "
        "perfume",
    ),
    (
        "Food & Kitchen/Tableware",
        "mug cup plate bowl glass dish teapot tray saucer pitcher jug wine_glass drinking_cup "
        "dishware_bowl drink_coaster coaster salt_shaker pepper_shaker ramekin gravy_boat",
    ),
    (
        "Food & Kitchen/Utensils",
        "fork spoon knife butter_knife steak_knife cutlery spatula ladle whisk chopstick corkscrew "
        "bottle_opener can_opener eggbeater",
    ),
    (
        "Food & Kitchen/Cookware",
        "pan pot skillet wok saucepan cutting_board frying_pan saute_fry_pan frypan",
    ),
    (
        "Food & Kitchen/Produce",
        "apple banana potato tomato lettuce fruit vegetable orange_fruit lemon carrot onion pear "
        "pumpkin egg watermelon pineapple peach gourd avocado melon mango grape bell_pepper "
        "cauliflower broccoli corn mushroom strawberry lime kiwi plum cherry cucumber bread "
        "croissant",
    ),
    (
        "Food & Kitchen/Prepared Food",
        "bread cake pizza burger sandwich donut cookie icecream ice_cream lollipop candy sushi "
        "cheese chocolate sausage hot_dog",
    ),
    (
        "Food & Kitchen/Drinks",
        "wine beer soda juice coffee tea iced_tea milk beverage drink fruit_juice orange_juice "
        "chocolate_milk wine_bottle beer_can beer_bottle sparkling_water",
    ),
    ("Food & Kitchen/Packaged & Pantry", "packet aluminum_foil cereal snack fruit_snack cracker"),
    (
        "Containers & Storage/Cans, Tins & Bottles",
        "bottle can tin jar canister cannister water_bottle thermos thermos_bottle flask canteen "
        "milk_can pill_bottle bottle_cap bottle_and_can_and_cup",
    ),
    ("Containers & Storage/Barrels & Drums", "barrel drum keg"),
    (
        "Containers & Storage/Baskets & Buckets",
        "basket bucket bin garbage_can trash_can wastebasket laundry_basket hamper fruit_basket",
    ),
    (
        "Containers & Storage/Boxes & Crates",
        "box crate carton chest storage_box tissue_box case container package present hatbox "
        "matchbox cooler lunchbox storage_cube fabric_cube",
    ),
    ("Containers & Storage/Tanks & Jerrycans", "jerrycan gas_can fuel_can propane_tank"),
    ("Containers & Storage/Packaged Goods", "consumer_goods supplement vitamin capsule"),
    (
        "Apparel & Personal Items/Bags & Luggage",
        "bag backpack suitcase luggage purse handbag briefcase clutch_bag satchel pouch tote_bag "
        "duffel_bag carrying_case_or_bag",
    ),
    (
        "Apparel & Personal Items/Headwear",
        "hat cap helmet baseball_cap visor headscarf football_helmet",
    ),
    (
        "Apparel & Personal Items/Clothing & Footwear",
        "shoe boot sneaker sandal slipper flip_flop shirt jacket dress coat sock glove sweater "
        "sweatshirt blouse skirt pants trousers shorts jumpsuit vest swimsuit tank_top belt scarf "
        "cloth clothing dress_suit jeans hoodie",
    ),
    (
        "Apparel & Personal Items/Accessories",
        "keychain key_chain keyring key glasses eyeglasses sunglasses spectacles goggles wallet "
        "credit_card keycard identity_card business_card jewelry jewellery ring earring bracelet "
        "necklace pendant charm umbrella badge belt_buckle money coin dollar token collar "
        "animal_collar dog_collar",
    ),
    (
        "Apparel & Personal Items/Mobility & Medical",
        "wheelchair crutch stretcher hospital medical stethoscope syringe walking_stick "
        "walking_cane cane professional_healthcare body_positioner first_aid",
    ),
    (
        "Office & Stationery/Books & Documents",
        "book notebook magazine newspaper document binder file_folder folder",
    ),
    (
        "Office & Stationery/Stationery & Supplies",
        "pen pencil stapler scissors tape marker eraser paintbrush crayon whiteboard chalkboard "
        "bulletin_board corkboard pinboard writing_board office_products desk_caddy desk_organizer "
        "easel",
    ),
    # Toy makers among Google's scans: a "Melissa Doug Shape Sorting Clock" is a toy.
    (
        "Leisure/Games & Toys",
        "toy teddy_bear doll puzzle lego game plush dice chess chessboard chess_piece die robot "
        "card trading_card board_game water_gun pacifier rattle action_figure melissa_doug "
        "schleich granimals vtech leapfrog leap_frog fisher_price hasbro playmobil imaginext nerf",
    ),
    (
        "Leisure/Sports",
        "ball basket_ball basketball football soccer_ball baseball baseball_bat bat racket tennis "
        "tennis_racket golf golf_ball skateboard surfboard dumbbell sporting_goods volleyball "
        "frisbee bowling_pin exercise exercise_mat fitness fitness_bench rowing_machine treadmill "
        "paddle fishing_rod roller_skate ice_skate dartboard basketball_backboard golf_club",
    ),
    ("Leisure/Musical Instruments", "guitar piano violin trumpet saxophone flute harp ukulele"),
    ("Nature/Trees", "tree"),
    (
        "Nature/Plants",
        "plant houseplant house_plant flower cactus succulent bush fern artificial_plant bouquet",
    ),
    ("Nature/Rocks & Stone", "rock stone boulder pebble"),
    ("Nature/Logs, Branches & Roots", "log branch stump root driftwood stick"),
    (
        "Nature/Wildlife",
        "animal fish duck bird insect butterfly shark dog cat horse cow deer bear spider squirrel "
        "raccoon racoon elephant rhino lion tiger giraffe zebra dinosaur eagle owl bone skull "
        "skeleton",
    ),
    ("Tools & Equipment/Power Tools", "drill grinder chainsaw power_tool"),
    (
        "Tools & Equipment/Garden Tools",
        "shovel spade rake hose wheelbarrow watering_can pitchfork lawnmower lawn_mower trowel hoe",
    ),
    (
        "Tools & Equipment/Hand Tools",
        "hammer wrench screwdriver pliers saw handsaw tool crowbar chisel clamp mallet axe ax "
        "hand_axe pick_axe pickaxe pocketknife",
    ),
    ("Tools & Equipment/Workshop Equipment", "ladder workbench vise toolbox anvil sawhorse"),
    (
        "Industrial & Infrastructure/Traffic & Safety",
        "traffic_cone cone sign street_sign road_sign fire_extinguisher extinguisher hydrant "
        "fire_hydrant",
    ),
    ("Industrial & Infrastructure/Electrical", "battery generator transformer outlet"),
    ("Industrial & Infrastructure/Pipes & Ducts", "pipe duct valve"),
    ("Architecture/Doors", "door doorway doorframe door_frame"),
    ("Architecture/Windows & Shutters", "window shutter"),
    ("Architecture/Fences & Barriers", "fence railing barrier"),
    ("Architecture/Gates", "gate"),
    (
        "Architecture/Outdoor Structures",
        "gazebo pergola canopy shelter freestanding_shelter tent birdhouse shed pavilion",
    ),
    ("Architecture/Facades & Modules", "column pillar arch staircase stairs"),
    (
        "Vehicles & Transport/Road Vehicles",
        "car truck bus motorcycle bicycle bike scooter van wagon stroller tractor",
    ),
    (
        "Vehicles & Transport/Parts & Accessories",
        "wheel tire tyre auto_accessory license_plate steering_wheel car_seat booster_seat",
    ),
    ("Vehicles & Transport/Watercraft", "boat ship canoe kayak sailboat"),
    ("Vehicles & Transport/Aircraft", "airplane aircraft helicopter jet drone"),
    ("Weapons/Bladed", "sword dagger blade lightsaber light_saber katana"),
    ("Weapons/Firearms", "gun rifle pistol revolver shotgun"),
    ("Weapons/Blunt & Impact", "club mace"),
    ("Weapons/Bows & Arrows", "arrow bow_weapon arrow_head arrowhead"),
    ("Weapons", "weapon"),
    # Amazon's European listings, when only their names say what they are.
    (
        "Furniture/Seating",
        "silla sedia poltrona poggiapiedi taburete canapé divano sofá stuhl sessel hocker",
    ),
    ("Furniture/Tables", "mesa tavolo tavolino escritorio scrivania tisch"),
    ("Furniture/Storage Furniture", "armario cómoda kommode estantería scaffale"),
)
# ambientCG files its materials by what they are (Tiles, Paving Stones, Wood Floor...).
TEXTURE_RULES = (
    ("Ceramic/Terrazzo & Mosaic", "terrazzo mosaic"),
    ("Ceramic/Roofing", "roofing_tile roof"),
    ("Ceramic/Glazed Tiles", "tile porcelain"),
    ("Ceramic/Terracotta", "clay terracotta glazed_terracotta"),
    ("Stone/Cobblestone & Paving", "paving_stone paving cobblestone tactile_paving pathway"),
    ("Stone/Slabs & Tiles", "marble onyx travertine granite"),
    ("Stone/Rock & Cliffs", "rock lava"),
    ("Brick & Block/Clay Brick", "brick"),
    ("Ground & Terrain/Gravel & Pebbles", "gravel pebble"),
    ("Ground & Terrain/Grass & Vegetation", "grass moss"),
    ("Ground & Terrain/Snow", "snow ice"),
    ("Ground & Terrain/Sand", "sand"),
    ("Ground & Terrain/Forest Floor", "scattered_leaf leaf_litter wood_chip"),
    ("Ground & Terrain/Soil & Mud", "ground soil mud dirt"),
    ("Wood", "wood painted_wood"),
    ("Wood/Bark", "bark"),
    ("Wood/Engineered Wood", "chipboard plywood cork"),
    ("Wood/Boards & Planks", "wood_floor plank wood_siding bamboo"),
    ("Metal", "metal painted_metal rust pipe rail chainmail"),
    ("Metal/Sheet & Corrugated", "corrugated_steel corrugated sheet_metal foil"),
    ("Metal/Plate & Grating", "diamond_plate metal_plate metal_walkway grate"),
    ("Textiles & Leather", "fabric"),
    ("Textiles & Leather/Carpet & Matting", "carpet tatami"),
    ("Textiles & Leather/Leather", "leather"),
    ("Textiles & Leather/Woven", "wicker net rope"),
    ("Concrete/Plaster & Stucco", "painted_plaster plaster paint facade"),
    ("Concrete/Cast Walls & Floors", "concrete"),
    ("Asphalt & Bitumen/Roads", "road"),
    ("Asphalt & Bitumen/Asphalt", "asphalt"),
    ("Plastic & Rubber/Foam", "styrofoam foam acoustic_foam sponge"),
    ("Plastic & Rubber/Rubber", "rubber"),
    ("Plastic & Rubber", "plastic"),
    ("Paper & Card/Wallpaper", "wallpaper"),
    ("Paper & Card", "paper cardboard"),
    ("Organic/Thatch & Reed", "thatched_roof thatch"),
    ("Organic/Food", "pizza candy"),
    ("Organic", "leaf shell ivory flower_set stick_set"),
    ("Decals & Signs", "sign sticker painting payment_card christmas_tree_ornament"),
    ("Surface Wear", "surface_imperfection fingerprint smear scratch footstep chip"),
)
# Words that name a colour, brand or finish rather than a thing ("jet black", "gun metal").
NOT_THINGS = {
    ("jet", "black"),
    ("gun", "metal"),
    ("rose", "gold"),
    ("stone", "beam"),
    ("arm", "hammer"),
    ("stool", "softener"),
}
# Words after which a name lists what the thing has or is for.
ADDED = {"with", "for", "including", "includes", "featuring"}
OTHER = "Other"


def _compile(rules):
    """{term's words: section}, keeping a term's first section."""
    terms = {}
    for section, words in rules:
        for term in words.split():
            terms.setdefault(tuple(term.split("_")), section)
    return terms


_TERMS = {"models": _compile(MODEL_RULES), "textures": _compile(TEXTURE_RULES)}
_VOCABULARY = {kind: {word for term in terms for word in term} for kind, terms in _TERMS.items()}
_LONGEST = max(len(term) for terms in _TERMS.values() for term in terms)


def _words(text, vocabulary):
    """A field's words: CamelCase and snake_case split, as THOR and Amazon write them, and
    a plural made singular when only the singular is a term ("boxes" is a box). Accented
    letters stay in their word: "Catégories" holds no cat."""
    text = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", str(text))
    words = []
    for word in re.findall(r"[^\W_]+", text.lower()):
        if word not in vocabulary:
            for ending, replacement in (("ves", "f"), ("es", ""), ("s", "")):
                singular = word[: -len(ending)] + replacement
                if word.endswith(ending) and singular in vocabulary:
                    word = singular
                    break
        words.append(word)
    for start in range(len(words) - 1):
        if (words[start], words[start + 1]) in NOT_THINGS:
            words[start] = words[start + 1] = ""
    return words


def section(kind, *fields):
    """The section of an asset, from its fields in order of how telling they are."""
    terms = _TERMS.get(kind)
    if terms is None:
        return OTHER
    for field in fields:
        words = _words(field, _VOCABULARY[kind])
        added = next((i for i, word in enumerate(words) if word in ADDED), len(words))
        found = _found(terms, words[:added]) or _found(terms, words)
        if found:
            return max(found)[2]
    return OTHER


# Catalog terms that read oddly as a label: Amazon's product types.
SAID = {"stool seating": "stool", "dishware bowl": "bowl", "drinking cup": "cup"}


def thing(kind, *fields):
    """What an asset is, in its fields' own words: the most telling term (a 'coffee table'
    before a 'table'), from the first field that names one, or None."""
    terms = _TERMS.get(kind)
    if terms is None:
        return None
    for field in fields:
        words = _words(field, _VOCABULARY[kind])
        added = next((i for i, word in enumerate(words) if word in ADDED), len(words))
        found = _named(terms, words[:added]) or _named(terms, words)
        if found:
            term = " ".join(max(found)[2])
            return SAID.get(term, term)
    return None


def _named(terms, words):
    """(length, position, term) of each term among the words."""
    return [
        (size, start, term)
        for size in range(1, _LONGEST + 1)
        for start in range(len(words) - size + 1)
        if (term := tuple(words[start : start + size])) in terms
    ]


def _found(terms, words):
    """(length, position, section) of each term among the words."""
    return [
        (size, start, terms[term])
        for size in range(1, _LONGEST + 1)
        for start in range(len(words) - size + 1)
        if (term := tuple(words[start : start + size])) in terms
    ]
