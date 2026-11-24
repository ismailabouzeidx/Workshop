"""Build and verify indoor Workshop projects from the local catalog.

PYTHONPATH=backend python scripts/generate_indoor_rooms.py OUTPUT [--layout Island] [--room NAME]
Each portable project contains the editable world, physical report, two views and timings.
"""

import argparse
import hashlib
import io
import json
import math
import random
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from indoor.fixtures import fixture, piece, product, shelving, tray
from indoor.gallery import publish
from indoor.interiors import INTERIORS, InteriorBrief, compose
from indoor.rooms import ALIASES, ROOMS
from PIL import Image
from workshop.external import catalogs, polyhaven
from workshop.projects import create_project, open_project, save_project
from workshop.scene import LightDefinition, OpeningView, SceneLook, SkyDefinition, Snapshot
from workshop.worlds.check import check
from workshop.worlds.compose import model_entity, structure_entity, yaw_quaternion
from workshop.worlds.sky import prepare as prepare_sky
from workshop.worlds.structures import StructureSpec
from workshop.worlds.views import draw

# Bench, stock shelving, dispatch console, two freestanding pieces, room size.
# An approach from the door at the south stays open in each plan.
PLANS = {
    "Island": (
        (-0.42, -0.03, 0),
        (-0.98, 2.22, 0),
        (2.89, -0.32, -90),
        (1.84, 1.96, -7),
        (-2.65, -0.04, 78),
        (6.9, 5.4),
    ),
    "Galley": (
        (-2.72, 0.12, 90),
        (-0.60, 2.13, 0),
        (2.67, -0.42, -90),
        (1.95, 1.72, -12),
        (-1.34, -1.85, 23),
        (6.7, 5.2),
    ),
    "Bay": (
        (0.37, 1.92, 0),
        (-2.84, 0.58, 90),
        (2.78, -0.62, -90),
        (2.32, 1.83, -23),
        (-1.52, -1.76, 17),
        (7.0, 5.4),
    ),
    "Peninsula": (
        (0.67, 0.13, -90),
        (-1.01, 2.19, 0),
        (-2.81, -0.64, 90),
        (1.97, 1.90, -3),
        (2.73, -1.28, -65),
        (7.0, 5.6),
    ),
    "Stockroom": (
        (-0.55, 2.12, 0),
        (-3.05, -0.2, 90),
        (2.99, -0.64, -90),
        (2.26, 2.04, 0),
        (-2.60, -2.23, 12),
        (7.6, 5.8),
    ),
}
FLOORS = dict(
    food="terracotta_floor_tiles",
    market="concrete_floor_03",
    home="acg_woodfloor012",
    studio="old_wooden_floor_03",
    archive="wood_floor",
    listening="acg_woodfloor012",
    science="large_grey_tiles",
    workshop="hangar_concrete_floor",
)
STOCK_COLORS = ("#b77854", "#7d8b67", "#637e93", "#c4a257", "#92616c", "#73948d")
BASE = 0.01


def world(zone, x=0, y=0, z=0):
    a = math.radians(zone[2])
    return (
        zone[0] + x * math.cos(a) - y * math.sin(a),
        zone[1] + x * math.sin(a) + y * math.cos(a),
        z,
    )


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


@lru_cache(maxsize=4)
def daylight(hdri):
    ensure_asset("hdris", hdri)
    return prepare_sky(hdri)


def ensure_asset(section, asset):
    if not (polyhaven.cache_root() / section / asset / "manifest.json").is_file():
        catalogs.fetch(asset)


def sky(store, hdri):
    data, intensity, _, manifest = daylight(hdri)
    with Image.open(io.BytesIO(data)) as picture:
        ref = store.add(
            data,
            "image/png",
            width=picture.width,
            height=picture.height,
            source=hdri,
            license=manifest.get("license", "CC0-1.0"),
        )
    return SkyDefinition(hdri=hdri, cube=ref, light=intensity, credit=manifest.get("credit"))


class Interior:
    def __init__(self, project, room, layout):
        self.room = room
        self.layout = layout
        self.store = project.assets()
        self.entities = list(project.document.scene.entities)
        self.templates = {}
        self.picks = []
        seed = int.from_bytes(hashlib.sha256((room.name + layout).encode()).digest()[:8])
        self.rng = random.Random(seed)

    def structure(self, id, form, spec, pos, yaw, surfaces):
        for surface in surfaces.values():
            name = surface["look"] if isinstance(surface, dict) else surface
            if not name.startswith("#"):
                ensure_asset("textures", name)
        item = structure_entity(self.store, id, form, spec, pos, yaw, surfaces)
        self.entities.append(item)
        return item

    def furniture(self, id, spec, zone, surfaces):
        return self.structure(id, "fixture", spec, world(zone, z=BASE), zone[2], surfaces)

    def stock_template(self, kind, color):
        key = (kind, color)
        if key not in self.templates:
            spec = product(kind)
            if spec:
                palette = dict(
                    body=STOCK_COLORS[color],
                    paper="#e8dfc9",
                    band=self.room.accent,
                    wood="oak_veneer_01",
                    ink="#353b3c",
                )
                used = {p.surface for p in spec.fixture.pieces}
                item = structure_entity(
                    self.store,
                    "prototype",
                    "fixture",
                    spec,
                    (0, 0, 0),
                    0,
                    {p: palette[p] for p in used},
                )
            else:
                asset = ALIASES.get(kind, kind)
                ensure_asset("models", asset)
                item, _ = model_entity(self.store, "prototype", asset, (0, 0, 0), 0)
            self.templates[key] = item
        return self.templates[key]

    def stock(self, id, kind, zone, x, y, z, yaw=0, color=0, mass=0, support=None):
        template = self.stock_template(kind, color)
        recipe = json.loads(template.recipe)
        recipe["yaw"] = zone[2] + yaw
        if support and not mass:
            recipe["contact_support"] = support
        item = template.model_copy(
            update=dict(
                id=id,
                position=world(zone, x, y, z),
                quaternion=yaw_quaternion(zone[2] + yaw),
                mass=mass,
                recipe=json.dumps(recipe),
            )
        )
        self.entities.append(item)
        if mass:
            self.picks.append(id)
        return item

    def stock_shelves(self, support, zone, width, depth, levels, reserve=False):
        """Face similar items together. Keep space between lots and behind the working stock."""
        stackable = {
            "map_folio",
            "paper_ream",
            "bound_book",
            "mailer",
            "parts_case",
            "mineral_box",
            "folded_cloth",
            "game_box",
            "card_deck",
            "chocolate",
            "cassette",
        }
        for tier, level in enumerate(levels):
            # A high shelf has fewer lots. Chest-height shelves carry the open stock.
            lots = 2 if tier == len(levels) - 1 or self.room.family == "archive" else 3
            bay = (width - 0.23) / lots
            for lot in range(lots):
                kind = self.room.stock[(tier + lot) % len(self.room.stock)]
                color = (tier + lot) % len(STOCK_COLORS)
                sx, sy, sz = self.stock_template(kind, color).size
                # Store LPs like files, edge-on to the aisle, as at a record store.
                yaw = 90 if kind == "record_sleeve" else 0
                if yaw:
                    sx, sy = sy, sx
                gap = 0.012 if kind in stackable or yaw else self.rng.uniform(0.026, 0.055)
                cols = min(4, max(1, int((bay - 0.07) / (sx + gap))))
                if tier == len(levels) - 1:
                    cols = max(1, cols - 1)
                rows = (
                    2
                    if (reserve or self.room.family in ("food", "market"))
                    and 2 * sy + 0.10 <= depth - 0.12
                    else 1
                )
                pile = min(3, int(0.30 / sz)) if kind in stackable and rows == 1 else 1
                # Limit each lot to six physical pieces. A withdrawn item leaves its slot open.
                cols = min(cols, max(1, 6 // (rows * max(1, pile))))
                front = -depth / 2 + 0.065 + sy / 2
                edge = -width / 2 + 0.115 + bay * lot + self.rng.uniform(0.012, 0.045)
                for row in range(rows):
                    for col in range(cols):
                        copies = self.rng.randint(1, pile) if pile > 1 else 1
                        if row == 0 and col == cols - 1 and cols > 2 and self.rng.random() < 0.40:
                            continue
                        base = BASE + level
                        on = support
                        for copy in range(copies):
                            id = f"{support}_{tier}_{lot}_{row}_{col}_{copy}"
                            self.stock(
                                id,
                                kind,
                                zone,
                                edge + sx / 2 + col * (sx + gap),
                                front + row * (sy + 0.037),
                                base,
                                yaw,
                                color,
                                support=on,
                            )
                            base += sz
                            on = id

    def furnish(self, project):
        r = self.room
        bench, rack, console, hero, assistant, (w, d) = PLANS[self.layout]
        v = list(PLANS).index(self.layout) % 4
        pane = 2 if r.family in ("workshop", "science", "market") else 4
        windows = [
            dict(wall="+y", offset=-0.78, width=2.2, height=1.00, sill=1.68, panes=pane),
            dict(wall="-x", offset=0.05, width=1.65, height=1.05, sill=1.47, panes=2),
        ]
        self.structure(
            "room",
            "room",
            StructureSpec(
                size=(w, d),
                height=2.95,
                ceiling=True,
                panel_height=0.79 if r.family in ("home", "listening", "archive") else 0,
                openings=[dict(wall="-y", offset=-0.26, width=1.20, height=2.24), *windows],
            ),
            (0, 0, 0),
            0,
            dict(
                floor=dict(look=FLOORS[r.family], tile=2.25),
                walls=("#e4d7bf", "#cfd8cc", "#ddd4c8", "#d2d9da")[v],
                trim=r.accent,
                ceiling="#ece8df",
            ),
        )
        colors = dict(frame=r.accent, board="oak_veneer_01" if r.family != "science" else "#d5d9d1")
        self.furniture("worktable", shelving(2.40, 0.99, (0.27, 0.89), r.family), bench, colors)
        self.furniture(
            "stock_rack",
            shelving(2.62, 0.55, (0.26, 0.68, 1.10, 1.52, 1.94), r.family),
            rack,
            colors,
        )
        self.furniture("dispatch", shelving(1.75, 0.71, (0.22, 0.83), r.family), console, colors)
        for i, (kind, x, y) in enumerate(zip(r.bench, (-0.71, 0.1), (0.07, 0.20))):
            self.stock(f"equipment_{i + 1}", kind, bench, x, y, BASE + 0.89, support="worktable")
        self.structure(
            "receiving_tray",
            "fixture",
            tray(),
            world(bench, 0.84, -0.01, BASE + 0.89),
            bench[2],
            dict(body="#c1ac88", rim=r.accent),
        )
        # Unfinished work belongs on the front of the bench. The right-hand tray stays empty.
        for i in range(3):
            self.stock(
                f"pick_{i + 1}",
                r.stock[i % len(r.stock)],
                bench,
                -0.61 + i * 0.36,
                -0.31,
                BASE + 0.892,
                self.rng.uniform(-3, 3),
                i,
                0.12,
            )
        for i, kind in enumerate(r.floor):
            zone = (hero, assistant)[i]
            if self.layout == "Bay" and kind in ("CoffeeCart_01", "sofa_02", "bike"):
                zone = (2.78, 1.53, -90)
            item = self.stock(f"floor_{i + 1}", kind, zone, 0, 0, BASE)
            a = math.radians(zone[2])
            dx, dy = item.size[:2]
            # Keep rotated stock inside the finished wall, including its baseboard.
            hx = (abs(math.cos(a)) * dx + abs(math.sin(a)) * dy) / 2 + 0.12
            hy = (abs(math.sin(a)) * dx + abs(math.cos(a)) * dy) / 2 + 0.12
            x = min(max(zone[0], -w / 2 + hx), w / 2 - hx)
            y = min(max(zone[1], -d / 2 + hy), d / 2 - hy)
            self.entities[-1] = item.model_copy(update={"position": (x, y, BASE)})
        # Set up a third task-specific zone along the front wall. It has its own
        # tools and a clear approach from the door, away from the handling table.
        side = (
            (1.54, -d / 2 + 0.80, 180)
            if self.layout != "Peninsula"
            else (-1.68, -d / 2 + 0.80, 180)
        )
        if self.layout == "Bay":
            side = (1.35, -d / 2 + 0.80, 180)
        floor_item, tools = {
            "food": ("wooden_table_02", ("wooden_cutting_board", "wooden_spoon")),
            "market": ("abo_B07B86VTX4", ("wicker_basket_02", "scale")),
            "archive": ("metal_office_desk", ("binder_notebook", "bound_book")),
            "listening": ("abo_B074KMW499", ("speaker", "turntable")),
            "studio": (
                "wooden_table_02",
                ("binder_notebook", "spool")
                if r.name.startswith(("Tailors", "Yarn"))
                else ("binder_notebook", "magnifier"),
            ),
            "science": ("metal_office_desk", ("microscope", "mineral_box")),
            "workshop": ("wooden_table_02", ("metal_toolbox", "Drill_01")),
            "home": (
                "abo_B07B87J7L3",
                ("card_deck", "game_box")
                if r.name.startswith("Board")
                else ("simready_dishware_mug_a01", "carved_wooden_plate"),
            ),
        }[r.family]
        table = self.stock("side_station", floor_item, side, 0, 0, BASE)
        for k, tool in enumerate(tools):
            self.stock(
                f"side_tool_{k + 1}",
                tool,
                side,
                (k - 0.5) * table.size[0] * 0.47,
                0,
                BASE + table.size[2],
                (k - 0.5) * 7,
                k,
                support="side_station",
            )
        # A second surface holds packed output or items waiting for quality control.
        for j, z in enumerate((0.22, 0.83)):
            for i in range(4 if j == 0 else 3):
                self.stock(
                    f"dispatch_{j}_{i}",
                    r.stock[(i + j + v) % len(r.stock)],
                    console,
                    -0.60 + i * 0.35,
                    (-0.06, 0.07)[i % 2],
                    BASE + z + (0 if j == 0 else 0.002),
                    self.rng.uniform(-4, 4),
                    (i + j) % 6,
                    mass=0.12 if j else 0,
                    support="dispatch",
                )
        for i in range(3):
            self.stock(
                f"work_supply_{i}",
                r.stock[(i + v) % len(r.stock)],
                bench,
                -0.64 + 0.61 * i,
                0.05,
                BASE + 0.27,
                4 * i,
                i,
                support="worktable",
            )
        self.stock_shelves("stock_rack", rack, 2.62, 0.55, (0.26, 0.68, 1.10, 1.52, 1.94))
        if self.layout == "Stockroom":
            gondola = (0.08, -0.25, 0)
            levels = (0.24, 0.65, 1.06, 1.47)
            self.furniture(
                "reserve_stock", shelving(2.82, 0.80, levels, "workshop"), gondola, colors
            )
            self.stock_shelves("reserve_stock", gondola, 2.82, 0.80, levels, reserve=True)
        self.structure(
            "work_order",
            "sign",
            StructureSpec(
                width=1.1,
                height=0.42,
                thickness=0.024,
                sign=dict(title=r.name.upper(), lines=[r.task], paper=r.accent, ink="#fff2d5"),
            ),
            (1.60, d / 2 - 0.094, 1.72),
            0,
            dict(frame="#745b42"),
        )
        # Physical luminaire and separate photometric light share their installation point.
        light = fixture(
            "Twin ceiling luminaire",
            [
                piece("metal", (0, 0, 0.054), (1.06, 0.19, 0.065)),
                piece("diffuser", (0, -0.05, 0.016), (0.99, 0.048, 0.032), copies=[(0, 0.1, 0)]),
            ],
        )
        self.structure(
            "ceiling_lamp",
            "fixture",
            light,
            (bench[0] * 0.55, bench[1] * 0.55, 2.863),
            bench[2],
            dict(metal="#727879", diffuser="#f6ecd4"),
        )
        e = self.entities[-1]
        self.entities[-1] = e.model_copy(
            update={"recipe": json.dumps({**json.loads(e.recipe), "contact_support": "room"})}
        )
        lighting = SceneLook(
            sky=sky(
                self.store,
                ("german_town_street", "charolettenbrunn_park", "quadrangle_sunny", "je_gray_park")[
                    v
                ],
            ),
            lights=(
                LightDefinition(
                    id="daylight", kind="sun", direction=(0.40, -0.85, -0.53), intensity=48000
                ),
                LightDefinition(
                    id="worklight",
                    kind="spot",
                    direction=(0, 0, -1),
                    cutoff=70,
                    position=(bench[0] * 0.55, bench[1] * 0.55, 2.86),
                    intensity=900,
                    radius=0.42,
                    shadows=False,
                ),
                LightDefinition(
                    id="window",
                    kind="spot",
                    direction=(0.8, -0.72, -0.38),
                    cutoff=65,
                    position=(-1.7, 1.6, 2.39),
                    intensity=950,
                    color=(0.85, 0.92, 1),
                    radius=0.64,
                    shadows=False,
                ),
                LightDefinition(
                    id="door_fill",
                    kind="point",
                    position=(1.6, -1.7, 2.24),
                    intensity=280,
                    radius=0.63,
                    shadows=False,
                ),
            ),
        )
        scene = project.document.scene.model_copy(
            update={"entities": tuple(self.entities), "look": lighting, "version": 1}
        )
        return scene


STUDIES = {
    "Biscuit Packing Room": "biscuit_dispatch",
    "Cycle Service Bay": "cycle_service",
    "Morning Patisserie": "morning_bakery",
    "Local History Reading Room": "reading_room",
    "Propagation Nursery": "plant_nursery",
}


def standard_views(room, layout, picks):
    public = isinstance(room, InteriorBrief)
    bench = (0, 0, 0) if public else PLANS[layout][0]
    w, d = (8.0, 6.8) if public else PLANS[layout][-1]
    eye = (
        (w / 2 - 0.35, -d / 2 + 0.27, 1.83)
        if layout != "Peninsula"
        else (-w / 2 + 0.34, -d / 2 + 0.24, 1.78)
    )
    views = [
        dict(name="Room", eye=eye, target=[-0.20, 0.80, 1.03], fovy=67),
        dict(
            name="Work",
            eye=world(bench, -0.83, -1.72, 1.88),
            target=world(bench, 0.02, 0.03, BASE + 0.99),
            fovy=57,
        ),
    ]
    if public:
        views = [
            dict(
                name="Room",
                eye=(w / 2 - 0.24, -d / 2 + 0.23, 1.88),
                target=(0, 0.72, 0.91),
                fovy=68,
            ),
            dict(name="Work", focus=[picks[0]], azimuth=-75, elevation=38, fovy=53),
        ]
    return views


def generate(root, room, layout, seed=0, *, design=None, panda=False):
    activity = layout == "Activity"
    title = room if activity else room.name
    edition = f" {seed}" if activity and seed else ""
    name = f"{title} - {layout}{edition}"
    dest = root / name
    if dest.exists():
        if (dest / "report.json").exists():
            return
        raise FileExistsError(f"An unfinished project already exists at {dest}")
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=".building-", dir=root) as staging:
        project = create_project(Path(staging), name, "empty")
        study = None
        details = {}
        if activity:
            from workshop.worlds.interiors.design import compose_design
            from workshop.worlds.interiors.studies import build
            from workshop.worlds.interiors.studio import Studio

            if design:
                study = Studio(project.assets(), project.document.scene, seed)
                scene = compose_design(study, design)
            else:
                scene, study = build(project.assets(), project.document.scene, STUDIES[room], seed)
            if panda and study.arm_setup:
                from workshop.robots import robot_definition

                robot = robot_definition(panda, "robot_1", study.arm_setup["base_position"])
                scene = scene.model_copy(
                    update={"entities": (*scene.entities, robot), "next_robot": 2}
                )
            scene = scene.model_copy(update={"version": 1})
            details = dict(stations=study.stations, views=study.views, seed=seed)
            if study.arm_setup:
                details["arm_setup"] = study.arm_setup
        else:
            builder = Interior(project, room, layout)
            public = isinstance(room, InteriorBrief)
            scene = compose(builder, project, sky) if public else builder.furnish(project)
            overview = standard_views(room, layout, builder.picks)[0]
            opening = OpeningView.model_validate({k: v for k, v in overview.items() if k != "name"})
            look = scene.look.model_copy(
                update={"opening_view": opening, "show_ground_plane": False}
            )
            scene = scene.model_copy(update={"look": look})
        if title == "Citrus Packing Room":
            # Scanned fruit has an irregular base. Let MuJoCo find its resting
            # orientation on the table before saving the starting pose.
            import mujoco
            import numpy as np
            from workshop.worlds.check import physics_spec

            model = physics_spec(scene).compile()
            data = mujoco.MjData(model)
            for _ in range(750):
                mujoco.mj_step(model, data)
            settled = []
            for item in scene.entities:
                if item.mass:
                    body = data.body(item.id + "/body")
                    if np.linalg.norm(body.xpos - np.asarray(item.position)) > 0.12:
                        raise ValueError(f"{item.id} left its place while settling")
                    item = item.model_copy(
                        update=dict(position=tuple(body.xpos), quaternion=tuple(body.xquat))
                    )
                settled.append(item)
            scene = scene.model_copy(update={"entities": tuple(settled)})
        save_project(project, scene)
        folder = project.file.parent
        reopened = open_project(folder)
        built = time.perf_counter()
        findings = check(reopened.document.scene, seconds=1.5)
        checked = time.perf_counter()
        if not findings["ok"]:
            raise ValueError("; ".join(findings["problems"]))
        scene = reopened.document.scene
        snapshot = Snapshot(scene=scene, entities=scene.initial_states(), device="cpu")
        if study:
            details["access"] = study.check_access(scene)
        views = study.views if study else standard_views(room, layout, builder.picks)
        for label, data in draw(
            snapshot, None, views, reopened.assets().root, (1280, 832) if study else (800, 520)
        ):
            (folder / (label + ".jpg")).write_bytes(data)
        finished = time.perf_counter()
        write(
            folder / "report.json",
            dict(
                room=title,
                plan=layout + edition,
                task=study.task if study else room.task,
                pick_ids=[e.id for e in scene.entities if e.mass and e.shape != "robot"],
                **details,
                **({} if study else {"destination": "receiving_tray"}),
                physics=findings,
                seconds=dict(
                    build=built - started,
                    check=checked - built,
                    render=finished - checked,
                    total=finished - started,
                ),
            ),
        )
        folder.rename(dest)
    print(f"{name}: {len(scene.entities)} entities, {finished - started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--room",
        choices=sorted({*(r.name for r in [*ROOMS, *INTERIORS]), *STUDIES}),
        action="append",
    )
    parser.add_argument("--seed", type=int, default=0, help="Variation of the staged activity")
    parser.add_argument("--design", type=Path, help="Build a custom indoor design from JSON")
    parser.add_argument(
        "--panda", metavar="ASSET_ID", help="Stage an installed Panda in the biscuit packing room"
    )
    parser.add_argument("--layout", choices=[*PLANS, "Interior", "Activity"], action="append")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    errors = {}
    if args.design:
        from workshop.worlds.interiors.design import Design

        design = Design.model_validate_json(args.design.read_text())
        generate(
            args.output,
            args.design.stem.replace("-", " ").title(),
            "Activity",
            args.seed,
            design=design,
        )
        publish(args.output)
        return
    if not args.layout or "Activity" in args.layout:
        for title in STUDIES:
            if args.room and title not in args.room:
                continue
            try:
                generate(args.output, title, "Activity", args.seed, panda=args.panda)
            except Exception as exc:
                errors[title] = str(exc)
                print(f"FAILED {title}: {exc}", flush=True)
    for r in [*ROOMS, *INTERIORS]:
        if args.room and r.name not in args.room:
            continue
        plans = ("Interior",) if isinstance(r, InteriorBrief) else PLANS
        for plan in plans:
            if args.layout and plan not in args.layout:
                continue
            try:
                generate(args.output, r, plan)
            except Exception as exc:
                errors[f"{r.name} - {plan}"] = str(exc)
                print(f"FAILED {r.name} - {plan}: {exc}", flush=True)
    publish(args.output)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
