"""Compose real supports and task stations in one scene, then validate it as a whole."""

import io
import json
import math
import random
import re

from PIL import Image

from ...external import catalogs, polyhaven
from ...scene import Atmosphere, LightDefinition, OpeningView, SceneLook, SkyDefinition
from .. import sky
from ..compose import structure_entity
from ..structures import StructureSpec
from ..tools import ModelPlacement, PlacementFrame, arrange_models, instance_repeated


def fetch(kind, asset):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", asset):
        raise ValueError(f"Invalid catalog ID {asset!r}.")
    if not (polyhaven.cache_root() / kind / asset / "manifest.json").is_file():
        catalogs.fetch(asset)


def block(finish, center, size, **other):
    return dict(surface=finish, center=center, size=size, **other)


class Studio:
    def __init__(self, store, scene, seed, cancel=None):
        self.store, self.scene, self.cancel = store, scene, cancel
        self.rng = random.Random(seed)
        self.pending = []
        self.stations = {}
        self.frame = PlacementFrame()
        self.lights = []
        self.views = []
        self.approaches = {}
        self.task = ""
        self.arm_setup = None

    def flush(self, group_label=None):
        if self.cancel is not None and self.cancel.is_set():
            raise InterruptedError("Interior staging was cancelled.")
        if self.pending:
            for asset in sorted({m.asset_id for m in self.pending}):
                fetch("models", asset)
                if self.cancel is not None and self.cancel.is_set():
                    raise InterruptedError("Interior staging was cancelled.")
            items, notes = arrange_models(self.store, self.scene, self.pending, self.frame)
            for index, (item, placement) in enumerate(zip(items, self.pending, strict=True)):
                if placement.on and not item.mass:
                    recipe = {**json.loads(item.recipe), "contact_support": placement.on}
                    items[index] = item.model_copy(update={"recipe": json.dumps(recipe)})
            if group_label:
                items, _ = instance_repeated(items, notes, group_label)
                membership = self.stations[self.current_station]
                pending_ids = {p.id for p in self.pending}
                membership[:] = [id for id in membership if id not in pending_ids]
                membership.extend(item.id for item in items)
            self.scene = self.scene.model_copy(update={"entities": (*self.scene.entities, *items)})
            self.pending.clear()

    def station(self, name, origin=(0, 0), yaw=0):
        self.flush()
        self.frame = PlacementFrame(origin=origin, yaw=yaw)
        self.stations.setdefault(name, [])
        self.current_station = name

    def model(
        self, id, asset, x, y, yaw=0, *, z=None, on=None, level="top", mass=None, mount=None, **opts
    ):
        self.stations[self.current_station].append(id)
        self.pending.append(
            ModelPlacement(
                id=id,
                asset_id=asset,
                position=(x, y, z) if z is not None else (x, y),
                yaw=yaw,
                on=on,
                level=level if on else None,
                mass=mass,
                movable=mass is not None,
                attached_to=mount,
                **opts,
            )
        )

    def structure(self, id, kind, pos, surfaces, *, yaw=0, mount=None, **values):
        self.flush()
        for value in surfaces.values():
            asset = value["look"] if isinstance(value, dict) else value
            if not asset.startswith("#"):
                fetch("textures", asset)
        item = structure_entity(
            self.store,
            id,
            kind,
            StructureSpec(**values),
            self.frame.point(pos),
            yaw + self.frame.yaw,
            surfaces,
        )
        if mount:
            item = item.model_copy(
                update={"recipe": json.dumps({**json.loads(item.recipe), "contact_support": mount})}
            )
        self.scene = self.scene.model_copy(update={"entities": (*self.scene.entities, item)})
        self.stations[self.current_station].append(id)
        return item

    def fixture(self, id, name, pos, materials, pieces, *, mass=0, marks=(), **opts):
        return self.structure(
            id,
            "fixture",
            pos,
            materials,
            fixture=dict(label=name, pieces=pieces, mass=mass, marks=marks),
            **opts,
        )

    def shell(self, size, height, floor, walls, trim, ceiling, windows, *, panel=0):
        self.size = size
        from .access import doorways

        self.doors = list(doorways(size, windows))
        if not self.doors:
            raise ValueError("Provide a doorway at least 65 cm wide and 1.8 m high.")
        (x, y), (nx, ny) = self.doors[0]
        self.entrance = (x + 0.51 * nx, y + 0.51 * ny)
        self.station("Building")
        self.structure(
            "room",
            "room",
            (0, 0, 0),
            dict(floor=floor, walls=walls, trim=trim, ceiling=ceiling),
            size=size,
            height=height,
            ceiling=True,
            panel_height=panel,
            openings=[
                dict(wall=w, offset=o, width=b, height=h, sill=s, panes=n)
                for w, o, b, h, s, n in windows
            ],
        )

    def plaque(
        self, id, title, lines, pos, width, height, *, paper="#294338", ink="#f3e5bd", yaw=0
    ):
        self.structure(
            id,
            "sign",
            pos,
            dict(frame="#654c34"),
            width=width,
            height=height,
            thickness=0.025,
            yaw=yaw,
            sign=dict(title=title, lines=lines, paper=paper, ink=ink),
        )

    def spot(self, id, pos, direction, lumens, color=(1, 0.89, 0.72), angle=65):
        self.lights.append(
            LightDefinition(
                id=id,
                kind="spot",
                position=pos,
                direction=direction,
                intensity=lumens,
                color=color,
                cutoff=angle,
                radius=0.23,
                shadows=True,
            )
        )

    def finish(self, hdri, direction, *, lux=68000, fill=0.8):
        self.flush()
        fetch("hdris", hdri)
        cube, intensity, _, meta = sky.prepare(hdri)
        with Image.open(io.BytesIO(cube)) as image:
            ref = self.store.add(
                cube,
                "image/png",
                width=image.width,
                height=image.height,
                source=hdri,
                license=meta.get("license", "CC0-1.0"),
            )
        light = LightDefinition(
            id="sun",
            kind="sun",
            direction=direction,
            intensity=lux,
            color=(1, 0.93, 0.80),
            radius=0.52,
        )
        bounce = LightDefinition(
            id="room_bounce",
            kind="point",
            position=(0.45, -0.59, 1.95),
            color=(1, 0.94, 0.86),
            intensity=180,
            radius=1.2,
            shadows=False,
        )
        opening = OpeningView.model_validate(
            {k: v for k, v in self.views[0].items() if k != "name"}
        )
        look = SceneLook(
            opening_view=opening,
            show_ground_plane=False,
            lights=(light, bounce, *self.lights),
            sky=SkyDefinition(
                hdri=hdri, cube=ref, light=intensity * fill, credit=meta.get("credit")
            ),
            atmosphere=Atmosphere(bloom=0.015),
        )
        return self.scene.model_copy(update={"look": look})

    def check_access(self, scene):
        from .access import check_access

        door = min(self.doors, key=lambda d: math.dist(d[0], self.entrance))
        report = check_access(scene, self.size, self.entrance, self.approaches, threshold=door)
        if not report["ok"]:
            blocked = ", ".join(key for key, clear in report["reachable"].items() if not clear)
            raise ValueError(
                f"The 65 cm route from the doorway to these work positions is blocked: {blocked}"
            )
        return report

    def camera(self, name, eye, target, fovy=54):
        self.views.append(dict(name=name, eye=eye, target=target, fovy=fovy))
