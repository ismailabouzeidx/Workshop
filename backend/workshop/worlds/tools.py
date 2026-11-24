"""Typed requests and thin handlers for the world tools.

Edits build entities and looks here (converting catalog models, building structures, reading
skies) and then install them with one ComposeWorld transaction on the simulation owner, so
every world tool edit resets the scene like any other and either applies whole or not at all.
Looks and checks change nothing.
"""

import json
import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..contracts import ComposeWorld
from ..scene import Atmosphere, EntityDefinition, LightDefinition, SceneLook, SkyDefinition, Vector3
from .arrange import ArrangeModel
from .reach import ArmReach
from .structures import Fixture, Kind, StructureSpec

ID = r"^[A-Za-z][A-Za-z0-9_-]{0,63}$"
MAX_PLACEMENTS = 32


class Relative(BaseModel):
    """Where a model stands from another object's point of view."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    id: str = Field(description="The object (or one copy, group#n) it is placed from.")
    ahead: float = Field(default=0.0, description="Meters in front of it (behind if negative).")
    right: float = Field(default=0.0, description="Meters to its right (left if negative).")
    edge_gap: float | None = Field(
        default=None,
        ge=0,
        le=60,
        description="Clear meters between the two footprints. With this set, ahead/right "
        "specify a direction instead of a center distance. For a chair facing a table, "
        "use ahead=1, edge_gap=0.35, facing='toward'.",
    )
    facing: Literal["toward", "away", "same", "yaw"] = Field(
        default="toward",
        description="toward faces that object, away turns its back to it, same faces as "
        "it does; yaw keeps this placement's yaw.",
    )


class ModelPlacement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    asset_id: str = Field(description="A model fetched with fetch_asset.")
    id: str | None = Field(default=None, pattern=ID, description="New entity id; made up if unset.")
    position: tuple[float, float] | tuple[float, float, float] | None = Field(
        default=None,
        description="Where its base's middle stands: [x, y] stands it on whatever is under "
        "that point (the floor, a table); [x, y, z] puts its base at height z. Unset with "
        "relative_to.",
    )
    relative_to: Relative | None = Field(
        default=None,
        description="Place it from another object's point of view instead: the coffee table "
        "{id: sofa, ahead: 1.1}, an armchair {id: sofa, ahead: 1.6, right: 1.2}, facing it.",
    )
    yaw: float = Field(
        default=0.0,
        description="Degrees counterclockwise about z. At 0 a model's front faces -y, as in "
        "the catalog; 90 faces +x, 180 faces +y, -90 faces -x.",
    )
    on: str | None = Field(
        default=None, description="An entity id to stand it on, at (x, y) on its top surface."
    )
    level: Literal["top"] | Annotated[int, Field(ge=1, le=128)] | None = Field(
        default=None,
        description="With on, choose 'top' for a tabletop, or a shelf numbered from 1 at "
        "the bottom. The prop must fit below the next board. Unset uses the first fit.",
    )
    rest_on: Literal["base", "back", "front", "left", "right", "top"] = Field(
        default="base",
        description="Which local face rests on the support before yaw. "
        "Back (+y) lays an upright wrench face up; a book can lie on its side (-x or +x).",
    )
    overhang: bool = Field(
        default=False,
        description="Fit to the uppermost physical contact "
        "over on, allowing a clamp or vise handle to hang beyond the worktop edge.",
    )
    attached_to: str | None = Field(
        default=None,
        description="For a static wall or ceiling "
        "fixture given an explicit 3D position, name the structure it must actually touch.",
    )
    scale: float = Field(default=1.0, ge=0.05, le=20)
    member: str | None = Field(
        default=None,
        max_length=64,
        description="One member of a model set (fetch_asset lists them): a single flower of "
        "a file of eight, one fir of three.",
    )
    triangles: int = Field(
        default=250_000,
        ge=1_000,
        le=1_500_000,
        description="The most triangles the model keeps: heavier ones (trees hold millions) "
        "are simplified to about this. A world keeps 3,000,000 of distinct models (copies "
        "share theirs) and draws 20,000,000 smoothly, every copy counted, so ask fewer for "
        "many copies of a heavy model.",
    )
    movable: bool = Field(
        default=False,
        description="A free body that falls, slides and is pushed (crates, chairs, balls, "
        "fruit); static otherwise.",
    )
    mass: float | None = Field(
        default=None,
        gt=0,
        le=1000,
        description="Kilograms of a movable model; from its volume and matter if unset.",
    )
    matter: str | None = Field(
        default=None,
        description="What it is made of, which sets friction and density: fabric, rubber, "
        "wood, metal, plastic, ceramic, glass, stone, produce, plant, paper or ground; read "
        "from its name if unset.",
    )
    label: str | None = Field(
        default=None,
        max_length=60,
        description="What it is in a word or two ('sofa', 'mug'), the class camera "
        "segmentation names its pixels with; the catalog's own word if unset.",
    )

    @model_validator(mode="after")
    def placed(self):
        if (self.position is None) == (self.relative_to is None):
            raise ValueError("Give a model either a position or relative_to.")
        if self.level is not None and self.on is None:
            raise ValueError("A support level needs an entity named in on.")
        if self.overhang and (self.on is None or self.level not in (None, "top")):
            raise ValueError("Overhang fits a model to the top of a named support.")
        if self.attached_to and (
            self.on or self.movable or not self.position or len(self.position) != 3
        ):
            raise ValueError("Attach a static fixture with an explicit 3D position.")
        return self


class PlacementFrame(BaseModel):
    """The origin and heading of a furniture group in the room."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    origin: tuple[float, float] = (0, 0)
    yaw: float = 0

    def point(self, position):
        x, y, *z = position
        angle = math.radians(self.yaw)
        c, s = math.cos(angle), math.sin(angle)
        return (self.origin[0] + c * x - s * y, self.origin[1] + s * x + c * y, *z)


class PlaceModels(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    scene_version: int = Field(ge=0)
    frame: PlacementFrame = Field(default_factory=PlacementFrame)
    models: tuple[ModelPlacement, ...] = Field(min_length=1, max_length=MAX_PLACEMENTS)


class SurfaceChoice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    look: str = Field(description="A fetched texture id, or a paint '#rrggbb'.")
    tile: float | None = Field(
        default=None, gt=0.05, le=50, description="Meters one repeat of the texture covers."
    )
    matter: str | None = None


class FixturePlacement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=ID)
    position: Vector3
    yaw: float = 0


class StructurePlacement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    scene_version: int = Field(ge=0)
    id: str = Field(pattern=ID)
    repeat: tuple[FixturePlacement, ...] = Field(
        default=(),
        max_length=31,
        description="Additional independent instances of this fixture "
        "at world poses. Every item keeps its own ID, mass and selection.",
    )
    replace_existing: bool = Field(
        default=False, description="Redraw existing fixture or prop IDs in place."
    )
    position: Vector3 = (0.0, 0.0, 0.0)
    yaw: float = Field(default=0.0, description="Degrees counterclockwise about z.")
    on: str | None = Field(
        default=None,
        description="For a fixture, stand its feet on this object's actual "
        "geometry at position's x and y. The solver sets z at first contact.",
    )
    surfaces: dict[str, str | SurfaceChoice] = Field(
        default_factory=dict,
        description="Each part's surface (a room's floor, walls and ceiling; a spiral's ramp "
        "or steps, rail and column; 'all' for every part): a fetched texture id, a paint "
        "'#rrggbb', or {look, tile, matter}.",
    )


class AddStructure(StructurePlacement, StructureSpec):
    kind: Kind


class BuildFixture(StructurePlacement, Fixture):
    """Draw a rigid item. Each piece needs its local center and full size in meters."""


class AddHills(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    scene_version: int = Field(ge=0)
    id: str = Field(default="hills", pattern=ID)
    center: tuple[float, float] = Field(
        default=(0.0, 0.0), description="Middle of the flat ground the robots keep."
    )
    clear: float = Field(
        default=20.0,
        ge=3,
        le=150,
        description="Meters of flat ground kept around the center, where the ground plane "
        "stays the floor; past it the hills rise over as far again. Keep the robot's whole "
        "path inside it.",
    )
    height: float = Field(default=6.0, gt=0.2, le=40, description="Meters the tallest rise.")
    reach: float = Field(
        default=100.0, ge=20, le=250, description="Meters from the center to the hills' edge."
    )
    seed: int = Field(default=0, ge=0, le=1_000_000, description="Another seed, other hills.")
    look: str | None = Field(
        default=None,
        description="A fetched ground texture id or '#rrggbb'; the ground's own surface if unset.",
    )
    tile: float | None = Field(default=None, gt=0.05, le=50)
    matter: str | None = None


class SetSurface(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    scene_version: int = Field(ge=0)
    target: str | tuple[str, ...] = Field(
        description="'ground', a structure's id or a box object's id, or a list of them to "
        "cover alike in one edit."
    )
    look: str = Field(description="A fetched texture id, or a paint '#rrggbb'.")
    part: str | None = Field(default=None, description="A structure's part; all when unset.")
    tile: float | None = Field(default=None, gt=0.05, le=50)
    matter: str | None = None


class AddLights(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    scene_version: int = Field(ge=0)
    lights: tuple[LightDefinition, ...] = Field(default=(), max_length=16)
    remove: tuple[str, ...] = Field(default=(), description="Ids of lights to take away.")


class SetSky(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    scene_version: int = Field(ge=0)
    hdri: str | None = Field(description="A fetched sky (hdris) id; null removes the sky.")
    strength: float = Field(default=1.0, gt=0, le=100, description="How much it lights the world.")
    rotation: float = Field(default=0.0, description="Degrees to turn the sky about z.")
    sun: bool = Field(
        default=True,
        description="Light the world with the sky's own sun (a directional 'sun' light that "
        "casts shadows) when it has one.",
    )
    sun_lux: float = Field(default=60000.0, gt=0, le=150000)
    show: bool = Field(default=True, description="Draw the sky as the background.")


class SetAtmosphere(Atmosphere):
    scene_version: int = Field(ge=0)


class FocusView(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    name: str = Field(default="work", min_length=1, max_length=40, pattern=r"^[\w -]+$")
    focus: tuple[str, ...] = Field(
        min_length=1, max_length=32, description="Entity IDs to fit together."
    )
    azimuth: float = Field(
        default=-55, description="Direction from subject to eye, degrees from +x."
    )
    elevation: float = Field(default=32, ge=-85, le=89.9)
    fovy: float = Field(default=42, ge=10, le=105)


class EyeView(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    name: str = Field(default="view", min_length=1, max_length=40, pattern=r"^[\w -]+$")
    eye: Vector3
    target: Vector3
    fovy: float = Field(default=55, ge=1, lt=179)


class LookRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    views: tuple[str | EyeView | FocusView, ...] = Field(
        default=("robot", "close", "corner", "overview"),
        max_length=6,
        description="robot (its eye, looking ahead), close (three-quarter view of it), "
        "corner (a person's eye from a corner), overview (high above), camera:<id>, or "
        "{name, eye, target, fovy}, or {name, focus: [object IDs], azimuth, elevation}.",
    )
    size: tuple[int, int] = Field(default=(1280, 720))
    include_reference: bool = Field(
        default=False, description="Show the user's attached reference before the simulated views."
    )

    @model_validator(mode="after")
    def bounded(self):
        if not self.views and not self.include_reference:
            raise ValueError("Choose at least one view or include the attached reference.")
        if not (320 <= self.size[0] <= 1920 and 180 <= self.size[1] <= 1080):
            raise ValueError("Views are 320x180 to 1920x1080 pixels.")
        return self


class CritiqueRequest(LookRequest):
    include_reference: bool = True
    views: tuple[str | EyeView | FocusView, ...] = Field(
        default=("robot", "close", "corner", "overview"), min_length=1, max_length=6
    )
    request: str | None = Field(
        default=None, description="What the world should be; the user's own request if unset."
    )


class CheckRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    seconds: float = Field(default=2.0, ge=0.2, le=10)
    arm_reach: ArmReach | None = None


def assets_of(runtime):
    store = getattr(runtime.environments, "assets", None)
    if store is None:
        store = getattr(getattr(runtime.environment, "session", None), "assets", None)
    if store is None:
        raise ValueError("This project has no asset store for world files.")
    return store


def fresh_id(scene, base, taken):
    stem = "".join(c if c.isalnum() else "_" for c in base.lower()).strip("_")[:40] or "model"
    if not stem[0].isalpha():
        stem = f"m_{stem}"
    existing = {e.id for e in scene.entities} | set(taken)
    for number in range(1, 10000):
        candidate = f"{stem}_{number}"
        if candidate not in existing:
            return candidate
    raise ValueError("No free entity id.")


def edit(runtime, snapshot, version, **changes):
    if version != snapshot.scene.version:
        raise ValueError(
            f"Scene version changed: the current scene_version is {snapshot.scene.version}, "
            f"not {version}."
        )
    return receipt(runtime._edit(ComposeWorld(scene_version=version, **changes)))


def receipt(snapshot):
    """What the next edit needs, without the whole scene (observe has it): the new version
    and episode, and each entity's id, kind, place and size."""
    scene = snapshot.scene
    return {
        "scene_version": scene.version,
        "episode": snapshot.episode,
        "entities": [
            {
                "id": e.id,
                "label": e.label or e.shape,
                "kind": e.source or e.shape,
                "position": [round(v, 3) for v in e.position],
                "size": [round(v, 3) for v in e.size],
                **({"mass": round(e.mass, 3)} if e.mass else {}),
                **({"copies": len(e.copies)} if e.copies else {}),
            }
            for e in scene.entities
        ],
        "lights": [light.id for light in scene.look.lights] if scene.look else [],
        "sky": scene.look.sky.hdri if scene.look and scene.look.sky else None,
    }


# Models converted at once ahead of a placement: CoACD's decompositions take seconds to
# minutes each, and a batch of trees and boulders took 12 minutes one by one.
CONVERTING = 3


def prepare(models):
    """Convert a batch's models ahead of placing them, side by side and each in a process
    of its own: converting a tree takes gigabytes, which a long-lived server keeps once it
    has them (a park's server held 12.9 GB when it was killed), and a child gives them back
    as it ends. Conversions are kept on disk, so placing finds each one ready; one that
    fails here fails again, by name, as it is placed."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool

    from .convert import cached

    wanted = sorted(
        {(item.asset_id, item.scale, item.triangles, item.member or "") for item in models}
    )
    wanted = [
        key for key in wanted if cached(key[0], key[1], triangles=key[2], member=key[3]) is None
    ]
    if not wanted:
        return
    workers = min(CONVERTING, len(wanted))
    try:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(convert_quietly, wanted))
    except BrokenProcessPool:
        # A conversion died (a converter's native crash, or memory) and took the batch
        # with it: what is left is converted one model at a time.
        settle([k for k in wanted if cached(k[0], k[1], triangles=k[2], member=k[3]) is None])


def settle(keys, run=None):
    """Convert `keys` one at a time, each in a process of its own: a model whose collision
    shapes crash the cutter gets one hull per piece instead; one that still dies is named."""
    run = run or alone
    for key in keys:
        code = run(key, True)
        if code and code != -9:  # Not memory: the cutter crashed on this model.
            code = run(key, False)
        if code:
            asset_id, member = key[0], key[3]
            name = f"{asset_id} ({member})" if member else asset_id
            cause = "killed, likely out of memory" if code == -9 else "crashed"
            raise RuntimeError(
                f"Converting {name} {cause}: choose another model"
                + (", or place it with fewer triangles=" if code == -9 else "")
                + ". Nothing was placed."
            )


def alone(key, cut):
    """Convert one model in a process of its own; its exit code (negative: the signal that
    ended it)."""
    import multiprocessing

    process = multiprocessing.get_context("spawn").Process(target=convert_quietly, args=(key, cut))
    process.start()
    process.join()
    return process.exitcode


def convert_quietly(key, cut=True):
    """One model of prepare's batch, converted in a child process."""
    from .convert import convert

    asset_id, scale, triangles, member = key
    try:
        convert(asset_id, scale, triangles=triangles, member=member or None, cut=cut)
    except ValueError:
        pass


def rest_pose(size, face, yaw):
    """Orient a catalog model about its middle, returning its base-origin offset and height."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    # Catalog axes are x right on screen, -y forward, z up. The named local face goes down.
    axis, angle = {
        "back": ("x", -90),
        "front": ("x", 90),
        "left": ("y", -90),
        "right": ("y", 90),
        "top": ("x", 180),
        "base": ("x", 0),
    }[face]
    rotation = Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_euler(
        axis, angle, degrees=True
    )
    height = float(abs(rotation.as_matrix()[2]) @ size)
    offset = np.array([0, 0, height / 2]) - rotation.apply([0, 0, size[2] / 2])
    return tuple(rotation.as_quat(scalar_first=True)), offset, height


def place_models(runtime, request: PlaceModels):
    return place_batch(runtime, request.scene_version, request.models, request.frame)


def place_batch(runtime, version, models, frame, *, instance_label=None):
    from .check import catalog_choices

    snapshot = runtime._observe()
    if version != snapshot.scene.version:
        raise ValueError(
            f"Scene version changed: the current scene_version is {snapshot.scene.version}."
        )
    added, notes = arrange_models(assets_of(runtime), snapshot.scene, models, frame)
    if instance_label:
        added, notes = instance_repeated(added, notes, instance_label)
    receipt = edit(runtime, snapshot, version, add=tuple(added))
    return {"placed": notes, "catalog_choices": catalog_choices(added), **receipt}


def arrange_models(store, scene, models, frame):
    """Resolve placements against actual support geometry before submitting the edit."""
    from .compose import box_top, model_entity, resting_height, support_height

    added, notes, taken = [], [], []
    entities = list(scene.entities)
    prepare(models)
    prototypes = {}
    for item in models:
        entity_id = item.id or fresh_id(scene, item.asset_id.removeprefix("obj_")[:24], taken)
        if item.id and item.id in {e.id for e in entities}:
            raise ValueError(f"Entity ID '{item.id}' already exists.")
        taken.append(entity_id)
        yaw = item.yaw + frame.yaw
        try:
            key = (
                item.asset_id,
                item.scale,
                item.triangles,
                item.member,
                item.movable,
                item.mass,
                item.matter,
                item.label,
                yaw,
            )
            if key not in prototypes:
                prototypes[key] = model_entity(
                    store,
                    entity_id,
                    item.asset_id,
                    (0, 0, 0),
                    yaw,
                    scale=item.scale,
                    triangles=item.triangles,
                    member=item.member,
                    movable=item.movable,
                    mass=item.mass,
                    matter=item.matter,
                    label=item.label,
                )
            prototype, converted = prototypes[key]
            entity = prototype.model_copy(update={"id": entity_id})
        except ValueError as error:
            raise ValueError(
                f"{entity_id} ({item.asset_id}): {error} Nothing was placed."
            ) from None
        if item.relative_to is not None:
            position, yaw = relative_place(
                entities, item.relative_to, yaw, converted.size, item.rest_on
            )
            recipe = json.loads(entity.recipe)
            recipe["yaw"] = yaw
            entity = entity.model_copy(update={"recipe": json.dumps(recipe)})
        else:
            position = frame.point(item.position)
        x, y = position[:2]
        quaternion, offset, height = rest_pose(converted.size, item.rest_on, yaw)
        if item.on is not None:
            target = next((e for e in entities if e.id == item.on), None)
            if target is None:
                raise ValueError(f"There is no entity '{item.on}' to stand {entity_id} on.")
            if target.copies:  # Of a group, the copy under (x, y).
                from .compose import objects_near

                target = next(iter(objects_near([target], x, y)), target)
            # A thing named to stand on counts though it moves: fruit in a movable bowl. It
            # stands on the lowest top it fits on: a counter's worktop, not the cabinets
            # above it.
            if (
                item.overhang
                or item.level == "top"
                and (target.shape == "box" or (target.mesh and target.mesh.colliders))
            ):
                from .compose import contact_base

                prop = entity.model_copy(
                    update={
                        "quaternion": quaternion,
                        "position": (x + offset[0], y + offset[1], offset[2]),
                    }
                )
                z = contact_base(prop, target)
            elif target.shape == "box":
                z = box_top(target, x, y) if item.level in (None, 1, "top") else 0
            elif target.mesh is not None and target.mesh.colliders:
                z = resting_height(target, x, y, height, item.level)
            else:
                z = support_height([target], x, y, movable=True)
            if z <= 0 and not item.overhang:
                raise ValueError(
                    f"{entity_id} has no fitting support on {item.on} at ({x:.2f}, {y:.2f})"
                    f" for level {item.level or 'first fit'} and height {height:.3f} m."
                )
        elif len(position) == 3:
            z = position[2]
        else:
            z = support_height(entities, x, y)
        origin = (x + offset[0], y + offset[1], z + offset[2] + (0.002 if item.movable else 0))
        entity = entity.model_copy(
            update={"position": tuple(map(float, origin)), "quaternion": quaternion}
        )
        if item.attached_to or item.overhang:
            support = item.attached_to or target.id
            if not item.overhang and not any(e.id == support for e in entities):
                raise ValueError(f"No attachment target {support!r}.")
            recipe = json.loads(entity.recipe)
            recipe["contact_support"] = support
            entity = entity.model_copy(update={"recipe": json.dumps(recipe)})
        entities.append(entity)
        added.append(entity)
        notes.append(
            {
                "id": entity_id,
                "name": converted.name,
                "label": entity.label,
                "size_m": [round(v, 3) for v in converted.size],
                "base_z": round(z, 3),
                "mass_kg": round(entity.mass, 2) if entity.mass else None,
                "collision_shapes": len(entity.mesh.colliders),
                "matter": json.loads(entity.recipe)["matter"],
                **({"notes": list(converted.notes)} if converted.notes else {}),
            }
        )
    return added, notes


def instance_repeated(entities, notes, label):
    """Share the mesh of a shelf's repeated upright volumes, retaining a pickable
    group#n and a physical pose per book. Individually stacked volumes retain their ids."""
    import numpy as np

    from ..scene import CopyPose
    from .compose import quaternion_matrix

    grouped = {}
    kept, placed = [], []
    for entity, note in zip(entities, notes, strict=True):
        if entity.label != label:
            kept.append(entity)
            placed.append(note)
            continue
        grouped.setdefault((entity.recipe, entity.quaternion), []).append((entity, note))
    for copies in grouped.values():
        first, note = copies[0]
        center = np.mean([e.position for e, _ in copies], axis=0)
        rotation = quaternion_matrix(first.quaternion)
        poses = tuple(
            CopyPose(number=n, position=(np.asarray(e.position) - center) @ rotation)
            for n, (e, _) in enumerate(copies, 1)
        )
        kept.append(first.model_copy(update={"position": tuple(center), "copies": poses}))
        placed.append({**note, "copies": len(poses)})
    return kept, placed


def relative_place(entities, relative, yaw, size=None, rest_on="base"):
    """(x, y) and yaw of a placement made from another object's point of view. Models and
    structures face -y at yaw 0, so an object turned θ looks along (sin θ, -cos θ)."""
    from ..scene import expanded

    target = next((o for o in expanded(entities) if o.id == relative.id), None)
    if target is None:
        raise ValueError(f"There is no object {relative.id!r} to place from.")
    w, x, y, z = target.quaternion
    turn = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    front = (math.sin(turn), -math.cos(turn))
    right = (-math.cos(turn), -math.sin(turn))  # Facing -y, its right hand is at -x.
    px = target.position[0] + relative.ahead * front[0] + relative.right * right[0]
    py = target.position[1] + relative.ahead * front[1] + relative.right * right[1]
    if relative.facing == "same":
        yaw = math.degrees(turn)
    elif relative.facing in ("toward", "away"):
        dx, dy = target.position[0] - px, target.position[1] - py
        if math.hypot(dx, dy) > 1e-9:
            yaw = math.degrees(math.atan2(dx, -dy)) + (180 if relative.facing == "away" else 0)
    if relative.edge_gap is not None:
        import numpy as np

        from .compose import quaternion_matrix

        direction = np.array([px - target.position[0], py - target.position[1], 0.0])
        length = np.linalg.norm(direction)
        if length < 1e-9:
            raise ValueError("An edge gap needs a direction in ahead or right.")
        direction /= length
        local = direction @ quaternion_matrix(target.quaternion)
        if target.mesh and target.mesh.colliders:
            far = max(
                float((np.asarray(part.vertices) @ local).max()) for part in target.mesh.colliders
            )
        elif target.shape == "sphere":
            far = target.size[0]
        else:
            far = abs(local) @ target.size / 2
        rotation, _, _ = rest_pose(size, rest_on, yaw)
        near = abs(direction @ quaternion_matrix(rotation)) @ size / 2
        px, py = np.asarray(target.position[:2]) + direction[:2] * (far + relative.edge_gap + near)
    return (px, py), yaw


def add_structure(runtime, request: AddStructure):
    from ..scene import expanded
    from .compose import contact_base, structure_entity, yaw_quaternion

    snapshot = runtime._observe()
    if request.kind != "fixture" and (
        request.fixture or request.on or request.repeat or request.replace_existing
    ):
        raise ValueError("Use kind='fixture' to draw or support a custom item.")
    placements = (request, *request.repeat)
    if len({p.id for p in placements}) != len(placements):
        raise ValueError("Each fixture placement needs a different entity ID.")
    spec = StructureSpec.model_validate(request.model_dump(include=set(StructureSpec.model_fields)))
    surfaces = {
        part: value.model_dump(exclude_none=True) if isinstance(value, SurfaceChoice) else value
        for part, value in request.surfaces.items()
    }
    entity = structure_entity(
        assets_of(runtime), request.id, request.kind, spec, request.position, request.yaw, surfaces
    )
    support = None
    if request.on:
        support = next((e for e in expanded(snapshot.scene.entities) if e.id == request.on), None)
        if support is None or support.shape not in ("box", "mesh"):
            raise ValueError(f"Choose a box or mesh support in the scene, got {request.on!r}.")
    items = []
    for placement in placements:
        if placement is request and support is None:
            items.append(entity)
            continue
        if support and placement.id == support.id:
            raise ValueError("A fixture cannot support itself.")
        x, y, z = placement.position
        posed = entity.model_copy(
            update={
                "id": placement.id,
                "quaternion": yaw_quaternion(placement.yaw),
                "position": (x, y, z),
            }
        )
        recipe = json.loads(entity.recipe)
        recipe["yaw"] = placement.yaw
        if support:
            z += contact_base(posed, support)
            recipe["contact_support"] = support.id
        items.append(
            EntityDefinition.model_validate(
                {
                    **dict(posed),
                    "position": (x, y, z),
                    "recipe": json.dumps(recipe, separators=(",", ":")),
                }
            )
        )
    changes = {"replace" if request.replace_existing else "add": tuple(items)}
    receipt = edit(runtime, snapshot, request.scene_version, **changes)
    return {
        "structure": request.id,
        "kind": request.kind,
        "size_m": [round(v, 3) for v in entity.size],
        "collision_shapes": len(entity.mesh.colliders),
        **receipt,
    }


def build_fixture(runtime, request: BuildFixture):
    placement = request.model_dump(include=set(StructurePlacement.model_fields))
    drawing = request.model_dump(include=set(Fixture.model_fields))
    return add_structure(runtime, AddStructure(**placement, kind="fixture", fixture=drawing))


def add_hills(runtime, request: AddHills):
    from .hills import hills_entity

    snapshot = runtime._observe()
    look, tile = request.look, request.tile
    if look is None:
        ground = next((e for e in snapshot.scene.entities if e.shape == "plane"), None)
        recipe = json.loads(ground.recipe) if ground is not None and ground.recipe else {}
        look = (recipe.get("surfaces") or {}).get("ground")
        tile = tile or recipe.get("tile")
        if look is None:
            raise ValueError("Give the hills a look, or set_surface the ground first.")
    if not isinstance(look, str):
        raise ValueError("Give the hills a texture id or a '#rrggbb' paint.")
    entity = hills_entity(
        assets_of(runtime),
        request.id,
        look,
        center=request.center,
        clear=request.clear,
        height=request.height,
        reach=request.reach,
        seed=request.seed,
        tile=tile,
        matter=request.matter,
    )
    if request.id in {e.id for e in snapshot.scene.entities}:
        receipt = edit(runtime, snapshot, request.scene_version, replace=(entity,))
    else:
        receipt = edit(runtime, snapshot, request.scene_version, add=(entity,))
    return {"hills": request.id, "highest_m": round(entity.size[2], 2), **receipt}


def set_surface(runtime, request: SetSurface):
    snapshot = runtime._observe()
    targets = (request.target,) if isinstance(request.target, str) else request.target
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Name each target once.")
    changed = tuple(surfaced(runtime, snapshot, request, target) for target in targets)
    receipt = edit(runtime, snapshot, request.scene_version, replace=changed)
    return {"surface": request.look, "targets": [e.id for e in changed], **receipt}


def surfaced(runtime, snapshot, request, target):
    """One target of set_surface in its new surface."""
    from .compose import box_entity, ground_entity, structure_entity

    store = assets_of(runtime)
    entity = next((e for e in snapshot.scene.entities if e.id == target), None)
    if target == "ground" or (entity is not None and entity.shape == "plane"):
        entity = next(e for e in snapshot.scene.entities if e.shape == "plane")
        changed = ground_entity(store, entity, request.look, request.tile, request.matter)
    elif entity is None:
        raise ValueError(f"There is no entity '{target}'.")
    elif entity.shape == "box":
        changed = box_entity(store, entity, request.look, request.tile, request.matter)
    elif entity.source and entity.source.startswith("structure:") and entity.recipe:
        recipe = json.loads(entity.recipe)
        surfaces = dict(recipe.get("surfaces") or {})
        choice = {"look": request.look}
        if request.tile:
            choice["tile"] = request.tile
        if request.matter:
            choice["matter"] = request.matter
        if request.part is None:
            surfaces = {"all": choice}
        else:
            surfaces[request.part] = choice
        changed = structure_entity(
            store,
            entity.id,
            recipe["structure"],
            StructureSpec.model_validate(recipe.get("spec") or {}),
            entity.position,
            recipe.get("yaw", 0.0),
            surfaces,
        )
        if "contact_support" in recipe:
            rebuilt = json.loads(changed.recipe)
            rebuilt["contact_support"] = recipe["contact_support"]
            changed = changed.model_copy(
                update={"recipe": json.dumps(rebuilt, separators=(",", ":"))}
            )
        changed = changed.model_copy(update={"quaternion": entity.quaternion})
    else:
        raise ValueError(
            f"'{target}' keeps its own materials: surfaces go on the ground, structures and boxes."
        )
    return changed


def add_lights(runtime, request: AddLights):
    snapshot = runtime._observe()
    look = snapshot.scene.look or SceneLook()
    lights = {light.id: light for light in look.lights}
    for light_id in request.remove:
        if lights.pop(light_id, None) is None:
            raise ValueError(f"There is no light '{light_id}'.")
    for light in request.lights:
        lights[light.id] = light
    look = look.model_copy(update={"lights": tuple(lights.values())})
    receipt = edit(
        runtime, snapshot, request.scene_version, look=SceneLook.model_validate(look.model_dump())
    )
    return {"lights": [light.model_dump(mode="json") for light in look.lights], **receipt}


def set_sky(runtime, request: SetSky):
    from . import sky as skies

    snapshot = runtime._observe()
    look = snapshot.scene.look or SceneLook()
    lights = [light for light in look.lights if light.id != "sun"]
    if request.hdri is None:
        look = look.model_copy(update={"sky": None, "lights": tuple(lights)})
        return {"sky": None, **edit(runtime, snapshot, request.scene_version, look=look)}
    cube, intensity, sun, manifest = skies.prepare(request.hdri, request.rotation, request.sun_lux)
    store = assets_of(runtime)
    import io

    from PIL import Image

    with Image.open(io.BytesIO(cube)) as image:
        width, height = image.size
    ref = store.add(
        cube,
        "image/png",
        width=width,
        height=height,
        source=(manifest.get("source") or request.hdri)[:200],
        license=(manifest.get("license") or "CC0-1.0")[:64],
    )
    definition = SkyDefinition(
        hdri=request.hdri,
        cube=ref,
        light=intensity * request.strength,
        show=request.show,
        credit=(manifest.get("credit") or f"{request.hdri} (Poly Haven, CC0)")[:300],
    )
    found_sun = None
    if request.sun and sun is not None:
        direction, lux = sun
        found_sun = LightDefinition(
            id="sun",
            kind="sun",
            direction=direction,
            intensity=min(lux, 200000),
            color=(1.0, 0.95, 0.88),
            radius=0.5,
        )
        lights.append(found_sun)
    look = look.model_copy(update={"sky": definition, "lights": tuple(lights)})
    receipt = edit(
        runtime, snapshot, request.scene_version, look=SceneLook.model_validate(look.model_dump())
    )
    return {
        "sky": request.hdri,
        "sun": found_sun.model_dump(mode="json") if found_sun else None,
        "note": None if sun is not None else "This sky has no sun of its own; add lights.",
        **receipt,
    }


def set_atmosphere(runtime, request: SetAtmosphere):
    snapshot = runtime._observe()
    look = snapshot.scene.look or SceneLook()
    atmosphere = Atmosphere.model_validate(request.model_dump(exclude={"scene_version"}))
    look = look.model_copy(update={"atmosphere": atmosphere})
    receipt = edit(
        runtime, snapshot, request.scene_version, look=SceneLook.model_validate(look.model_dump())
    )
    return {"atmosphere": atmosphere.model_dump(mode="json"), **receipt}


def look(runtime, request: LookRequest):
    from .views import draw

    snapshot = runtime.environment.observe()
    store = assets_of(runtime)
    robot = runtime.selected_id if runtime.selected_id != "world" else None
    views = [v if isinstance(v, str) else v.model_dump() for v in request.views]
    frames = []
    if request.include_reference:
        record = runtime.snapshot()
        reference = getattr(record.request, "reference", None) if record else None
        if reference:
            frames.append(("User reference", store.read(reference)))
        elif not views:
            raise ValueError("There is no reference image attached to this request.")
    if views:
        frames.extend(draw(snapshot, robot, views, store.root, request.size))
    return snapshot, frames


class ObjectsRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    label: str | None = Field(
        default=None, max_length=60, description="Only the objects with this label."
    )
    group: str | None = Field(
        default=None, max_length=64, description="Only the copies of this group, one row each."
    )
    offset: int = Field(default=0, ge=0, description="Rows to skip (paging a group's copies).")
    limit: int = Field(default=200, ge=1, le=1000, description="The most rows answered.")


def objects_of(snapshot):
    """Every object in the world with what it is, where it is now and its physics: the
    rows a dataset needs. `value` is the number a camera's segmentation gives its pixels."""
    from ..scene import COPY, expanded, group_of

    states = {state.id: state for state in snapshot.entities}
    rows = []
    # Groups count as their copies, numbered as the engine's legend numbers them.
    for index, e in enumerate(expanded(snapshot.scene.entities)):
        state = states.get(e.id)
        recipe = json.loads(e.recipe) if e.recipe else {}
        shapes = len(e.mesh.colliders) if e.mesh else int(e.shape in ("box", "sphere"))
        rows.append(
            {
                "value": index + 1,
                "id": e.id,
                "label": e.label or e.shape,
                "name": e.name,
                "kind": e.source or e.asset_id or e.shape,
                "position": [round(v, 4) for v in (state.position if state else e.position)],
                "quaternion": [round(v, 5) for v in (state.quaternion if state else e.quaternion)],
                "size_m": [round(v, 4) for v in e.size],
                "movable": bool(e.mass) and e.shape != "robot",
                "mass_kg": round(e.mass, 3),
                "matter": recipe.get("matter"),
                "friction": list(e.friction) if e.friction else None,
                "collision_shapes": shapes,
                **({"group": group_of(e.id)} if COPY in e.id else {}),
                **({"credit": e.credit} if e.credit else {}),
            }
        )
    return rows


def list_objects(runtime, request: ObjectsRequest):
    """Every object's row, all of them in the file. The answer gives single objects in
    full and each group in one line (its copies' rows with `group`, paged), so a park of a
    thousand flowers stays readable."""
    snapshot = runtime._observe()
    rows = objects_of(snapshot)
    root = (
        runtime.training.root.parent / "exports"
        if getattr(runtime, "training", None)
        else Path("artifacts/exports")
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"objects-scene-{snapshot.scene.version}.json"
    path.write_text(json.dumps({"scene_version": snapshot.scene.version, "objects": rows}))
    if request.label:
        rows = [row for row in rows if row["label"] == request.label]
    if request.group:
        rows = [row for row in rows if row.get("group") == request.group]
        page = rows[request.offset : request.offset + request.limit]
        return {
            "scene_version": snapshot.scene.version,
            "file": str(path),
            "copies": len(rows),
            "objects": page,
        }
    groups = {}
    for row in rows:
        if "group" in row:
            groups.setdefault(row["group"], []).append(row)
    singles = [row for row in rows if "group" not in row]
    return {
        "scene_version": snapshot.scene.version,
        "file": str(path),
        "objects": singles[request.offset : request.offset + request.limit],
        "groups": [
            {
                "group": group,
                "label": members[0]["label"],
                "kind": members[0]["kind"],
                "copies": len(members),
                "values": [members[0]["value"], members[-1]["value"]],
                "size_m": members[0]["size_m"],
                "collision_shapes": members[0]["collision_shapes"],
            }
            for group, members in groups.items()
        ],
    }


def check_world(runtime, request: CheckRequest):
    from .check import check

    snapshot = runtime._observe()
    report = check(snapshot.scene, request.seconds, environments=runtime.environments)
    if request.arm_reach:
        from .reach import measure

        reach = measure(snapshot.scene, request.arm_reach)
        report["arm_reach"] = reach
        for target in reach["targets"]:
            if not target["within_1cm"]:
                report["problems"].append(
                    f"{reach['robot']} found no fingertip position within 1 cm of "
                    f"{target['object']} at {target['world_m']} (miss {target['error_m']:.3f} m)."
                )
        report["ok"] = not report["problems"]
    return report


def arrange_model(runtime, request):
    from .arrange import arrange_models

    return arrange_models(runtime, request)


HANDLERS = {
    "place_model": (PlaceModels, place_models),
    "arrange_model": (ArrangeModel, arrange_model),
    "add_structure": (AddStructure, add_structure),
    "build_fixture": (BuildFixture, build_fixture),
    "set_surface": (SetSurface, set_surface),
    "add_light": (AddLights, add_lights),
    "set_sky": (SetSky, set_sky),
    "set_atmosphere": (SetAtmosphere, set_atmosphere),
    "check_world": (CheckRequest, check_world),
    "list_objects": (ObjectsRequest, list_objects),
    "add_hills": (AddHills, add_hills),
}
Mode = Literal["edit", "read"]
