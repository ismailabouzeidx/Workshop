"""Scene definitions and immutable physics observations, in meters and Z-up."""

import math
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .actions import ActionExecution
from .walking import WalkStatus

Vector3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]
Status = Literal["paused", "initializing", "running", "error"]


class TerrainDefinition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["flat", "stairs", "rough", "hurdles"] = "flat"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    size: float = Field(default=8, ge=4, le=20)
    step_height: float = Field(default=0.08, ge=0.01, le=0.25)
    step_width: float = Field(default=0.35, ge=0.2, le=1)
    roughness: float = Field(default=0.03, ge=0, le=0.15)
    hurdle_height: float = Field(
        default=0.12,
        ge=0.02,
        le=0.4,
        description="Height of the hurdle bars, in meters. A Go2 steps over 0.12 m bars; "
        "to make a robot jump, set them taller than it can step over.",
    )
    levels: int = Field(
        default=1,
        ge=1,
        le=20,
        description="Patches in a row of rising difficulty, up to this terrain's own "
        "settings. Set by training: a task with a terrain curriculum trains on at least "
        "10. Leave it at 1.",
    )
    # Training variety, only as the person asks for it: the editor shows one patch at
    # the terrain's own settings, and evaluation tests that patch.
    patches: int = Field(
        default=1,
        ge=1,
        le=32,
        description="Training only: patches of this terrain side by side, robots spread "
        "evenly across them, each patch drawn from the *_range settings. 1 trains on one "
        "patch at this terrain's own settings.",
    )
    step_height_range: tuple[float, float] | None = Field(
        default=None,
        description="Training only: [low, high] stair rise in meters the patches draw "
        "from; with levels, rising from low to high. Evaluation uses step_height.",
    )
    step_width_range: tuple[float, float] | None = Field(
        default=None,
        description="Training only: [low, high] tread depth in meters; harder patches "
        "are narrower. Evaluation uses step_width.",
    )
    roughness_range: tuple[float, float] | None = Field(
        default=None,
        description="Training only: [low, high] bump height in meters for rough "
        "patches. Evaluation uses roughness.",
    )
    hurdle_height_range: tuple[float, float] | None = Field(
        default=None,
        description="Training only: [low, high] bar height in meters for hurdle "
        "patches. Evaluation uses hurdle_height.",
    )

    @model_validator(mode="after")
    def variety(self):
        limits = {
            "step_height_range": ("stairs", 0.01, 0.25),
            "step_width_range": ("stairs", 0.2, 1.0),
            "roughness_range": ("rough", 0.0, 0.15),
            "hurdle_height_range": ("hurdles", 0.02, 0.4),
        }
        for name, (kind, low, high) in limits.items():
            value = getattr(self, name)
            if value is None:
                continue
            if self.kind != kind:
                raise ValueError(f"{name} is for {kind} terrain; this terrain is {self.kind}.")
            if not low <= value[0] <= value[1] <= high:
                raise ValueError(
                    f"{name} must be [low, high] with {low} <= low <= high <= {high} meters."
                )
        if self.kind == "flat" and self.patches > 1:
            raise ValueError("Flat terrain has no patches to vary; use stairs, rough or hurdles.")
        return self

    @property
    def gridded(self):
        """Whether training lays this terrain out as a grid of patches."""
        return self.kind != "flat" and (self.levels > 1 or self.patches > 1)

    def held(self):
        """This terrain as evaluation tests it: one patch at its own settings."""
        return self.model_copy(
            update={
                "levels": 1,
                "patches": 1,
                "step_height_range": None,
                "step_width_range": None,
                "roughness_range": None,
                "hurdle_height_range": None,
            }
        )


class CameraDefinition(BaseModel):
    """MuJoCo camera frame: local +X right, +Y up, viewing along -Z."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    entity_id: str | None = None
    body: str | None = None
    position: Vector3 = (0.3, 0, 0.1)
    quaternion: Quaternion = (0.5, 0.5, -0.5, -0.5)
    fovy: float = Field(default=60, ge=15, le=120)
    width: int = Field(default=320, ge=64, le=512)
    height: int = Field(default=240, ge=64, le=512)
    depth: bool = True
    # Which scene object each pixel shows, numbered as the scene lists its objects.
    segmentation: bool = True

    @model_validator(mode="after")
    def frame(self):
        if (self.entity_id is None) != (self.body is None):
            raise ValueError("Attach a camera with both entity_id and body, or neither for world.")
        if sum(x * x for x in self.quaternion) < 1e-12:
            raise ValueError("Camera rotation needs a nonzero quaternion.")
        return self


class JointPose(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    position: float
    velocity: float = 0


class BodyPose(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    position: Vector3
    quaternion: Quaternion


class TriangleMesh(BaseModel):
    """Portable geometry; asset files and SDK handles never enter the owner port."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    vertices: tuple[Vector3, ...] = Field(min_length=4, max_length=4096)
    faces: tuple[tuple[int, int, int], ...] = Field(min_length=4, max_length=8192)

    @model_validator(mode="after")
    def indices(self):
        if any(min(f) < 0 or max(f) >= len(self.vertices) or len(set(f)) != 3 for f in self.faces):
            raise ValueError("Mesh faces must reference three distinct existing vertices.")
        return self


MAX_ASSET_BYTES = 16 * 1024 * 1024
# A sky's cube cross is 4096 x 3072; model and surface images stay at 1024 or 2048.
MAX_TEXTURE_SIZE = 4096


class AssetRef(BaseModel):
    """A content-addressed file in the project's `assets/` folder."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    size: int = Field(gt=0, le=MAX_ASSET_BYTES)
    media_type: Literal["model/obj", "image/png", "image/jpeg"]


class SceneReference(AssetRef):
    """User-supplied image for scene authoring, stored as a resized JPEG."""

    media_type: Literal["image/jpeg"] = "image/jpeg"
    filename: str = Field(min_length=1, max_length=256)


class TextureRef(AssetRef):
    """An albedo image, with where it came from and its license."""

    media_type: Literal["image/png", "image/jpeg"]
    width: int = Field(ge=1, le=MAX_TEXTURE_SIZE)
    height: int = Field(ge=1, le=MAX_TEXTURE_SIZE)
    source: str = Field(min_length=1, max_length=200)
    license: str = Field(min_length=1, max_length=64)


class AuthoredFaces(BaseModel):
    """Consecutive OBJ faces belonging to one authored object, with part-local bounds."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=120)
    end: int = Field(gt=0, le=65536)
    low: Vector3
    high: Vector3


class MeshAppearance(BaseModel):
    """Render-only surface: a UV-mapped mesh, optional albedo texture and finish.

    Physics, validation and training keep using the inline welded `visual` and
    convex `colliders`; this layer only changes what renderers draw.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    mesh: AssetRef
    triangles: int = Field(ge=1, le=65536)
    objects: tuple[AuthoredFaces, ...] = Field(default=(), exclude_if=lambda value: not value)
    texture: TextureRef | None = None
    tint: tuple[float, float, float, float] = (1, 1, 1, 1)
    # MuJoCo material finish: highlight strength and tightness, and light the
    # surface gives off itself (lamps, or lighting already baked into its texture).
    specular: float = Field(default=0.08, ge=0, le=1)
    shininess: float = Field(default=0.1, ge=0, le=1)
    emission: float = Field(default=0, ge=0, le=1)
    # Physically based finish, as Filament draws it (glTF's metal-roughness model): how
    # metallic and how rough the surface is, and an image holding ambient occlusion,
    # roughness and metalness in its red, green and blue. Unset, Filament derives the finish
    # from specular and shininess, as surfaces imported before had it.
    metallic: float | None = Field(default=None, ge=0, le=1)
    roughness: float | None = Field(default=None, ge=0, le=1)
    orm: TextureRef | None = None
    # How the texture's values are encoded: photographs and glTF base colors are sRGB;
    # Blender's lightmaps were stored linear.
    color_space: Literal["linear", "srgb"] = "linear"
    # Whether the texture's alpha cuts the surface out (leaves, fences, labels).
    cutout: bool = False
    # A ceiling or roof, which views from above leave out to see inside (geom group 1).
    overhead: bool = False
    # "baked": the texture already holds the scene's lighting (an import's lightmap);
    # renderers then light it only enough for robots to cast shadows onto it.
    lighting: Literal["live", "baked"] = "live"
    # Average outward normal of a baked surface, which sets how lights reach it.
    facing: Vector3 | None = None

    @model_validator(mode="after")
    def kinds(self):
        if self.objects:
            ends = [group.end for group in self.objects]
            if ends[-1] != self.triangles or any(b <= a for a, b in zip(ends, ends[1:])):
                raise ValueError("Authored objects must cover the surface faces in order.")
        if self.mesh.media_type != "model/obj":
            raise ValueError("Appearance meshes are OBJ files.")
        if any(not 0 <= value <= 1 for value in self.tint):
            raise ValueError("Appearance tint channels must be within [0, 1].")
        if (self.lighting == "baked") != (self.facing is not None) or (
            self.lighting == "baked"
            and (self.texture is None or sum(v * v for v in self.facing) < 1e-6)
        ):
            raise ValueError("Baked surfaces need a lightmap texture and a facing direction.")
        return self


# Samples one heightfield may hold, and a scene's heightfields together (about 2 MiB of
# heights each in the project file).
MAX_HEIGHTFIELD_SAMPLES = 1 << 20
HEIGHTFIELD_LEVELS = 65535


class HeightField(BaseModel):
    """Sculpted ground as heights on a regular grid: MuJoCo's heightfield, one exact
    collision shape for hills and hollows that convex hulls would fill in."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    # The grid's middle at its lowest height, in the entity's frame.
    center: Vector3
    # Meters from the middle to the grid's edges along x and y.
    half_size: tuple[float, float]
    rows: int = Field(ge=2, le=4096)  # Along y.
    columns: int = Field(ge=2, le=4096)  # Along x.
    # Meters from the lowest sample to the highest.
    rise: float = Field(gt=0, le=256)
    # rows x columns little-endian uint16 heights, row by row from -y and each row from
    # -x, in base64: 0 is the lowest sample and HEIGHTFIELD_LEVELS the highest.
    heights: str = Field(min_length=8)

    @model_validator(mode="after")
    def grid(self):
        import base64

        import numpy as np

        if not all(0 < h <= 256 for h in self.half_size):
            raise ValueError("A heightfield spans at most 512 m on a side.")
        if self.rows * self.columns > MAX_HEIGHTFIELD_SAMPLES:
            raise ValueError(f"A heightfield holds at most {MAX_HEIGHTFIELD_SAMPLES:,} samples.")
        try:
            data = base64.b64decode(self.heights, validate=True)
        except ValueError as error:
            raise ValueError("Heightfield heights must be base64.") from error
        if len(data) != 2 * self.rows * self.columns:
            raise ValueError("Heightfield heights must hold rows x columns samples.")
        values = np.frombuffer(data, dtype="<u2")
        # MuJoCo rescales heights between their lowest and highest, so both must be there.
        if values.min() != 0 or values.max() != HEIGHTFIELD_LEVELS:
            raise ValueError("Heightfield heights must run from 0 to their highest level.")
        return self


class MeshGeometry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    visual: TriangleMesh
    # Convex collision shapes; a part that only shows the scene may have none.
    colliders: tuple[TriangleMesh, ...] = Field(default=(), max_length=128)
    # Ground the part's robots walk on, colliding exactly; see HeightField.
    heightfield: HeightField | None = None
    # One render surface per material; imported scenes mix several per entity.
    surfaces: tuple[MeshAppearance, ...] = Field(default=(), max_length=64)

    @model_validator(mode="before")
    @classmethod
    def single_appearance(cls, data):
        # Earlier projects stored at most one surface as `appearance`.
        if isinstance(data, dict) and "appearance" in data:
            data = dict(data)
            appearance = data.pop("appearance")
            if appearance is not None and "surfaces" not in data:
                data["surfaces"] = (appearance,)
        return data


# Static parts an imported or generated environment may become (importer.MAX_PARTS), the
# movable objects (workshop_mass) it may hold besides, the entities a project scene may hold
# (a group counts once; its copies are bounded by MAX_GROUP_COPIES and every scene's shapes
# by projects.MAX_SCENE_GEOMS), and the movable ones among them, each a body that moves.
MAX_ENVIRONMENT_PARTS = 64
MAX_ENVIRONMENT_PROPS = 16
MAX_ENVIRONMENT_ENTITIES = MAX_ENVIRONMENT_PARTS + MAX_ENVIRONMENT_PROPS
MAX_SCENE_ENTITIES = 256
MAX_MOVING_ENTITIES = MAX_ENVIRONMENT_PARTS + 32
# Copies one group may hold (EntityDefinition.copies), and the separator of a copy's own id.
MAX_GROUP_COPIES = 1000
COPY = "#"


class EnvironmentSource(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    job_id: UUID
    seed: int
    split: Literal["train", "evaluation"]
    description: str
    content_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    spawn_points: tuple[Vector3, ...] = Field(min_length=1, max_length=4)
    bounds: tuple[Vector3, Vector3]
    origin: Literal["generated", "imported"] = "generated"
    # The imported file's sha256, so a saved scene names exactly what it came from.
    source_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    # Direction the authored sun's light travels; the editor's sun follows it.
    sun_direction: Vector3 | None = None
    # The world that lit the scene as the editor's skybox: MuJoCo's cube cross
    # ".U..LFRB.D.." in a 4x3 grid of square faces.
    sky: TextureRef | None = None

    @model_validator(mode="before")
    @classmethod
    def without_display(cls, values):
        """A scene saved with the removed three.js view's display files still loads."""
        if isinstance(values, dict) and "display" in values:
            return {k: v for k, v in values.items() if k != "display"}
        return values

    @model_validator(mode="after")
    def region(self):
        if any(a >= b for a, b in zip(*self.bounds)):
            raise ValueError("Environment bounds need positive extent on each axis.")
        if (self.origin == "imported") != (self.source_sha256 is not None):
            raise ValueError("Imported environments record their source file hash.")
        if self.sun_direction is not None and (
            sum(v * v for v in self.sun_direction) < 1e-6 or self.sun_direction[2] >= 0
        ):
            raise ValueError("The sun must shine downward.")
        return self


class CopyPose(BaseModel):
    """One copy of a group (EntityDefinition.copies): where it stands relative to the
    group's own position and turn, turned `yaw` degrees counterclockwise about z."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    number: int = Field(ge=1)
    position: Vector3
    yaw: float = 0.0


class EntityDefinition(BaseModel):
    """An asset/primitive and its saved starting configuration; never live state."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    # What it is in a word or two ("sofa", "wall", "robot"): the class a camera's
    # segmentation names its pixels with.
    label: str | None = Field(default=None, max_length=60)
    shape: Literal["box", "sphere", "plane", "robot", "mesh"]
    size: Vector3  # Full box dimensions; sphere radius in size[0].
    position: Vector3
    quaternion: Quaternion = (1, 0, 0, 0)
    # How a movable thing's shapes turn inside its body: a fruit laid on its side rests so
    # while its body stays upright, as mjlab's place command keeps the bodies it resets.
    tilt: Quaternion = (1, 0, 0, 0)
    color: str
    mass: float = 0
    asset_id: str | None = None
    initial_joints: tuple[JointPose, ...] = ()
    controller: Literal["passive", "home_hold", "source_position", "source_control"] = "passive"
    mesh: MeshGeometry | None = None
    # Surface physics: sliding, torsional and rolling friction of every shape it collides
    # with; None keeps MuJoCo's usual (0.8, 0.005, 0.0001).
    friction: tuple[float, float, float] | None = None
    # What the world tools built it from: a catalog model's id, or a structure's kind and
    # surface, and the credit its license asks for.
    source: str | None = Field(default=None, max_length=200)
    credit: str | None = Field(default=None, max_length=300)
    # The world tool request that built it as JSON (a structure's numbers and surfaces, a
    # model's scale), so set_surface can rebuild it.
    recipe: str | None = Field(default=None, max_length=8000)
    # Copies of this static model that stand as one group (an avenue of trees, a bed of
    # flowers): each is an object of its own, `{id}#{number}` (expanded), sharing this
    # entity's mesh. Empty for a single object; left out of saved files then.
    copies: tuple[CopyPose, ...] = Field(
        default=(), max_length=MAX_GROUP_COPIES, exclude_if=lambda copies: not copies
    )


def copy_id(group: str, number: int) -> str:
    return f"{group}{COPY}{number}"


def group_of(object_id: str) -> str:
    """The entity an object id belongs to: a copy's group, or the id itself."""
    return object_id.split(COPY, 1)[0]


def expanded(entities) -> list[EntityDefinition]:
    """Every object the entities make, in order: each entity as it is, and each group as
    its copies, standalone entities with their own ids and world poses. Every reader that
    numbers objects (segmentation values, list_objects) or tests them one by one (checks,
    supports) reads this list, so a copy is an object like any other."""
    found = []
    for entity in entities:
        if entity.copies:
            found.extend(copies_of(entity))
        else:
            found.append(entity)
    return found


# Recently expanded groups by identity (entities are immutable): supports and checks
# expand the same groups many times over.
_EXPANDED: dict[int, tuple] = {}


def copies_of(entity) -> list[EntityDefinition]:
    """A group's copies as standalone entities (expanded)."""
    cached = _EXPANDED.get(id(entity))
    if cached is not None and cached[0] is entity:
        return cached[1]
    found = []
    w, x, y, z = entity.quaternion
    for copy in entity.copies:
        offset = rotated(entity.quaternion, copy.position)
        half = math.radians(copy.yaw) / 2
        c, s = math.cos(half), math.sin(half)
        # The group's turn, then the copy's own about z (w x y z products).
        turn = (w * c - z * s, x * c + y * s, y * c - x * s, z * c + w * s)
        found.append(
            entity.model_copy(
                update={
                    "id": copy_id(entity.id, copy.number),
                    "position": tuple(p + o for p, o in zip(entity.position, offset)),
                    "quaternion": turn,
                    "copies": (),
                }
            )
        )
    if len(_EXPANDED) > 256:
        _EXPANDED.clear()
    _EXPANDED[id(entity)] = (entity, found)
    return found


def rotated(quaternion, vector):
    """`vector` turned by the unit quaternion (w, x, y, z)."""
    w, x, y, z = quaternion
    norm = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    vx, vy, vz = vector
    # v + 2 w (q x v) + 2 q x (q x v)
    cx, cy, cz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    dx, dy, dz = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    return (vx + 2 * (w * cx + dx), vy + 2 * (w * cy + dy), vz + 2 * (w * cz + dz))


class EntityState(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    position: Vector3
    quaternion: Quaternion = (1, 0, 0, 0)
    velocity: Vector3 = (0, 0, 0)
    joints: tuple[JointPose, ...] = ()
    targets: tuple[JointPose, ...] = ()
    bodies: tuple[BodyPose, ...] = ()


class LightDefinition(BaseModel):
    """A light Filament draws, in photometric units.

    The sun is directional: `intensity` is its illuminance in lux on a surface facing it
    (about 100,000 at a clear noon, 10,000 overcast, a few hundred at dusk). Spot and point
    lamps give off `intensity` lumens (a household bulb 800, a work light 5,000).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    kind: Literal["sun", "spot", "point"]
    position: Vector3 = (0, 0, 3)
    # Where the light travels: down and across for the sun, the cone's axis for a spot.
    direction: Vector3 = (0.3, -0.3, -1)
    intensity: float = Field(gt=0, le=200000)
    color: tuple[float, float, float] = (1.0, 0.96, 0.9)
    # A spot's cone, degrees from its axis to its edge.
    cutoff: float = Field(default=45, ge=1, le=90)
    # The bulb's radius in meters (the sun's softness at 0.5): larger makes softer shadows.
    radius: float = Field(default=0.05, ge=0, le=5)
    shadows: bool = True

    @model_validator(mode="after")
    def aim(self):
        if sum(v * v for v in self.direction) < 1e-9:
            raise ValueError("A light needs a nonzero direction.")
        if self.kind == "sun" and self.direction[2] >= 0:
            raise ValueError("The sun must shine downward (direction z below 0).")
        if not all(0 <= c <= 1 for c in self.color):
            raise ValueError("Light colors are linear RGB within [0, 1].")
        return self


class SkyDefinition(BaseModel):
    """An HDRI sky: the background and the image light that fills every shadow."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    hdri: str = Field(min_length=1, max_length=120)
    # The sky as MuJoCo's cube cross (".U..LFRB.D.." in a 4x3 grid of square faces), sRGB,
    # scaled so its brightest half percent clips; `light` restores its brightness.
    cube: TextureRef
    light: float = Field(gt=0, le=1e9)
    # How bright the background shows against the image light (MuJoCo draws a skybox far
    # brighter than its texels otherwise).
    display: float = Field(default=1.0, gt=0, le=1e9)
    show: bool = True
    credit: str | None = Field(default=None, max_length=300)


class Atmosphere(BaseModel):
    """Camera and air: exposure, fog and bloom, as Filament applies them."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    # Exposure compensation in stops; lights are calibrated so 0 suits day and lit rooms.
    exposure: float = Field(default=0.0, ge=-6, le=6)
    # Fog: how dense (0 clears it; 0.002 a light outdoor haze, 0.05 a thick mist), its color
    # and how far from the camera it starts in meters.
    fog: float = Field(default=0.0, ge=0, le=0.5)
    fog_color: tuple[float, float, float] = (0.6, 0.64, 0.7)
    fog_start: float = Field(default=10.0, ge=0, le=1000)
    # Glow around the brightest highlights (lamps, sunlit chrome); 0 turns it off.
    bloom: float = Field(default=0.04, ge=0, le=1)
    # Darkened frame corners, as a real lens has; it bands over a bright sky.
    vignette: bool = False


class OpeningView(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    eye: Vector3
    target: Vector3
    fovy: float = Field(default=45, ge=15, le=100)

    @model_validator(mode="after")
    def sightline(self):
        if math.dist(self.eye, self.target) < 0.05:
            raise ValueError("The opening camera needs a distinct eye and target.")
        return self


class SceneLook(BaseModel):
    """How a composed world is lit and filmed; physics never reads it."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    opening_view: OpeningView | None = None
    show_ground_plane: bool = Field(
        default=True, description="Draw the bare horizon beyond the authored floor."
    )
    lights: tuple[LightDefinition, ...] = Field(default=(), max_length=16)
    sky: SkyDefinition | None = None
    atmosphere: Atmosphere = Field(default_factory=Atmosphere)

    @model_validator(mode="after")
    def unique(self):
        ids = [light.id for light in self.lights]
        if len(ids) != len(set(ids)):
            raise ValueError("Light IDs must be unique.")
        if sum(light.kind == "sun" for light in self.lights) > 1:
            raise ValueError("A world has at most one sun.")
        return self


class SceneDefinition(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: str(uuid4()))
    version: int = 0
    next_robot: int = Field(default=1, ge=1)
    entities: tuple[EntityDefinition, ...]
    terrain: TerrainDefinition = Field(default_factory=TerrainDefinition)
    cameras: tuple[CameraDefinition, ...] = Field(default=(), max_length=4)
    source_environment: EnvironmentSource | None = None
    # A composed world's lights, sky and atmosphere; None keeps the editor's studio look.
    look: SceneLook | None = None

    def initial_states(self) -> tuple[EntityState, ...]:
        return tuple(
            EntityState(
                id=entity.id,
                position=entity.position,
                quaternion=entity.quaternion,
                joints=entity.initial_joints,
                targets=entity.initial_joints if entity.controller != "passive" else (),
            )
            for entity in self.entities
        )


class Snapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    revision: int = 0
    status: Status = "paused"
    ready: bool = False
    preparation: Literal["building", "warming"] | None = None
    time: float = 0
    steps: int = 0
    episode: int = 0
    timestep: float = 1 / 240
    backend: str = "mjlab"
    device: str
    error: str | None = None
    contacts: int = 0
    recording_dataset: str | None = None
    action: ActionExecution | None = None
    walk: WalkStatus | None = None
    scene: SceneDefinition
    entities: tuple[EntityState, ...]


def inspected_object(snapshot: Snapshot, object_id: str):
    """A selectable object's definition and live pose. Group members are static."""
    owner = group_of(object_id)
    entity = next((e for e in snapshot.scene.entities if e.id == owner), None)
    if entity is None:
        return None, None
    if owner == object_id:
        return entity, next((s for s in snapshot.entities if s.id == owner), None)
    for copy in copies_of(entity):
        if copy.id == object_id:
            return copy, EntityState(id=copy.id, position=copy.position, quaternion=copy.quaternion)
    return None, None


def drop_scene() -> SceneDefinition:
    return SceneDefinition(
        entities=(
            EntityDefinition(
                id="ground",
                name="Ground",
                label="ground",
                shape="plane",
                size=(20, 20, 0),
                position=(0, 0, 0),
                color="#444444",
            ),
            EntityDefinition(
                id="cube",
                name="Drop cube",
                label="box",
                shape="box",
                size=(0.6, 0.6, 0.6),
                position=(-0.65, 0, 2.4),
                quaternion=(0.981, 0.13, 0.08, 0.12),
                color="#aaaaaa",
                mass=1,
            ),
            EntityDefinition(
                id="sphere",
                name="Sphere",
                label="ball",
                shape="sphere",
                size=(0.28, 0.28, 0.28),
                position=(0.65, 0.1, 1.7),
                color="#999999",
                mass=0.5,
            ),
        ),
    )
