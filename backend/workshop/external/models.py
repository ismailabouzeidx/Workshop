"""Bounded external-tool requests, generated assets and physical evidence."""

from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from ..scene import MAX_ENVIRONMENT_ENTITIES, EntityDefinition, EnvironmentSource, Vector3

# Scene files people bring in; the copy lives inside the job folder.
MAX_IMPORT_BYTES = 8 * 1024 * 1024 * 1024


class GenerateEnvironment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    # Hidden from the agent's tool schema: agents only ever generate.
    kind: SkipJsonSchema[Literal["generate"]] = "generate"
    description: str = Field(min_length=1, max_length=2000)
    authoring_code: str = Field(
        min_length=1,
        # A live session's replayed edits can be longer than one written script.
        max_length=400000,
        description="Blender Python that builds the scene with bpy, seed and random.",
    )
    train_seeds: tuple[int, ...] = Field(
        default=(42,),
        min_length=1,
        max_length=8,
        description="Seeds for training layouts, e.g. [42].",
    )
    evaluation_seeds: tuple[int, ...] = Field(
        default=(),
        max_length=8,
        description="Optional held-out seeds, none shared with train_seeds, e.g. [1042].",
    )
    spawn_points: tuple[Vector3, ...] = Field(
        default=(),
        max_length=4,
        description=(
            "Optional robot root positions [x, y, z] in meters, at least 1 m apart, about "
            "0.55 m above the floor. Omit them to let Workshop find open floor, or add "
            "Empties named workshop_spawn in Blender."
        ),
    )
    collision_threshold: float = Field(default=0.03, ge=0.01, le=0.1)
    look: Literal["baked", "materials"] = Field(
        default="baked",
        description=(
            "baked: Cycles bakes the scene's own lights into its surfaces (looks like a "
            "Blender render; minutes per seed). materials: the editor's live sun lights "
            "plain materials."
        ),
    )
    draft: bool = Field(
        default=False,
        description=(
            "True for a quick look at the layout, about a minute: no lighting bake and coarse "
            "collision shapes; a draft returns its layout report but cannot be "
            "validated or loaded. Generate the accepted scene again with draft=false."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def drafts_are_not_baked(cls, values):
        if isinstance(values, dict) and values.get("draft"):
            return {**values, "look": "materials"}
        return values

    @model_validator(mode="after")
    def dataset(self):
        seeds = (*self.train_seeds, *self.evaluation_seeds)
        if any(s < 0 or s > 2**31 - 1 for s in seeds):
            raise ValueError("Seeds must be in [0, 2^31-1].")
        if len(set(seeds)) != len(seeds):
            shared = sorted(set(self.train_seeds) & set(self.evaluation_seeds))
            raise ValueError(
                f"evaluation_seeds must not repeat train_seeds (both contain {shared})."
                if shared
                else "Seeds must not repeat within train_seeds or evaluation_seeds."
            )
        check_spawn_points(self.spawn_points)
        return self

    @property
    def seeds(self) -> tuple[int, ...]:
        return (*self.train_seeds, *self.evaluation_seeds)


def check_spawn_points(points):
    if any(abs(v) > 32 for p in points for v in p):
        raise ValueError("Spawn coordinates must be within 32 meters of the origin.")
    if any(
        sum((a - b) ** 2 for a, b in zip(p, q)) < 1
        for i, p in enumerate(points)
        for q in points[:i]
    ):
        raise ValueError("Spawn points must be at least one meter apart.")


class ImportEnvironment(BaseModel):
    """A scene file the user chose in the editor. Agents never start imports."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["import"] = "import"
    description: str = Field(min_length=1, max_length=2000)
    # Base name only; the file itself is copied into the job folder.
    source_name: str = Field(pattern=r"^[^/\\\x00]{1,200}\.(blend|glb)$")
    format: Literal["blend", "glb"]
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_bytes: int = Field(gt=0, le=MAX_IMPORT_BYTES)
    # Empty: `workshop_spawn` empties in the file, else open floor Workshop finds.
    spawn_points: tuple[Vector3, ...] = Field(default=(), max_length=4)
    collision_threshold: float = Field(default=0.03, ge=0.01, le=0.1)
    # "baked": Cycles bakes the file's own lighting into lightmaps (slower, closer to
    # Blender's renders); "materials": surfaces keep their colors under the editor's sun.
    look: Literal["materials", "baked"] = "materials"

    @model_validator(mode="after")
    def source(self):
        if self.source_name.rsplit(".", 1)[1] != self.format:
            raise ValueError("The file extension must match its format.")
        check_spawn_points(self.spawn_points)
        return self

    @property
    def seeds(self) -> tuple[int, ...]:
        return (0,)


def request_kind(value):
    # Jobs written before imports existed have no kind and are generations.
    kind = value.get("kind") if isinstance(value, dict) else getattr(value, "kind", None)
    return kind or "generate"


EnvironmentRequestModel = Annotated[
    Annotated[GenerateEnvironment, Tag("generate")] | Annotated[ImportEnvironment, Tag("import")],
    Discriminator(request_kind),
]


class EditScene(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    code: str = Field(
        min_length=1,
        max_length=60000,
        description="Blender Python run in the live scene, which keeps everything earlier "
        "edits made: bpy, seed, random and `from workshop_blender import ...` as in "
        "authoring_code.",
    )


class BuildScene(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    description: str = Field(min_length=1, max_length=2000)
    evaluation_seeds: tuple[int, ...] = Field(
        default=(),
        max_length=8,
        description="Optional held-out seeds: the edits replay with them, so only what "
        "they place with random differs.",
    )
    spawn_points: tuple[Vector3, ...] = Field(default=(), max_length=4)
    look: Literal["baked", "materials"] = "baked"
    draft: bool = Field(
        default=False,
        description="True for the layout report in about a minute, without a "
        "bake or fine collision; build again with draft=false to validate and load.",
    )


LicenseFamily = Literal[
    "CC0", "CC-BY", "CC-BY-SA", "CC-BY-ND", "CC-BY-NC", "CC-BY-NC-SA", "CC-BY-NC-ND"
]


AssetSource = Literal["simready", "polyhaven", "abo", "gso", "obj", "acg"]


class SearchAssets(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    source: AssetSource | None = Field(
        default=None, description="Restrict to one source. Use simready for NVIDIA OpenUSD models."
    )
    query: str = Field(
        default="",
        max_length=120,
        description="What to find, e.g. 'tool cart', 'wooden chair', 'overcast sky'.",
    )
    queries: tuple[Annotated[str, Field(min_length=1, max_length=120)], ...] = Field(
        default=(),
        max_length=24,
        description="Several searches in one call, e.g. a whole room's shopping list "
        "['sofa', 'coffee table', 'floor lamp']; each gets its own results.",
    )
    kind: Literal["models", "textures", "hdris"] | None = Field(
        default=None,
        description="models: 3D objects; textures: surface materials; hdris: skies that "
        "light the scene. Omit to search all three.",
    )
    limit: int = Field(default=12, ge=1, le=25, description="Results per query.")
    licenses: tuple[LicenseFamily, ...] = Field(
        default=(),
        description="Only assets under these license families, when the person asks for "
        "it (e.g. ['CC0'] for no conditions, or no NC ones for commercial use). Omit to "
        "search every source; every result names its license.",
    )

    @model_validator(mode="after")
    def one_form(self):
        if bool(self.query.strip()) == bool(self.queries):
            raise ValueError(
                "search_assets needs query (one string, e.g. 'grass lawn') or queries (a list, "
                "e.g. ['grass lawn', 'gravel path']), not both and not neither; this call "
                f"had {'both' if self.queries else 'neither'}."
            )
        return self


class BrowseAssets(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    source: AssetSource | None = Field(
        default=None, description="Restrict to one source. Use simready for NVIDIA OpenUSD models."
    )
    category: str = Field(
        default="",
        max_length=120,
        description="A catalog section or part of its path, e.g. 'Furniture', "
        "'Furniture/Seating', 'Trees', 'Hand Tools'. Empty lists the sections and their "
        "asset counts.",
    )
    kind: Literal["models", "textures", "hdris"] = "models"
    # Objaverse alone files thousands of objects under a section.
    offset: int = Field(default=0, ge=0, le=60000)
    limit: int = Field(default=40, ge=1, le=100)
    licenses: tuple[LicenseFamily, ...] = Field(
        default=(),
        description="Only assets under these license families, when the person asks for "
        "it (e.g. ['CC0']). Omit to browse every source; every asset names its license.",
    )


class FetchAsset(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    asset_ids: tuple[Annotated[str, Field(pattern=r"^[A-Za-z0-9_]{1,80}$")], ...] = Field(
        min_length=1,
        max_length=24,
        description="Ids returned by search_assets or browse_assets, e.g. ['tool_cart', "
        "'concrete_floor_worn_001']; fetch everything a scene needs in one call.",
    )


class EnvironmentRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    job_id: UUID


class VariantRequest(EnvironmentRequest):
    seed: int = Field(ge=0, le=2**31 - 1)


class LoadEnvironmentRequest(VariantRequest):
    scene_version: int = Field(ge=0)


class SpawnProbe(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    spawn: Vector3
    settled_position: Vector3
    speed: float
    contacts: int
    passed: bool
    message: str


class LayoutReport(BaseModel):
    """How a variant's objects sit, judged from their world-aligned bounds: what an
    author fixes before baking or revising. Boxes are a rough measure, so an object
    tucked under another may show as overlapping it."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    floor_z: float | None = None
    # Distinct Poly Haven models, the objects placed from them, and scripted meshes.
    models: int = 0
    placements: int = 0
    primitives: int = 0
    floating: tuple[str, ...] = ()
    sunk: tuple[str, ...] = ()
    overlapping: tuple[str, ...] = ()
    outside: tuple[str, ...] = ()
    heaviest: tuple[str, ...] = ()

    def lines(self):
        return (*self.floating, *self.sunk, *self.overlapping, *self.outside)


class EnvironmentValidation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    content_sha256: str
    passed: bool
    probes: tuple[SpawnProbe, ...]
    message: str


# Fields of variants saved before Workshop stopped rendering previews and photos.
RETIRED_VARIANT_FIELDS = ("previews", "preview_note", "photos", "photo_note")


class EnvironmentVariant(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    seed: int
    split: Literal["train", "evaluation"]
    content_sha256: str
    manifest_sha256: str
    bounds: tuple[Vector3, Vector3]
    objects: int
    collision_hulls: int
    # Imports choose spawn points while processing; generated jobs request them.
    spawn_points: tuple[Vector3, ...] = ()
    triangles: int = 0
    # What an import changed or left out, e.g. missing external images.
    notes: tuple[str, ...] = ()
    # Library material IDs used by this variant (Poly Haven, CC0).
    textures: tuple[str, ...] = ()
    # What the authoring code printed while building this seed (its last 2,000 characters).
    output: str = ""
    layout: LayoutReport | None = None
    validation: EnvironmentValidation | None = None

    @model_validator(mode="before")
    @classmethod
    def without_retired(cls, values):
        """A job saved with previews or photos still loads, without them."""
        if isinstance(values, dict):
            return {k: v for k, v in values.items() if k not in RETIRED_VARIANT_FIELDS}
        return values


class EnvironmentAsset(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    source: EnvironmentSource
    entities: tuple[EntityDefinition, ...] = Field(
        min_length=1, max_length=MAX_ENVIRONMENT_ENTITIES
    )


class EnvironmentJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: UUID = Field(default_factory=uuid4)
    provider: Literal["blender"] = "blender"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    request: EnvironmentRequestModel
    status: Literal["starting", "generating", "processing", "ready", "failed", "cancelled"] = (
        "starting"
    )
    message: str = "Preparing isolated Blender authoring."
    variants: tuple[EnvironmentVariant, ...] = ()
    versions: dict[str, str] = Field(default_factory=dict)

    @property
    def active(self):
        return self.status in ("starting", "generating", "processing")
