"""Bounded external-tool requests, generated assets and physical evidence."""

from datetime import UTC, datetime
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..scene import EntityDefinition, EnvironmentSource, Vector3


class GenerateEnvironment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    description: str = Field(min_length=1, max_length=2000)
    authoring_code: str = Field(
        min_length=1,
        max_length=24000,
        description="Blender Python that builds mesh objects with bpy, seed and random.",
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
        default=((-3, 0, 0.55),),
        min_length=1,
        max_length=4,
        description="Free robot root positions [x, y, z] in meters, at least 1 m apart.",
    )
    collision_threshold: float = Field(default=0.03, ge=0.01, le=0.1)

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
        if any(abs(v) > 32 for p in self.spawn_points for v in p):
            raise ValueError("Spawn coordinates must be within 32 meters of the origin.")
        if any(
            sum((a - b) ** 2 for a, b in zip(p, q)) < 1
            for i, p in enumerate(self.spawn_points)
            for q in self.spawn_points[:i]
        ):
            raise ValueError("Spawn points must be at least one meter apart.")
        return self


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


class EnvironmentValidation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    content_sha256: str
    passed: bool
    probes: tuple[SpawnProbe, ...]
    message: str


class Preview(BaseModel):
    """A host-rendered image of a variant, as the editor would draw it."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    view: Literal["overview", "robot"]
    file: str = Field(pattern=r"^[0-9]{1,10}-(overview|robot)\.jpg$")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    width: int = Field(ge=1, le=2048)
    height: int = Field(ge=1, le=2048)


class EnvironmentVariant(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    seed: int
    split: Literal["train", "evaluation"]
    content_sha256: str
    manifest_sha256: str
    bounds: tuple[Vector3, Vector3]
    objects: int
    collision_hulls: int
    # Library material IDs used by this variant (Poly Haven, CC0).
    textures: tuple[str, ...] = ()
    previews: tuple[Preview, ...] = ()
    # Why previews are absent, e.g. no offscreen OpenGL on this host.
    preview_note: str = ""
    validation: EnvironmentValidation | None = None


class EnvironmentAsset(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    source: EnvironmentSource
    entities: tuple[EntityDefinition, ...] = Field(min_length=1, max_length=48)


class EnvironmentJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: UUID = Field(default_factory=uuid4)
    provider: Literal["blender"] = "blender"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    request: GenerateEnvironment
    status: Literal["starting", "generating", "processing", "ready", "failed", "cancelled"] = (
        "starting"
    )
    message: str = "Preparing isolated Blender authoring."
    variants: tuple[EnvironmentVariant, ...] = ()
    versions: dict[str, str] = Field(default_factory=dict)

    @property
    def active(self):
        return self.status in ("starting", "generating", "processing")
