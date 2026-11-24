"""Versioned project files containing saved scenes, independent of the desktop."""

import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .scene import MAX_MOVING_ENTITIES, MAX_SCENE_ENTITIES, SceneDefinition, drop_scene

PROJECT_FILENAME = "project.workshop"
# Version 2 adds content-addressed render assets; version 1 files open unchanged. A scene
# with groups of copies is saved as version 3, which builds before them refuse to open
# rather than show each group as one model.
SCHEMA_VERSION = 2
GROUPS_SCHEMA_VERSION = 3
# Memory is bounded by the texels; the count only keeps a scene's textures sensible, far
# below MuJoCo's own limit of 1000. A cluttered room brings two per downloaded model (its
# color and its occlusion-roughness-metal image). MuJoCo keeps each decoded (3-4 bytes a
# texel) and Filament on the GPU with its mipmaps (about 5.3 bytes), so 96 million texels
# take some 400 MB of memory and 500 MB of the GPU's beside training; robot cameras
# (mujoco_warp keeps float RGBA) see textures only up to terrain.WARP_TEXELS.
MAX_TEXTURES = 256
MAX_TEXELS = 96 * 1024 * 1024
MAX_PROJECT_BYTES = 32 * 1024 * 1024
# The shapes (geoms) a scene may compile to, estimated from its entities (geom_count).
# mujoco_warp keeps a table of every pair of geoms (io.put_model) and each edit builds the
# new world beside the old, so memory grows with the square of this, not with triangles.
# Measured (scripts/measure_density.py): a park of 2,365 objects in 4,724 geoms rebuilt in
# 2.3 s with old and new worlds at 3.6 GB, its 1,024-env training at 20,800 steps/s.
MAX_SCENE_GEOMS = 5000
ROBOT_GEOMS = 150
Template = Literal["playground", "empty", "go2_check"]


class ProjectDocument(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    format: Literal["workshop-project"]
    schema_version: Literal[1, 2, 3]
    id: UUID = Field(default_factory=uuid4)
    name: str = Field(min_length=1, max_length=80)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    scene: SceneDefinition

    @field_validator("scene")
    @classmethod
    def supported_scene(cls, scene: SceneDefinition) -> SceneDefinition:
        if scene.version < 0 or not scene.entities:
            raise ValueError("The project needs a scene with entities and a valid version.")
        if len(scene.entities) > MAX_SCENE_ENTITIES:
            raise ValueError(
                f"A scene holds {MAX_SCENE_ENTITIES} entities; this would make "
                f"{len(scene.entities)}. Place copies of one model as one group (arrange_model; "
                "members= picks fewer of a set's members), or remove some."
            )
        moving = sum(bool(entity.mass) for entity in scene.entities)
        if moving > MAX_MOVING_ENTITIES:
            raise ValueError(
                f"A scene holds {MAX_MOVING_ENTITIES} movable objects and robots; this would "
                f"make {moving}. Make the ones nothing needs to push static."
            )
        ids = [entity.id for entity in scene.entities]
        if len(ids) != len(set(ids)):
            raise ValueError("Scene entity IDs must be unique.")
        robots = [entity for entity in scene.entities if entity.shape == "robot"]
        if len(robots) > 4:
            raise ValueError("This editor supports up to four robots per scene.")
        for entity in scene.entities:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", entity.id):
                raise ValueError("Invalid scene entity ID.")
            values = (*entity.size, *entity.position, *entity.quaternion, entity.mass)
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Scene transforms and masses must be finite.")
            if sum(value * value for value in entity.quaternion) < 1e-12:
                raise ValueError("Scene rotations need a nonzero quaternion.")
            if not re.fullmatch(r"#[0-9a-fA-F]{6}", entity.color):
                raise ValueError("Entity colors must be six-digit hex colors.")
            if entity.copies:
                if (
                    entity.shape != "mesh"
                    or entity.mass
                    or entity.mesh is None
                    or entity.mesh.heightfield is not None
                ):
                    raise ValueError("Only static models stand as a group of copies.")
                numbers = [copy.number for copy in entity.copies]
                if len(numbers) != len(set(numbers)):
                    raise ValueError("A group's copies need distinct numbers.")
            if entity.shape == "plane":
                if min(entity.size[:2]) <= 0:
                    raise ValueError("Ground planes need positive dimensions.")
                if entity.mass or entity.position != (0, 0, 0) or entity.quaternion != (1, 0, 0, 0):
                    raise ValueError("Ground planes must be static and at the world origin.")
            elif entity.mass < 0 or min(entity.size) <= 0:
                raise ValueError("Objects need positive dimensions and nonnegative mass.")
            if entity.shape != "robot":
                if entity.id.startswith(("go2_", "go1_", "robot_")):
                    raise ValueError("Robot entity IDs are reserved for robot instances.")
                if entity.asset_id or entity.initial_joints or entity.controller != "passive":
                    raise ValueError("Primitive entities cannot reference robot assets or joints.")
                if entity.shape == "mesh":
                    if entity.mesh is None:
                        raise ValueError("Mesh entities need their mesh geometry.")
                    # A movable one (workshop_mass in Blender) collides with its own
                    # convex shapes; sculpted ground stays where it is.
                    if entity.mass and (
                        not entity.mesh.colliders or entity.mesh.heightfield is not None
                    ):
                        raise ValueError(
                            "Movable mesh entities need convex colliders and no heightfield."
                        )
                    from .meshes import validate_geometry

                    validate_geometry(entity.mesh)
                elif entity.mesh is not None and (
                    entity.shape not in ("plane", "box") or entity.mesh.colliders
                ):
                    # The ground and boxes may wear a surface (set_surface); they collide
                    # as their primitive.
                    raise ValueError("Only mesh entities can carry mesh geometry.")
                continue
            from .robots import robot_asset, robot_spec

            if entity.mesh is not None:
                raise ValueError("Robot meshes come from their catalog asset.")

            match = re.fullmatch(r"(?:go[12]|robot)_([1-9][0-9]*)", entity.id)
            if not match or int(match[1]) >= scene.next_robot:
                raise ValueError("Robot IDs must precede the scene's next robot ID.")
            asset = robot_asset(entity.asset_id)
            if entity.controller != asset.controller:
                raise ValueError("Robot controller must match its catalog profile.")
            # Sizes come from the compiled model's bounds, which move in the last digits
            # between MuJoCo versions (3.8 to 4.0), so saved scenes compare closely.
            if not math.isclose(entity.mass, asset.mass) or not all(
                math.isclose(saved, catalog, rel_tol=1e-6)
                for saved, catalog in zip(entity.size, asset.size, strict=True)
            ):
                raise ValueError("Robot physical metadata must match its catalog asset.")
            model = robot_spec(entity.asset_id).compile()
            names = [joint.name for joint in entity.initial_joints]
            if len(names) != len(set(names)) or set(names) != {j.name for j in asset.home_joints}:
                raise ValueError("The robot's saved joints must match its catalog asset.")
            for joint in entity.initial_joints:
                index = model.joint(joint.name).id
                low, high = model.jnt_range[index]
                if not math.isfinite(joint.position) or (
                    model.jnt_limited[index] and not low <= joint.position <= high
                ):
                    raise ValueError(f"Saved joint target outside limits: {joint.name}.")
                if joint.velocity != 0:
                    raise ValueError("Saved starting joint velocities must be zero.")
        shapes = geom_count(scene)
        if shapes > MAX_SCENE_GEOMS:
            raise ValueError(
                f"The scene would hold about {shapes:,} shapes; a scene supports "
                f"{MAX_SCENE_GEOMS:,}. Use fewer copies, or models with fewer surfaces and "
                "collision shapes."
            )
        textures = scene_textures(scene)
        if (
            len(textures) > MAX_TEXTURES
            or sum(t.width * t.height for t in textures.values()) > MAX_TEXELS
        ):
            raise ValueError(
                f"A scene supports at most {MAX_TEXTURES} textures and "
                f"{MAX_TEXELS // (1024 * 1024)} million texels (a 1024 x 1024 image is one); "
                "remove models or use fewer distinct ones."
            )
        camera_ids = [camera.id for camera in scene.cameras]
        if len(set(camera_ids)) != len(camera_ids) or set(camera_ids) & set(ids):
            raise ValueError("Camera IDs must be unique and separate from entity IDs.")
        for camera in scene.cameras:
            if camera.entity_id:
                entity = next((e for e in robots if e.id == camera.entity_id), None)
                if entity is None or camera.body not in robot_asset(entity.asset_id).body_names:
                    raise ValueError("Camera must reference an existing robot body.")
        return scene


def geom_count(scene: SceneDefinition) -> int:
    """About how many geoms the scene compiles to: each object's render surfaces (or its
    proxy) and collision shapes, every copy of a group, ROBOT_GEOMS a robot."""
    total = 0
    for entity in scene.entities:
        if entity.shape == "robot":
            total += ROBOT_GEOMS
            continue
        shapes = 1
        if entity.mesh is not None:
            shapes = max(len(entity.mesh.surfaces), 1) + len(entity.mesh.colliders)
        total += shapes * max(len(entity.copies), 1)
    return total


def scene_textures(scene: SceneDefinition):
    """Every distinct texture the scene's surfaces draw, by hash."""
    return {
        ref.sha256: ref
        for entity in scene.entities
        if entity.mesh
        for surface in entity.mesh.surfaces
        for ref in (surface.texture, surface.orm)
        if ref is not None
    }


@dataclass(frozen=True)
class Project:
    file: Path
    document: ProjectDocument

    @property
    def name(self) -> str:
        return self.document.name

    def assets(self):
        from .assets import AssetStore

        return AssetStore(self.file.parent / "assets")


def create_project(parent: Path, name: str, template: Template = "playground") -> Project:
    name = name.strip()
    if (
        not name
        or len(name) > 80
        or name in (".", "..")
        or re.search(r'[\x00-\x1f/\\<>:"|?*]', name)
    ):
        raise ValueError("Use a project name of 1–80 characters without path separators.")
    if name.endswith((".", " ")):
        raise ValueError("Project names cannot end with a dot or space.")
    scene = drop_scene()
    if template == "go2_check":
        from .robots import robot_definition

        scene = scene.model_copy(
            update={
                "entities": (
                    scene.entities[0],
                    robot_definition("unitree_go2", "go2_1", (0, 0, 0.55)),
                ),
                "next_robot": 2,
            }
        )
    elif template == "empty":
        scene = scene.model_copy(update={"entities": scene.entities[:1]})
    elif template != "playground":
        raise ValueError("Unknown project template.")
    document = ProjectDocument(
        format="workshop-project", schema_version=SCHEMA_VERSION, name=name, scene=scene
    )
    parent = parent.expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / name
    folder.mkdir()  # Never replace an existing folder or project.
    project = Project(folder / PROJECT_FILENAME, document)
    try:
        _write(project)
    except OSError:
        folder.rmdir()
        raise
    return project


def open_project(path: Path) -> Project:
    path = path.expanduser().resolve()
    if path.is_dir():
        path = path / PROJECT_FILENAME
    if path.suffix != ".workshop":
        raise ValueError("Choose a .workshop project file or its containing folder.")
    with path.open("rb") as stream:
        contents = stream.read(MAX_PROJECT_BYTES + 1)
    if len(contents) > MAX_PROJECT_BYTES:
        raise ValueError("The project file exceeds the supported size of 32 MiB.")
    document = ProjectDocument.model_validate_json(contents)
    return Project(path, document)


def save_project(project: Project, scene: SceneDefinition) -> Project:
    grouped = any(entity.copies for entity in scene.entities)
    version = GROUPS_SCHEMA_VERSION if grouped else SCHEMA_VERSION
    document = ProjectDocument.model_validate(
        {**project.document.model_dump(), "scene": scene, "schema_version": version}
    )
    saved = Project(project.file, document)
    _write(saved)
    return saved


def _write(project: Project) -> None:
    temporary = None
    try:
        # Compact: geometry fills large projects, and indenting every number in it would
        # take four times the room against the limit.
        contents = project.document.model_dump_json() + "\n"
        if len(contents.encode()) > MAX_PROJECT_BYTES:
            raise ValueError("The project exceeds the supported geometry size of 32 MiB.")
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=project.file.parent,
            prefix=".project-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, project.file)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
