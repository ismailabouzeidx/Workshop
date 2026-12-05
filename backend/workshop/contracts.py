"""Simulator contracts shared by clients, the session, and the physics adapter."""

from collections.abc import Callable
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from .actions import CancelAction, MoveJoints
from .collection.models import CollectionStatus, ExportDataset, StartRecording, StopRecording
from .scene import (
    MAX_ENVIRONMENT_ENTITIES,
    MAX_SCENE_ENTITIES,
    CameraDefinition,
    EntityDefinition,
    EntityState,
    EnvironmentSource,
    Quaternion,
    SceneDefinition,
    SceneLook,
    TerrainDefinition,
    Vector3,
)
from .walking import Go2Walker, StopWalk, WalkGo2


class Command(StrEnum):
    PREPARE = "prepare"
    PLAY = "play"
    PAUSE = "pause"
    RESET = "reset"
    STEP = "step"


class SceneOperation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    scene_version: int = Field(ge=0)


class SpawnRobot(SceneOperation):
    asset_id: str
    position: Vector3 | None = None


class RemoveRobot(SceneOperation):
    entity_id: str


class CreateEnvironment(SceneOperation):
    terrain: TerrainDefinition


class AddObject(SceneOperation):
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    shape: str = Field(pattern=r"^(box|sphere)$")
    size: Vector3
    position: Vector3
    quaternion: Quaternion = (1, 0, 0, 0)
    mass: float = Field(default=0, ge=0, le=1000, allow_inf_nan=False)
    color: str = Field(default="#8a9bac", pattern=r"^#[0-9a-fA-F]{6}$")
    label: str | None = Field(
        default=None,
        max_length=60,
        description="What it stands for ('hurdle', 'step'), the class camera segmentation "
        "names its pixels with; its shape if unset.",
    )


class UpdateObject(SceneOperation):
    entity_id: str
    position: Vector3
    quaternion: Quaternion = (1, 0, 0, 0)


class RemoveObject(SceneOperation):
    entity_id: str


class AddCamera(SceneOperation):
    camera: CameraDefinition


class RemoveCamera(SceneOperation):
    camera_id: str


class LoadEnvironment(SceneOperation):
    source: EnvironmentSource
    entities: tuple[EntityDefinition, ...] = Field(
        min_length=1, max_length=MAX_ENVIRONMENT_ENTITIES
    )


class ComposeWorld(SceneOperation):
    """The world tools' edits in one transaction: entities to add, entities to put in place
    of existing ones with the same id, entity ids to remove, and the look (lights, sky,
    atmosphere) to set. Robots and the ground plane are added and removed only by their own
    tools; the ground may be replaced to wear a surface."""

    add: tuple[EntityDefinition, ...] = Field(default=(), max_length=MAX_SCENE_ENTITIES)
    replace: tuple[EntityDefinition, ...] = Field(default=(), max_length=MAX_ENVIRONMENT_ENTITIES)
    remove: tuple[str, ...] = Field(default=(), max_length=MAX_ENVIRONMENT_ENTITIES)
    look: SceneLook | None = None


class CaptureCamera(SceneOperation):
    camera_id: str


class CameraFrame(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    camera_id: str
    scene_id: str
    scene_version: int
    episode: int
    step: int
    time: float
    width: int
    height: int
    position: Vector3
    quaternion: Quaternion
    intrinsics: tuple[float, ...] = Field(min_length=9, max_length=9)
    rgb_png: bytes = Field(exclude=True)
    depth_npy: bytes | None = Field(default=None, exclude=True)
    # Each pixel's scene object as a 16-bit PNG, numbered as `objects` lists them (0 is
    # nothing: the sky).
    segmentation_png: bytes | None = Field(default=None, exclude=True)
    objects: tuple[dict, ...] | None = None
    appearance_complete: bool = True


SceneEdit = (
    SpawnRobot
    | RemoveRobot
    | CreateEnvironment
    | AddObject
    | UpdateObject
    | RemoveObject
    | AddCamera
    | RemoveCamera
    | LoadEnvironment
    | ComposeWorld
)
SCENE_EDITS = (
    SpawnRobot,
    RemoveRobot,
    CreateEnvironment,
    AddObject,
    UpdateObject,
    RemoveObject,
    AddCamera,
    RemoveCamera,
    LoadEnvironment,
    ComposeWorld,
)
COLLECTION_COMMANDS = (StartRecording, StopRecording, CollectionStatus, ExportDataset)
Operation = (
    Command
    | SceneEdit
    | CaptureCamera
    | MoveJoints
    | WalkGo2
    | StopWalk
    | CancelAction
    | StartRecording
    | StopRecording
    | CollectionStatus
    | ExportDataset
)


class PhysicsEngine(Protocol):
    """Called only by the simulation owner thread.

    Controllers apply actuator commands inside this adapter. Clients only
    submit operations and read state; they never touch physics tensors.
    """

    def warmup(self) -> None:
        """Exercise playback and restore starting state before publishing readiness."""
        ...

    def step(self, *, record_controls: str | None = None) -> list | None: ...

    def recording_state(self, entity_id: str) -> dict: ...

    def recording_channels(self, entity_id: str) -> dict: ...

    def read_camera(self, camera_id: str) -> dict: ...

    def reset(self) -> None: ...

    def start_walk(self, request: WalkGo2, step: int) -> Go2Walker: ...

    def start_joint_action(self, entity_id: str, joint_names: tuple[str, ...]) -> None: ...

    def set_joint_targets(
        self,
        entity_id: str,
        names: tuple[str, ...],
        positions: tuple[float, ...],
        velocities: tuple[float, ...],
    ) -> None: ...

    def snapshot(self) -> tuple[EntityState, ...]: ...

    def contacts(self) -> int: ...

    def capture_camera(self, camera_id: str) -> dict: ...

    def close(self) -> None: ...


EngineFactory = Callable[[SceneDefinition, str, float], PhysicsEngine]
