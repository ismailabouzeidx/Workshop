"""Scene definitions and immutable physics observations, in meters and Z-up."""

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .actions import ActionExecution

Vector3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]
Status = Literal["paused", "initializing", "running", "error"]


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


class EntityDefinition(BaseModel):
    """An asset/primitive and its saved starting configuration; never live state."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    shape: Literal["box", "sphere", "plane", "robot"]
    size: Vector3  # Full box dimensions; sphere radius in size[0].
    position: Vector3
    quaternion: Quaternion = (1, 0, 0, 0)
    color: str
    mass: float = 0
    asset_id: str | None = None
    initial_joints: tuple[JointPose, ...] = ()
    controller: Literal["passive", "home_hold"] = "passive"


class EntityState(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    position: Vector3
    quaternion: Quaternion = (1, 0, 0, 0)
    velocity: Vector3 = (0, 0, 0)
    joints: tuple[JointPose, ...] = ()
    targets: tuple[JointPose, ...] = ()
    bodies: tuple[BodyPose, ...] = ()


class SceneDefinition(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: str(uuid4()))
    version: int = 0
    next_robot: int = Field(default=1, ge=1)
    entities: tuple[EntityDefinition, ...]

    def initial_states(self) -> tuple[EntityState, ...]:
        return tuple(
            EntityState(
                id=entity.id,
                position=entity.position,
                quaternion=entity.quaternion,
                joints=entity.initial_joints,
                targets=entity.initial_joints if entity.controller == "home_hold" else (),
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
    action: ActionExecution | None = None
    scene: SceneDefinition
    entities: tuple[EntityState, ...]


def drop_scene() -> SceneDefinition:
    return SceneDefinition(
        entities=(
            EntityDefinition(
                id="ground",
                name="Ground",
                shape="plane",
                size=(20, 20, 0),
                position=(0, 0, 0),
                color="#444444",
            ),
            EntityDefinition(
                id="cube",
                name="Drop cube",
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
                shape="sphere",
                size=(0.28, 0.28, 0.28),
                position=(0.65, 0.1, 1.7),
                color="#999999",
                mass=0.5,
            ),
        ),
    )
