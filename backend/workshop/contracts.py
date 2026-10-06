"""Simulator contracts shared by clients, the session, and the physics adapter."""

from collections.abc import Callable
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from .actions import CancelAction, MoveJoints
from .scene import EntityState, SceneDefinition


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


class RemoveRobot(SceneOperation):
    entity_id: str


Operation = Command | SpawnRobot | RemoveRobot | MoveJoints | CancelAction


class PhysicsEngine(Protocol):
    """Called only by the simulation owner thread.

    Controllers apply actuator commands inside this adapter. Clients only
    submit operations and read state; they never touch physics tensors.
    """

    def warmup(self) -> None:
        """Exercise playback and restore starting state before publishing readiness."""
        ...

    def step(self) -> None: ...

    def reset(self) -> None: ...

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

    def close(self) -> None: ...


EngineFactory = Callable[[SceneDefinition, str, float], PhysicsEngine]
