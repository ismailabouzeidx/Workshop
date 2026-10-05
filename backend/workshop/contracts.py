"""Simulator contracts shared by clients, the session, and the physics adapter."""

from collections.abc import Callable
from enum import StrEnum
from typing import Protocol

from .scene import EntityState, SceneDefinition


class Command(StrEnum):
    PLAY = "play"
    PAUSE = "pause"
    RESET = "reset"
    STEP = "step"


class PhysicsEngine(Protocol):
    """Called only by the simulation owner thread.

    This is the current passive-physics contract. Robot control and observations
    will extend it when an articulated robot and controller are implemented.
    """

    def step(self) -> None: ...

    def reset(self) -> None: ...

    def snapshot(self) -> tuple[EntityState, ...]: ...

    def contacts(self) -> int: ...

    def close(self) -> None: ...


EngineFactory = Callable[[SceneDefinition, str, float], PhysicsEngine]
