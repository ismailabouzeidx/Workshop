"""Scene definitions and the wire format consumed by the viewport.

Positions use meters and Z-up. Quaternions use MuJoCo's (w, x, y, z) order.
The native viewport uses the same coordinate frame directly.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict

Vector3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]
Status = Literal["paused", "initializing", "running", "error"]


class Entity(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    shape: Literal["box", "sphere", "plane"]
    size: Vector3  # Full dimensions for boxes; radius in size[0] for spheres.
    position: Vector3
    quaternion: Quaternion = (1, 0, 0, 0)
    color: str
    mass: float = 0
    velocity: Vector3 = (0, 0, 0)


class Snapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    revision: int = 0
    status: Status = "paused"
    time: float = 0
    steps: int = 0
    timestep: float = 1 / 240
    backend: str = "mjlab"
    device: str
    error: str | None = None
    entities: tuple[Entity, ...]


def drop_scene() -> tuple[Entity, ...]:
    return (
        Entity(
            id="ground",
            name="Ground",
            shape="plane",
            size=(20, 20, 0),
            position=(0, 0, 0),
            color="#444444",
        ),
        Entity(
            id="cube",
            name="Drop cube",
            shape="box",
            size=(0.6, 0.6, 0.6),
            position=(-0.65, 0, 2.4),
            quaternion=(0.981, 0.13, 0.08, 0.12),
            color="#aaaaaa",
            mass=1,
        ),
        Entity(
            id="sphere",
            name="Sphere",
            shape="sphere",
            size=(0.28, 0.28, 0.28),
            position=(0.65, 0.1, 1.7),
            color="#999999",
            mass=0.5,
        ),
    )
