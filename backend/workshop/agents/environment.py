"""Environment port and a thin adapter to the editor's existing session."""

from concurrent.futures import Future
from typing import TYPE_CHECKING, Protocol

from ..contracts import Operation
from ..scene import Snapshot
from .models import JointCapability, RobotCapabilities

if TYPE_CHECKING:
    from ..session import SimulationSession


class Environment(Protocol):
    """Meters, Z-up, wxyz quaternions, named joints in radians; one world clock.

    The future acknowledges acceptance. Action completion lives in observations.
    Implementations must preserve scene/episode identities and cancellation IDs.
    No renderer, SDK objects, tensors, or simulator imports cross this port.
    """

    def observe(self) -> Snapshot: ...

    def capabilities(self, entity_id: str) -> RobotCapabilities: ...

    def submit(self, operation: Operation) -> Future[Snapshot]: ...


class SessionEnvironment:
    def __init__(self, session: "SimulationSession"):
        self.session = session

    def observe(self) -> Snapshot:
        return self.session.snapshot()

    def submit(self, operation: Operation) -> Future[Snapshot]:
        return self.session.submit(operation)

    def capabilities(self, entity_id: str) -> RobotCapabilities:
        # Asset metadata is backend-specific; the agent only gets portable limits.
        from ..robots import robot_asset

        entity = next((e for e in self.observe().scene.entities if e.id == entity_id), None)
        if entity is None or entity.shape != "robot":
            raise ValueError("Select a robot in this environment.")
        supported = entity.asset_id == "unitree_go2" and entity.controller == "home_hold"
        return RobotCapabilities(
            entity_id=entity_id,
            tools=("observe", "move_joints", "cancel_action") if supported else ("observe",),
            joints=tuple(
                JointCapability(name=j.name, lower=j.lower, upper=j.upper)
                for j in robot_asset(entity.asset_id).joint_limits
            ),
        )
