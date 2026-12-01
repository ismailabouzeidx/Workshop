"""A bounded reference trajectory delegated to Ruckig, never a physics world."""

from ruckig import InputParameter, Result, Ruckig, Synchronization, Trajectory

from .actions import MoveJoints
from .robots import robot_asset
from .scene import EntityDefinition, EntityState

# Conservative reference limits for the first Go2 control mode, not motor ratings.
MAX_VELOCITY = 0.5  # rad/s
MAX_ACCELERATION = 2.0  # rad/s²
MAX_JERK = 10.0  # rad/s³
# A joint within tolerance counts as arrived once slower than this, in joint units per second.
REST_SPEED = 0.1


class JointMotion:
    def __init__(self, request: MoveJoints, definition: EntityDefinition, state: EntityState):
        self.request = request
        asset = robot_asset(definition.asset_id)
        self.names = tuple(joint.name for joint in asset.home_joints)
        limits = {joint.name: joint for joint in asset.joint_limits}
        for target in request.targets:
            limit = limits.get(target.name)
            if limit is None:
                raise ValueError(f"Unknown joint: {target.name}")
            if not limit.lower <= target.position <= limit.upper:
                raise ValueError(f"{target.name} target is outside its joint limits.")

        current = {joint.name: joint.position for joint in state.targets}
        if set(current) != set(self.names):
            raise ValueError("Robot position targets are unavailable. Prepare the simulation.")
        desired = {**current, **{target.name: target.position for target in request.targets}}
        inputs = InputParameter(len(self.names))
        inputs.current_position = [current[name] for name in self.names]
        inputs.target_position = [desired[name] for name in self.names]
        inputs.max_velocity = [MAX_VELOCITY] * len(self.names)
        inputs.max_acceleration = [MAX_ACCELERATION] * len(self.names)
        inputs.max_jerk = [MAX_JERK] * len(self.names)
        if request.straight_path:
            inputs.synchronization = Synchronization.Phase
            # Ruckig can fall back to time synchronization. Scale every moving
            # axis's limits to its travel so even stretched profiles stay collinear.
            distances = [abs(desired[name] - current[name]) for name in self.names]
            longest = max(distances)
            ratios = [d / longest if d else 1.0 for d in distances]
            inputs.max_velocity = [MAX_VELOCITY * r for r in ratios]
            inputs.max_acceleration = [MAX_ACCELERATION * r for r in ratios]
            inputs.max_jerk = [MAX_JERK * r for r in ratios]
        inputs.minimum_duration = request.minimum_duration
        self.trajectory = Trajectory(len(self.names))
        generator = Ruckig(len(self.names))
        try:
            generator.validate_input(inputs, True, True)
            result = generator.calculate(inputs, self.trajectory)
        except Exception as error:
            raise ValueError(f"Cannot generate joint movement: {error}") from error
        if result not in (Result.Working, Result.Finished):
            raise ValueError(f"Cannot generate joint movement: {result}")
        if self.trajectory.duration >= request.timeout:
            raise ValueError("Movement needs more time than its timeout allows.")
        for name, bound in zip(self.names, self.trajectory.position_extrema, strict=True):
            if bound.min < limits[name].lower - 1e-8 or bound.max > limits[name].upper + 1e-8:
                raise ValueError(f"{name} trajectory exceeds its joint limits.")

    def sample(self, seconds: float):
        positions, velocities, _ = self.trajectory.at_time(min(seconds, self.trajectory.duration))
        return tuple(positions), tuple(velocities)

    def reached(self, state: EntityState) -> bool:
        actual = {joint.name: joint for joint in state.joints}
        return all(
            abs(actual[target.name].position - target.position) <= self.request.tolerance
            and abs(actual[target.name].velocity) <= REST_SPEED
            for target in self.request.targets
        )
