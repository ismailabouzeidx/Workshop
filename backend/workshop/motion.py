"""A bounded reference trajectory delegated to Ruckig, never a physics world."""

from functools import lru_cache

from ruckig import InputParameter, Result, Ruckig, Synchronization, Trajectory

from .actions import MoveJoints
from .robots import robot_asset, robot_spec
from .scene import EntityDefinition, EntityState

# Conservative reference limits for the first Go2 control mode, not motor ratings.
MAX_VELOCITY = 0.5  # rad/s
MAX_ACCELERATION = 2.0  # rad/s²
MAX_JERK = 10.0  # rad/s³
# A joint within tolerance counts as arrived once slower than this, in joint units per second.
REST_SPEED = 0.1


@lru_cache(maxsize=32)
def servo_ranges(asset_id: str) -> dict[str, tuple[float, float]]:
    """The control range of each joint's source position servo, by joint name. A servo clamps
    its setpoint to this range, so a reference beyond it would not act. Torque motors, such as
    the Go2's under mjlab's PD actuator, have no position range and are not listed."""
    import mujoco

    model = robot_spec(asset_id).compile()
    return {
        model.joint(int(model.actuator_trnid[i, 0])).name: (
            float(model.actuator_ctrlrange[i, 0]),
            float(model.actuator_ctrlrange[i, 1]),
        )
        for i in range(model.nu)
        if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
        and model.actuator_biastype[i] == mujoco.mjtBias.mjBIAS_AFFINE
        and model.actuator_ctrllimited[i]
    }


class JointMotion:
    def __init__(self, request: MoveJoints, definition: EntityDefinition, state: EntityState):
        self.request = request
        self.asset_id = definition.asset_id
        asset = robot_asset(definition.asset_id)
        self.names = tuple(joint.name for joint in asset.home_joints)
        limits = {joint.name: joint for joint in asset.joint_limits}
        for target in request.targets:
            limit = limits.get(target.name)
            if limit is None:
                raise ValueError(f"Unknown joint: {target.name}")
            if not limit.lower <= target.position <= limit.upper:
                raise ValueError(f"{target.name} target is outside its joint limits.")
        self.limits = {target.name: limits[target.name] for target in request.targets}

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
        # The reference follows the planned path, then any load corrections (execution.py),
        # each from where the one before it came to rest: (start in seconds, path).
        self._paths = [(0.0, self.trajectory)]
        # Where the reference rests once its last path ends, by joint name.
        self.setpoints = desired

    def range(self, name: str) -> tuple[float, float]:
        """Where a requested joint's reference may go: its joint limits, narrowed to the
        control range of its position servo when it has one."""
        lower, upper = self.limits[name].lower, self.limits[name].upper
        servo = servo_ranges(self.asset_id).get(name)
        return (max(lower, servo[0]), min(upper, servo[1])) if servo else (lower, upper)

    def path(self, setpoints: dict[str, float]) -> Trajectory:
        """A bounded Ruckig path for the reference from where it rests to `setpoints`, by joint
        name, within the same velocity, acceleration and jerk limits; other joints hold."""
        goal = {**self.setpoints, **setpoints}
        inputs = InputParameter(len(self.names))
        inputs.current_position = [self.setpoints[name] for name in self.names]
        inputs.target_position = [goal[name] for name in self.names]
        inputs.max_velocity = [MAX_VELOCITY] * len(self.names)
        inputs.max_acceleration = [MAX_ACCELERATION] * len(self.names)
        inputs.max_jerk = [MAX_JERK] * len(self.names)
        trajectory = Trajectory(len(self.names))
        try:
            result = Ruckig(len(self.names)).calculate(inputs, trajectory)
        except Exception as error:
            raise ValueError(f"Cannot generate joint movement: {error}") from error
        if result not in (Result.Working, Result.Finished):
            raise ValueError(f"Cannot generate joint movement: {result}")
        return trajectory

    def follow(self, trajectory: Trajectory, start: float) -> None:
        """Continue the reference along `trajectory` from `start` seconds into the movement."""
        self._paths.append((start, trajectory))
        final, _, _ = trajectory.at_time(trajectory.duration)
        self.setpoints = dict(zip(self.names, final, strict=True))

    def sample(self, seconds: float):
        start, trajectory = next(
            (path for path in reversed(self._paths) if path[0] <= seconds), self._paths[0]
        )
        positions, velocities, _ = trajectory.at_time(
            min(max(seconds - start, 0.0), trajectory.duration)
        )
        return tuple(positions), tuple(velocities)

    def reached(self, state: EntityState) -> bool:
        actual = {joint.name: joint for joint in state.joints}
        return all(
            abs(actual[target.name].position - target.position) <= self.request.tolerance
            and abs(actual[target.name].velocity) <= REST_SPEED
            for target in self.request.targets
        )
