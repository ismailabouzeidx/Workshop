"""Execution bookkeeping around library trajectories on the physics owner."""

from .actions import ActionExecution, ActionRejected, CancelAction, MoveJoints
from .motion import JointMotion


class ActionRunner:
    def __init__(self):
        self.record: ActionExecution | None = None
        self.motion: JointMotion | None = None

    @property
    def active(self):
        return self.record is not None and self.record.active

    def start(self, request: MoveJoints, snapshot, states, step):
        if self.active:
            raise ActionRejected("Cancel the current robot movement before starting another.")
        if (
            str(request.scene_id) != snapshot.scene.id
            or request.scene_version != snapshot.scene.version
            or request.episode != snapshot.episode
        ):
            raise ActionRejected("Scene or episode changed. Refresh before commanding the robot.")
        if request.expected_step is not None and request.expected_step != step:
            raise ActionRejected("The scene moved after planning. Observe it again.")
        definition = next(
            (entity for entity in snapshot.scene.entities if entity.id == request.entity_id), None
        )
        if definition is None or definition.shape != "robot":
            raise ActionRejected("Select an existing robot to control.")
        if definition.controller not in ("home_hold", "source_position"):
            raise ActionRejected("This robot does not support joint position control.")
        state = next(entity for entity in states if entity.id == request.entity_id)
        try:
            motion = JointMotion(request, definition, state)
        except ValueError as error:
            raise ActionRejected(str(error)) from error
        record = ActionExecution(
            request=request, started_step=step, trajectory_duration=motion.trajectory.duration
        )
        self.motion, self.record = motion, record

    def before_step(self, engine, step, dt):
        if self.active:
            positions, velocities = self.motion.sample((step - self.record.started_step) * dt)
            engine.set_joint_targets(
                self.record.request.entity_id, self.motion.names, positions, velocities
            )
            if self.record.status == "queued":
                self.record = self.record.model_copy(update={"status": "running"})

    def after_step(self, engine, step, dt):
        if not self.active:
            return
        elapsed = (step - self.record.started_step) * dt
        # Observe convergence at 30 Hz of simulation time, and at the deadline.
        # Reference targets and the library controller still run every physics tick.
        observation_period = max(1, round(1 / (30 * dt)))
        due = (step - self.record.started_step) % observation_period == 0
        if elapsed >= self.record.trajectory_duration and (
            due or elapsed >= self.record.request.timeout
        ):
            state = next(
                entity for entity in engine.snapshot() if entity.id == self.record.request.entity_id
            )
            if self.motion.reached(state):
                self.finish("succeeded", step)
                return
        if elapsed >= self.record.request.timeout:
            self._hold(engine, step, dt)
            self.finish(
                "failed", step, "Target was not reached before the simulation-time timeout."
            )

    def cancel(self, request: CancelAction, engine, step, dt):
        if not self.active or request.action_id != self.record.id:
            raise ActionRejected("That movement is no longer active.")
        self._hold(engine, step, dt)
        self.finish("cancelled", step, "Cancelled; holding the last commanded joint positions.")

    def _hold(self, engine, step, dt):
        positions, _ = self.motion.sample((step - self.record.started_step) * dt)
        engine.set_joint_targets(
            self.record.request.entity_id, self.motion.names, positions, (0.0,) * len(positions)
        )

    def finish(self, status, step, message=None):
        if self.active:
            self.record = self.record.model_copy(
                update={"status": status, "finished_step": step, "message": message}
            )
            self.motion = None
