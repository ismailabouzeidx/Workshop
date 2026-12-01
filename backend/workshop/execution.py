"""Execution bookkeeping around library trajectories on the physics owner."""

import json
from datetime import UTC, datetime
from pathlib import Path

from .actions import ActionExecution, ActionRejected, CancelAction, MoveJoints
from .motion import REST_SPEED, JointMotion

# After its planned path a movement ends once its joints have settled, so its result reports
# where they stay rather than where they passed: every requested joint moved less than
# SETTLE_CHANGE over the last SETTLE_WINDOW (under 1 mrad/s, a hundredth of the speed at which
# a joint counts as arrived). A loaded joint can still creep toward its equilibrium at a few
# mrad/s, so an instantaneous speed is not enough. Settled inside the tolerance succeeds.
# Settled outside it, and too slow at the measured pace to reach it before the timeout, fails
# at once ("settled outside"): under a steady load a position controller settles at an
# equilibrium short of its target, and waiting cannot help. A movement that never settles ends
# at its timeout, as before.
SETTLE_WINDOW = 0.5  # seconds of simulation time over which progress is measured
SETTLE_CHANGE = 0.0005  # joint units
# Joints listed by name in a result before the rest are counted.
LISTED_JOINTS = 6


class ActionRunner:
    def __init__(self, log: Path | None = None):
        self.record: ActionExecution | None = None
        self.motion: JointMotion | None = None
        # Every finished movement, from any client (Joint Control, an agent, MCP, the scripted
        # check), is appended here as one JSON line with its wall-clock times.
        self.log = log
        self._accepted_at: datetime | None = None
        # (elapsed seconds, error per target) observed since the planned path ended.
        self._progress: list[tuple[float, dict[str, float]]] = []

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
        self._progress = []
        self._accepted_at = datetime.now(UTC)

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
        request = self.record.request
        elapsed = (step - self.record.started_step) * dt
        # Observe convergence at 30 Hz of simulation time, and at the deadline.
        # Reference targets and the library controller still run every physics tick.
        observation_period = max(1, round(1 / (30 * dt)))
        due = (step - self.record.started_step) % observation_period == 0
        deadline = elapsed >= request.timeout
        # A trajectory always ends before its timeout (JointMotion validates it).
        if elapsed < self.record.trajectory_duration or not (due or deadline):
            return
        state = next(entity for entity in engine.snapshot() if entity.id == request.entity_id)
        errors, earlier = self._observe(state, elapsed)
        settled = self._settled(errors, earlier)
        if self.motion.reached(state) and (settled or deadline):
            where = "Settled within" if settled else "Within, at the timeout,"
            self.finish("succeeded", step, f"{where} {request.tolerance:g}: {self._joints(state)}")
        elif deadline:
            self._hold(engine, step, dt)
            self.finish(
                "failed",
                step,
                "Target was not reached before the simulation-time timeout. "
                f"Outside {request.tolerance:g}: {self._joints(state, missed=True)}",
            )
        elif settled and self._short(errors, earlier, elapsed):
            self._hold(engine, step, dt)
            self.finish(
                "failed",
                step,
                f"Settled outside {request.tolerance:g} of the target, too slow to reach it "
                f"before the timeout. {self._joints(state, missed=True)}",
            )

    def _observe(self, state, elapsed):
        """This observation's error per target, and the latest one at least a window older."""
        actual = {joint.name: joint for joint in state.joints}
        errors = {
            target.name: abs(actual[target.name].position - target.position)
            for target in self.record.request.targets
        }
        self._progress.append((elapsed, errors))
        earlier = [sample for sample in self._progress if elapsed - sample[0] >= SETTLE_WINDOW]
        if not earlier:
            return errors, None
        self._progress = [sample for sample in self._progress if sample[0] >= earlier[-1][0]]
        return errors, earlier[-1]

    def _settled(self, errors, earlier) -> bool:
        return earlier is not None and all(
            abs(earlier[1][name] - error) <= SETTLE_CHANGE for name, error in errors.items()
        )

    def _short(self, errors, earlier, elapsed) -> bool:
        """Whether a joint outside tolerance cannot reach it before the timeout, even at the
        pace it kept over the last window."""
        if earlier is None:
            return False
        request = self.record.request
        since, before = earlier
        remaining = request.timeout - elapsed
        unmet = [name for name, error in errors.items() if error > request.tolerance]
        return bool(unmet) and all(
            errors[name] - request.tolerance
            > max(before[name] - errors[name], 0.0) / (elapsed - since) * remaining
            for name in unmet
        )

    def _joints(self, state, *, missed=False) -> str:
        """Each requested joint's measured position, target and error; with `missed`, only
        those that did not reach their target."""
        request = self.record.request
        actual = {joint.name: joint for joint in state.joints}
        parts = []
        for target in request.targets:
            joint = actual[target.name]
            error = abs(joint.position - target.position)
            if missed and error <= request.tolerance and abs(joint.velocity) <= REST_SPEED:
                continue
            parts.append(
                f"{target.name} at {joint.position:.4f} (target {target.position:.4f}, "
                f"error {error:.4f}, speed {abs(joint.velocity):.4f})"
            )
        listed = "; ".join(parts[:LISTED_JOINTS])
        more = len(parts) - LISTED_JOINTS
        return listed + (f"; and {more} more joints." if more > 0 else ".")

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
            self._write()

    def _write(self):
        if self.log is None:
            return
        entry = {
            "accepted_at": self._accepted_at.isoformat() if self._accepted_at else None,
            "finished_at": datetime.now(UTC).isoformat(),
            "action": self.record.model_dump(mode="json"),
        }
        try:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry) + "\n")
        except OSError:
            # A record is evidence, never a reason to stop physics.
            pass
