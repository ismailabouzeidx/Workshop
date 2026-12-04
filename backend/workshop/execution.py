"""Execution bookkeeping around library trajectories on the physics owner."""

import json
from datetime import UTC, datetime
from math import inf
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
# The equilibrium a loaded joint settles at lies short of its target by load / stiffness
# (Failure Matrix F16: 0.05 rad on the Go2's calf, 0.04 on the Go1's hip and thigh), for every
# client. So before failing, the movement corrects it, as integral action does at the setpoint:
# once the joints have settled, each requested joint outside its tolerance has its reference
# moved on to target + offset, where the offset adds up what each settle left (target -
# measured), and the joints settle again. Only settled joints are corrected: a joint still
# creeping is not under a steady load (the Go1's joints creep for over 10 s as their stance
# relaxes), and correcting by what it lacks then carried a Go1 hip 0.03 past its target as the
# creep went on. Only requested joints are offset. Corrections are bounded: at most
# MAX_CORRECTIONS; each must leave a joint less than STALL_SHARE of its error; an offset stays
# within MAX_OFFSET (twice the largest sag measured) and the reference within the joint's limits
# and servo range; and each must leave time to settle before the timeout. A joint held back by
# an obstacle therefore cannot push ever harder. When corrections stop, the movement fails as
# above and says what was tried. The reference then holds where the corrections left it.
MAX_CORRECTIONS = 3
MAX_OFFSET = 0.1  # joint units
STALL_SHARE = 0.5
# A correction smaller than this, in joint units, is no correction.
SMALLEST_CORRECTION = 1e-4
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
        # (elapsed seconds, error per target) observed since the reference last came to rest.
        self._progress: list[tuple[float, dict[str, float]]] = []
        self._reset_corrections(0.0)

    def _reset_corrections(self, moving_until):
        # Until when the reference moves: its planned path, then any correction's path.
        self._moving_until = moving_until
        self._corrections = 0
        # Each corrected joint's reference beyond its target, and its error before the last
        # correction.
        self._offsets: dict[str, float] = {}
        self._before: dict[str, float] = {}
        # Why no further correction may start, once that is known.
        self._stopped: str | None = None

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
        self._reset_corrections(motion.trajectory.duration)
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
        # The planned path always ends before its timeout (JointMotion validates it), and a
        # correction starts only with time for its path and a settle after it.
        if not deadline and (elapsed < self._moving_until or not due):
            return
        state = next(entity for entity in engine.snapshot() if entity.id == request.entity_id)
        errors, earlier = self._observe(state, elapsed)
        settled = self._settled(errors, earlier)
        if self.motion.reached(state) and (settled or deadline):
            where = "Settled within" if settled else "Within, at the timeout,"
            self.finish(
                "succeeded",
                step,
                f"{where} {request.tolerance:g}: {self._joints(state)}" + self._corrected(elapsed),
            )
        elif deadline:
            self._hold(engine, step, dt)
            self.finish(
                "failed",
                step,
                "Target was not reached before the simulation-time timeout. "
                f"Outside {request.tolerance:g}: {self._joints(state, missed=True)}"
                + self._corrected(elapsed),
            )
        elif settled and self._correct(state, elapsed, observation_period * dt):
            return
        elif settled and self._short(errors, earlier, elapsed):
            self._hold(engine, step, dt)
            self.finish(
                "failed",
                step,
                f"Settled outside {request.tolerance:g} of the target, too slow to reach it "
                f"before the timeout. {self._joints(state, missed=True)}"
                + self._corrected(elapsed),
            )

    def _correct(self, state, elapsed, period) -> bool:
        """Start a correction of the requested joints that settled outside their tolerance.
        False when none may start; the reason is kept for the result."""
        request = self.record.request
        actual = {joint.name: joint.position for joint in state.joints}
        targets = {target.name: target.position for target in request.targets}
        # What each joint outside its tolerance still lacks: target - measured.
        lacking = {
            name: target - actual[name]
            for name, target in targets.items()
            if abs(target - actual[name]) > request.tolerance
        }
        if self._stopped or not lacking:
            return False
        if self._corrections >= MAX_CORRECTIONS:
            return self._stop(f"{MAX_CORRECTIONS} corrections is the most allowed")
        if any(
            abs(lack) > STALL_SHARE * self._before.get(name, inf) for name, lack in lacking.items()
        ):
            return self._stop(
                "the last one did not bring the joint closer (blocked, or at its torque limit)"
            )
        setpoints, reason = {}, None
        for name, lack in lacking.items():
            wanted = self._offsets.get(name, 0.0) + lack
            offset = max(-MAX_OFFSET, min(MAX_OFFSET, wanted))
            lower, upper = self.motion.range(name)
            setpoint = max(lower, min(upper, targets[name] + offset))
            if abs(setpoint - self.motion.setpoints[name]) >= SMALLEST_CORRECTION:
                setpoints[name] = setpoint
            elif not lower <= targets[name] + offset <= upper:
                reason = f"the next would take {name} past its limit"
            else:
                reason = (
                    f"the next would take {name}'s held target over {MAX_OFFSET:g} from the target"
                )
        if not setpoints:
            return self._stop(reason)
        try:
            path = self.motion.path(setpoints)
        except ValueError as error:
            return self._stop(str(error))
        # Its path, then a full settle window between two observations, before the timeout.
        if elapsed + path.duration + SETTLE_WINDOW + 2 * period > request.timeout:
            return self._stop("too little time is left before the timeout")
        self.motion.follow(path, elapsed)
        for name, setpoint in setpoints.items():
            self._offsets[name] = setpoint - targets[name]
        self._before = {name: abs(lacking[name]) for name in setpoints}
        self._corrections += 1
        self._moving_until = elapsed + path.duration
        # The joints must settle again, measured once this path has ended.
        self._progress = []
        return True

    def _stop(self, reason) -> bool:
        self._stopped = reason
        return False

    def _corrected(self, elapsed) -> str:
        """For a result: the load corrections made, each corrected joint's held target, and
        why corrections stopped. Empty when none was needed."""
        parts = []
        if self._corrections:
            held = dict(zip(self.motion.names, self.motion.sample(elapsed)[0], strict=True))
            requested = {target.name: target.position for target in self.record.request.targets}
            joints = ", ".join(
                f"{name} {held[name]:.4f} (requested {requested[name]:.4f})"
                for name in self._offsets
            )
            times = "time" if self._corrections == 1 else "times"
            targets = "target" if len(self._offsets) == 1 else "targets"
            parts.append(
                f"Corrected for load {self._corrections} {times}: held {targets} {joints}."
            )
        if self._stopped:
            stopped = "Stopped correcting" if self._corrections else "Not corrected for load"
            parts.append(f"{stopped}: {self._stopped}.")
        return "".join(f" {part}" for part in parts)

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
        self.finish(
            "cancelled",
            step,
            "Cancelled; holding the last commanded joint positions."
            + self._corrected((step - self.record.started_step) * dt),
        )

    def _hold(self, engine, step, dt):
        # The reference as it stands, load corrections included, so the joints stay where the
        # corrections brought them rather than sagging back.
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
