"""A loaded joint is corrected toward its target by the movement itself (Failure Matrix F16)."""

import os

import pytest
from test_session import TestEngine, control
from workshop.actions import CancelAction, JointTarget, MoveJoints
from workshop.contracts import SpawnRobot
from workshop.execution import MAX_CORRECTIONS, MAX_OFFSET
from workshop.session import SimulationSession

HIP = "FR_hip_joint"


def request(snapshot, position=0.08, joint=HIP, robot="go2_1", **kwargs):
    return MoveJoints(
        entity_id=robot,
        scene_id=snapshot.scene.id,
        scene_version=snapshot.scene.version,
        episode=snapshot.episode,
        targets=(JointTarget(name=joint, position=position),),
        **kwargs,
    )


def held(snapshot, joint=HIP, robot="go2_1"):
    entity = next(e for e in snapshot.entities if e.id == robot)
    return next(j.position for j in entity.targets if j.name == joint)


def measured(snapshot, joint=HIP, robot="go2_1"):
    entity = next(e for e in snapshot.entities if e.id == robot)
    return next(j.position for j in entity.joints if j.name == joint)


def finish(session, limit=7200):
    for _ in range(limit):
        if not session.snapshot().action.active:
            return session.snapshot()
        control(session, "step")
    raise AssertionError("The movement did not end.")


def sagging(sag):
    """A double whose hip rests `sag` short of its held target, as under a steady load."""

    class SaggingEngine(TestEngine):
        def step(self):
            super().step()
            self.entities = tuple(
                entity.model_copy(
                    update={
                        "joints": tuple(
                            joint.model_copy(update={"position": joint.position - sag})
                            if joint.name == HIP
                            else joint
                            for joint in entity.joints
                        )
                    }
                )
                if entity.targets
                else entity
                for entity in self.entities
            )

    return SaggingEngine


def session_with(engine):
    session = SimulationSession(engine_factory=engine)
    control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    return session


@pytest.mark.failure("F16")
def test_a_steady_sag_is_corrected_and_the_corrected_target_is_held():
    session = session_with(sagging(0.05))
    try:
        control(session, request(session.snapshot(), timeout=8))
        done = finish(session)
        assert done.action.status == "succeeded", done.action.message
        # Settled at its target, not 0.05 short, with the reference 0.05 past it.
        assert measured(done) == pytest.approx(0.08, abs=1e-6)
        assert held(done) == pytest.approx(0.13, abs=1e-6)
        assert done.action.message.startswith("Settled within 0.03: FR_hip_joint at 0.0800")
        assert done.action.message.endswith(
            "Corrected for load 1 time: held target FR_hip_joint 0.1300 (requested 0.0800)."
        )
        for _ in range(240):
            control(session, "step")
        assert held(session.snapshot()) == held(done)
        assert measured(session.snapshot()) == pytest.approx(0.08, abs=1e-6)
    finally:
        session.close()


def test_a_move_within_tolerance_is_not_corrected():
    session = session_with(sagging(0.02))
    try:
        control(session, request(session.snapshot()))
        done = finish(session)
        assert done.action.status == "succeeded"
        assert held(done) == pytest.approx(0.08) and "Corrected" not in done.action.message
    finally:
        session.close()


@pytest.mark.failure("F16")
def test_a_blocked_joint_stops_after_a_correction_that_did_not_help():
    # The joint never leaves its start, as against an obstacle: correcting again cannot help,
    # so it is not pushed ever harder.
    class StuckEngine(TestEngine):
        def step(self):
            super().step()
            self.entities = tuple(
                entity.model_copy(update={"joints": initial.joints})
                for entity, initial in zip(self.entities, self.initial, strict=True)
            )

    session = session_with(StuckEngine)
    try:
        control(session, request(session.snapshot(), timeout=10))
        done = finish(session)
        assert done.action.status == "failed"
        assert done.action.message.startswith("Settled outside 0.03 of the target")
        assert "Corrected for load 1 time: held target FR_hip_joint 0.1600" in done.action.message
        assert done.action.message.endswith(
            "Stopped correcting: the last one did not bring the joint closer "
            "(blocked, or at its torque limit)."
        )
        assert held(done) - 0.08 <= MAX_OFFSET and done.time < 10
    finally:
        session.close()


def test_a_correction_never_passes_the_joint_limit_or_its_bound():
    # At the hip's upper limit no correction is possible; a sag larger than the bound is
    # corrected only up to it, and then the movement fails saying why.
    session = session_with(sagging(0.05))
    try:
        control(session, request(session.snapshot(), position=1.0472, timeout=8))
        done = finish(session)
        assert done.action.status == "failed" and held(done) == pytest.approx(1.0472)
        assert done.action.message.endswith(
            "Not corrected for load: the next would take FR_hip_joint past its limit."
        )
    finally:
        session.close()
    session = session_with(sagging(0.15))
    try:
        control(session, request(session.snapshot(), timeout=10))
        done = finish(session)
        assert done.action.status == "failed"
        assert held(done) == pytest.approx(0.08 + MAX_OFFSET)
        assert done.action.message.endswith(
            f"Stopped correcting: the next would take FR_hip_joint's held target over "
            f"{MAX_OFFSET:g} from the target."
        )
    finally:
        session.close()


def test_corrections_are_counted_and_leave_time_to_settle():
    # A sag that grows as the reference moves on: each correction halves the error, never
    # enough for a tight tolerance, while the offset stays within its bound.
    class GrowingSagEngine(TestEngine):
        def step(self):
            super().step()
            self.entities = tuple(
                entity.model_copy(
                    update={
                        "joints": tuple(
                            joint.model_copy(update={"position": 0.52 * joint.position - 0.05})
                            if joint.name == HIP
                            else joint
                            for joint in entity.joints
                        )
                    }
                )
                if entity.targets
                else entity
                for entity in self.entities
            )

    session = session_with(GrowingSagEngine)
    try:
        control(session, request(session.snapshot(), position=0.0, tolerance=0.005, timeout=30))
        done = finish(session)
        assert done.action.status == "failed"
        # Errors 0.05, 0.024, 0.0115, then 0.0055 after the third correction.
        assert measured(done) == pytest.approx(-0.0055, abs=2e-4)
        assert held(done) == pytest.approx(0.0855, abs=2e-4) and held(done) < MAX_OFFSET
        assert f"Corrected for load {MAX_CORRECTIONS} times" in done.action.message
        assert done.action.message.endswith(
            f"Stopped correcting: {MAX_CORRECTIONS} corrections is the most allowed."
        )
    finally:
        session.close()
    session = session_with(sagging(0.05))
    try:
        # One settle leaves no time for a correction's path and another settle.
        control(session, request(session.snapshot(), minimum_duration=0.5, timeout=1.5))
        done = finish(session)
        assert done.action.status == "failed" and held(done) == pytest.approx(0.08)
        assert done.action.message.endswith(
            "Not corrected for load: too little time is left before the timeout."
        )
    finally:
        session.close()


@pytest.mark.failure("F16")
def test_cancel_holds_the_corrected_target():
    session = session_with(sagging(0.05))
    try:
        queued = control(session, request(session.snapshot(), timeout=8))
        # Past the planned path, the settle and the correction's own path.
        while held(session.snapshot()) < 0.13 - 1e-9:
            control(session, "step")
        cancelled = control(session, CancelAction(action_id=queued.action.id))
        assert cancelled.action.status == "cancelled"
        assert cancelled.action.message == (
            "Cancelled; holding the last commanded joint positions. "
            "Corrected for load 1 time: held target FR_hip_joint 0.1300 (requested 0.0800)."
        )
        for _ in range(120):
            control(session, "step")
        assert held(session.snapshot()) == pytest.approx(0.13)
        assert measured(session.snapshot()) == pytest.approx(0.08)
    finally:
        session.close()


# Real CPU physics: the loaded Go2 calf of Failure Matrix F16.

physics = pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Set WORKSHOP_TEST_PHYSICS=1 for real mjlab"
)
CALF = "RR_calf_joint"


@pytest.fixture
def go2():
    from workshop.robots import robot_definition
    from workshop.scene import drop_scene

    scene = drop_scene()
    scene = scene.model_copy(
        update={
            "entities": (
                scene.entities[0],
                robot_definition("unitree_go2", "go2_1", (0, 0, 0.55)),
            ),
            "next_robot": 2,
        }
    )
    session = SimulationSession(device=os.getenv("WORKSHOP_DEVICE", "cpu"), scene=scene)
    control_long(session, "prepare")
    # Let it settle on its feet, as every benchmark task does first.
    for _ in range(480):
        control(session, "step")
    yield session
    session.close()


def control_long(session, command):
    return session.submit(command).result(timeout=300)


@physics
@pytest.mark.failure("F16")
def test_a_loaded_go2_calf_reaches_its_target_and_stays(go2):
    before = go2.snapshot()
    # Under load this calf settled 0.05 past -1.95 in every earlier run.
    control(go2, request(before, position=-1.95, joint=CALF))
    done = finish(go2)
    assert done.action.status == "succeeded", done.action.message
    assert done.action.message.startswith("Settled within 0.03")
    assert "Corrected for load" in done.action.message
    assert abs(measured(done, CALF) + 1.95) <= 0.03
    assert abs(held(done, CALF) + 1.95) <= MAX_OFFSET
    for _ in range(720):
        control(go2, "step")
    later = go2.snapshot()
    assert abs(measured(later, CALF) + 1.95) <= 0.03 and held(later, CALF) == held(done, CALF)


@physics
def test_an_unloaded_go2_hip_moves_as_before(go2):
    control(go2, request(go2.snapshot()))
    done = finish(go2)
    assert done.action.status == "succeeded", done.action.message
    assert "Corrected" not in done.action.message and held(done) == pytest.approx(0.08)
    assert abs(measured(done) - 0.08) <= 0.03


@physics
def test_a_calf_at_its_limit_fails_within_its_timeout_with_bounded_targets(go2):
    # The load bends the calf away from its upper limit, and no reference may pass it.
    control(go2, request(go2.snapshot(), position=-0.83776, joint=CALF, timeout=10))
    done = finish(go2)
    assert done.action.status == "failed", done.action.message
    assert done.action.message.startswith("Settled outside 0.03 of the target")
    assert "Not corrected for load: the next would take RR_calf_joint past its limit." in (
        done.action.message
    )
    assert done.action.finished_step - done.action.started_step < 10 * 240
    assert held(done, CALF) == pytest.approx(-0.83776, abs=1e-5)


@physics
@pytest.mark.failure("F16")
def test_cancel_holds_a_loaded_calf_where_the_correction_brought_it(go2):
    queued = control(go2, request(go2.snapshot(), position=-1.95, joint=CALF))
    # The planned path brings the held target from -1.8 to -1.95; the correction then lifts
    # it back past -1.95. Wait until it is past halfway.
    for _ in range(2400):
        if held(go2.snapshot(), CALF) < -1.9499:
            break
        control(go2, "step")
    for _ in range(2400):
        if held(go2.snapshot(), CALF) > -1.93:
            break
        control(go2, "step")
    for _ in range(240):
        control(go2, "step")
    assert go2.snapshot().action.active
    cancelled = control(go2, CancelAction(action_id=queued.action.id))
    assert "Corrected for load 1 time" in cancelled.action.message
    target = held(cancelled, CALF)
    assert target > -1.93
    for _ in range(480):
        control(go2, "step")
    assert held(go2.snapshot(), CALF) == target
    assert abs(measured(go2.snapshot(), CALF) + 1.95) <= 0.03
