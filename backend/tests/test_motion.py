"""Source joint contracts and integration with the Ruckig trajectory library."""

from uuid import uuid4

import pytest
from pydantic import ValidationError
from workshop.actions import JointTarget, MoveJoints
from workshop.motion import MAX_ACCELERATION, MAX_VELOCITY, JointMotion
from workshop.robots import robot_definition


def test_action_contract_rejects_ambiguous_nonfinite_and_extra_parameters():
    base = dict(entity_id="go2_1", scene_id=uuid4(), scene_version=1, episode=1)
    target = JointTarget(name="FR_hip_joint", position=0.08)
    for invalid in (
        dict(targets=(target, target)),
        dict(targets=()),
        dict(targets=(target,), timeout=1, minimum_duration=2),
        dict(targets=(target,), tolerance=float("nan")),
        dict(targets=(target,), force=True),
    ):
        with pytest.raises(ValidationError):
            MoveJoints(**base, **invalid)
    with pytest.raises(ValidationError):
        JointTarget(name="FR_hip_joint", position=float("inf"))


def test_ruckig_adapter_preserves_joint_order_and_untouched_targets():
    from workshop.scene import SceneDefinition

    robot = robot_definition("unitree_go2", "go2_1", (-1.25, 1.5, 0.55))
    scene = SceneDefinition(entities=(robot,))
    state = scene.initial_states()[0]
    request = MoveJoints(
        entity_id=robot.id,
        scene_id=scene.id,
        scene_version=0,
        episode=0,
        targets=(JointTarget(name="FR_hip_joint", position=0.08),),
    )
    motion = JointMotion(request, robot, state)
    before = {joint.name: joint.position for joint in state.targets}
    for tick in range(241):
        position, velocity, acceleration = motion.trajectory.at_time(tick / 240)
        assert max(abs(value) for value in velocity) <= MAX_VELOCITY + 1e-8
        assert max(abs(value) for value in acceleration) <= MAX_ACCELERATION + 1e-8
        for name, value in zip(motion.names, position, strict=True):
            if name != "FR_hip_joint":
                assert value == pytest.approx(before[name])
    final, velocity = motion.sample(motion.trajectory.duration)
    assert final[motion.names.index("FR_hip_joint")] == pytest.approx(0.08)
    assert max(abs(value) for value in velocity) < 1e-8


def test_planned_move_stays_on_its_collision_checked_joint_line():
    import numpy as np
    from workshop.scene import SceneDefinition

    robot = robot_definition("unitree_go2", "go2_1", (0, 0, 0.45))
    scene = SceneDefinition(entities=(robot,))
    state = scene.initial_states()[0]
    request = MoveJoints(
        entity_id=robot.id,
        scene_id=scene.id,
        scene_version=0,
        episode=0,
        straight_path=True,
        targets=(
            JointTarget(name="FR_hip_joint", position=0.19),
            JointTarget(name="FL_hip_joint", position=-0.07),
        ),
    )
    trajectory = JointMotion(request, robot, state)
    index = [trajectory.names.index(t.name) for t in request.targets]
    start = np.array(trajectory.sample(0)[0])[index]
    delta = np.array([t.position for t in request.targets]) - start
    for t in np.linspace(0, trajectory.trajectory.duration, 21):
        fractions = (np.array(trajectory.sample(t)[0])[index] - start) / delta
        assert fractions[0] == pytest.approx(fractions[1], abs=1e-8)
