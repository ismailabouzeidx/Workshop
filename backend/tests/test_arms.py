"""Fixed-base arms with grippers: installing, spawning, moving and training setup."""

import hashlib
import math
import time

import mujoco
import numpy as np
import pytest

# A small two-joint arm with a Panda-style gripper: two slide fingers a joint equality keeps
# together, driven through a tendon by one position servo whose control runs 0-255.
ARM = """
<mujoco model="test arm">
  <compiler angle="radian"/>
  <default>
    <geom group="2" contype="0" conaffinity="0"/>
    <default class="collision"><geom group="3" contype="1" conaffinity="1"/></default>
  </default>
  <worldbody>
    <body name="base" pos="0 0 0">
      <geom type="cylinder" size="0.06 0.05" pos="0 0 0.05" rgba="0.8 0.8 0.8 1"/>
      <geom class="collision" type="cylinder" size="0.06 0.05" pos="0 0 0.05"/>
      <body name="link1" pos="0 0 0.1">
        <joint name="shoulder" axis="0 0 1" range="-2.8 2.8"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.3" size="0.04"/>
        <geom class="collision" type="capsule" fromto="0 0 0 0 0 0.3" size="0.04"/>
        <body name="link2" pos="0 0 0.3">
          <joint name="elbow" axis="0 1 0" range="-2 2"/>
          <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.035"/>
          <geom class="collision" type="capsule" fromto="0 0 0 0.3 0 0" size="0.035"/>
          <body name="hand" pos="0.32 0 0">
            <geom type="box" size="0.02 0.05 0.02"/>
            <geom class="collision" type="box" size="0.02 0.05 0.02"/>
            <body name="left_finger" pos="0.04 0 0">
              <joint name="finger_joint1" type="slide" axis="0 1 0" range="0 0.04"/>
              <geom type="box" size="0.02 0.005 0.01" pos="0.02 0.01 0"/>
              <geom class="collision" type="box" size="0.02 0.005 0.01" pos="0.02 0.01 0"/>
            </body>
            <body name="right_finger" pos="0.04 0 0">
              <joint name="finger_joint2" type="slide" axis="0 -1 0" range="0 0.04"/>
              <geom type="box" size="0.02 0.005 0.01" pos="0.02 -0.01 0"/>
              <geom class="collision" type="box" size="0.02 0.005 0.01" pos="0.02 -0.01 0"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <contact><exclude body1="base" body2="link1"/></contact>
  <tendon>
    <fixed name="split">
      <joint joint="finger_joint1" coef="0.5"/>
      <joint joint="finger_joint2" coef="0.5"/>
    </fixed>
  </tendon>
  <equality>
    <joint joint1="finger_joint1" joint2="finger_joint2" solimp="0.95 0.99 0.001" solref="0.005 1"/>
  </equality>
  <actuator>
    <general name="a_shoulder" joint="shoulder" biastype="affine" gainprm="300"
      biasprm="0 -300 -30" ctrlrange="-2.8 2.8" forcerange="-40 40"/>
    <general name="a_elbow" joint="elbow" biastype="affine" gainprm="300"
      biasprm="0 -300 -30" ctrlrange="-2 2" forcerange="-40 40"/>
    <general name="a_gripper" tendon="split" biastype="affine" gainprm="0.01568627451"
      biasprm="0 -100 -10" ctrlrange="0 255" forcerange="-100 100"/>
  </actuator>
  <keyframe>
    <key name="home" qpos="0 0.6 0.04 0.04" ctrl="0 0.6 255"/>
  </keyframe>
</mujoco>
"""


@pytest.fixture
def installed_arm(request):
    from workshop.robot_library import InstalledRobot, asset_id, library_root, revision

    description = getattr(request, "param", "test_arm_description")
    identifier = asset_id(description)
    folder = library_root() / "installed" / identifier
    folder.mkdir(parents=True)
    xml = ARM
    if description == "gripperless_description":
        import xml.etree.ElementTree as ET

        root = ET.fromstring(ARM)
        hand = root.find(".//body[@name='hand']")
        for finger in hand.findall("body"):
            hand.remove(finger)
        for tag in ("tendon", "equality", "keyframe"):
            root.remove(root.find(tag))
        actuators = root.find("actuator")
        actuators.remove(actuators.find("general[@name='a_gripper']"))
        xml = ET.tostring(root, encoding="unicode")
    if description == "scoped_arm_description":
        for link in ("hand", "left_finger", "right_finger"):
            xml = xml.replace(f'body name="{link}"', f'body name="vendor/{link}"')
    (folder / "arm.xml").write_text(xml)
    (folder / "LICENSE").write_text("Test fixture.")
    record = InstalledRobot(
        asset_id=identifier,
        description_id=description,
        name="Test Arm",
        commit=revision(),
        mjcf="arm.xml",
        license="Apache-2.0",
        files={
            str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob("*")
            if p.is_file()
        },
    )
    (folder / "robot.json").write_text(record.model_dump_json())
    return record.asset_id


@pytest.mark.parametrize("installed_arm", ["gripperless_description"], indirect=True)
def test_fixed_base_trains_its_source_joints_without_grasp_roles(installed_arm):
    from workshop.training import bodies, templates
    from workshop.training.compile import compile_task
    from workshop.training.models import TrainingRequest
    from workshop.training.task import learning_spec

    plan = bodies.plan(installed_arm)
    assert plan.kinds == ("fixed-base",) and not plan.fingers
    assert plan.actuated == ("shoulder", "elbow")
    model = learning_spec(installed_arm).compile()
    assert model.nu == 2 and model.nkey == 0
    default = templates.for_request(TrainingRequest(), None, installed_arm)
    assert default.id == "joint-pose"
    cfg = compile_task(default, asset_id=installed_arm, num_envs=4, seed=0)
    assert cfg.scene.entities["robot"].build().spec.compile().nu == 2
    with pytest.raises(ValueError, match="is for arm robots"):
        compile_task(templates.load("place"), asset_id=installed_arm, num_envs=4, seed=0)


def test_a_tendon_gripper_becomes_the_same_servo_on_its_finger(tmp_path):
    from workshop.robots import downloaded_spec

    path = tmp_path / "arm.xml"
    path.write_text(ARM)
    model = downloaded_spec(path).compile()
    gripper = model.actuator("a_gripper")
    assert model.actuator_trntype[gripper.id] == mujoco.mjtTrn.mjTRN_JOINT
    assert model.joint(int(model.actuator_trnid[gripper.id, 0])).name == "finger_joint1"
    # Coefficients sum to 1, so the gains stay and 255 counts become 0.04 m.
    assert model.actuator_gainprm[gripper.id, 0] == pytest.approx(100)
    assert model.actuator_biasprm[gripper.id, :3] == pytest.approx([0, -100, -10])
    assert model.actuator_ctrlrange[gripper.id] == pytest.approx([0, 0.04], abs=1e-6)
    assert model.key_ctrl[0, gripper.id] == pytest.approx(0.04, abs=1e-6)
    # Held at 0.01 m, the fingers close together.
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.ctrl[gripper.id] = 0.01
    for _ in range(2000):
        mujoco.mj_step(model, data)
    assert data.joint("finger_joint1").qpos[0] == pytest.approx(0.01, abs=0.002)
    assert data.joint("finger_joint2").qpos[0] == pytest.approx(0.01, abs=0.002)


def test_arms_install_fixed_and_train_with_a_grasp_site(installed_arm):
    from workshop.robots import robot_asset
    from workshop.training import bodies
    from workshop.training.task import learning_spec

    asset = robot_asset(installed_arm)
    assert asset.fixed and asset.spawn_height == 0 and asset.home_quaternion == (1, 0, 0, 0)
    assert [j.name for j in asset.home_joints][-2:] == ["finger_joint1", "finger_joint2"]
    plan = bodies.plan(installed_arm)
    assert plan.kinds == ("arm",) and plan.hand == "hand"
    assert plan.fingers == ("left_finger", "right_finger")
    assert plan.gripper_joints == "finger_joint1|finger_joint2"
    model = learning_spec(installed_arm).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    site = data.site("grasp").xpos
    tips = [data.body("left_finger").xpos, data.body("right_finger").xpos]
    assert np.linalg.norm(site - np.mean(tips, axis=0)) < 0.03


def test_the_place_task_compiles_for_an_arm(installed_arm):
    from workshop.training import templates
    from workshop.training.compile import compile_task

    spec = templates.load("place")
    cfg = compile_task(spec, asset_id=installed_arm, num_envs=4, seed=1, scene=None)
    assert list(cfg.commands) == ["target"]
    command = cfg.commands["target"]
    assert command.entity_name == "item" and command.difficulty == "dynamic"
    assert cfg.actions["joint_pos"].scale == {
        "finger_joint1|finger_joint2": 0.04,
        "shoulder|elbow": 0.5,
    }
    with pytest.raises(ValueError, match="places object 'missing'"):
        spec.model_validate(
            {
                **spec.model_dump(),
                "commands": {"target": {"type": "place", "object": "missing"}},
            }
        )


@pytest.mark.parametrize("installed_arm", ["scoped_arm_description"], indirect=True)
def test_place_contact_sensors_bind_to_namespaced_source_links(installed_arm):
    from mjlab.scene import Scene
    from workshop.training import templates
    from workshop.training.compile import compile_task

    cfg = compile_task(templates.load("place"), asset_id=installed_arm, num_envs=4, seed=1)
    model = Scene(cfg.scene, device="cpu").compile()
    contact = model.sensor_type == mujoco.mjtSensor.mjSENS_CONTACT
    sensed = {model.body(i).name for i in model.sensor_objid[contact]}
    assert {"robot/vendor/hand", "robot/vendor/left_finger", "robot/vendor/right_finger"} <= sensed


def test_an_arm_on_a_counter_works_from_the_counters_top(installed_arm):
    from workshop.robots import robot_definition
    from workshop.scene import EntityDefinition, drop_scene
    from workshop.training import templates
    from workshop.training.compile import compile_task, object_definitions

    ground = drop_scene().entities[0]
    counter = EntityDefinition(
        id="counter",
        name="Counter",
        shape="box",
        size=(1.2, 0.8, 0.9),
        position=(0.4, 0, 0.45),
        color="#8a7a6a",
    )
    # A wall cabinet over the counter is no place to set the item down.
    cabinet = EntityDefinition(
        id="cabinet",
        name="Cabinet",
        shape="box",
        size=(0.4, 0.8, 0.4),
        position=(0.5, 0, 1.6),
        color="#d0d0d0",
    )
    arm = robot_definition(installed_arm, "robot_1", (0.0, 0.0, 0.9))
    scene = drop_scene().model_copy(update={"entities": (ground, counter, cabinet, arm)})
    spec = templates.load("place")
    item = object_definitions(spec, scene)["item"]
    assert item.position == pytest.approx((0.5, 0.0, 0.9 + 0.02))
    cfg = compile_task(spec, asset_id=installed_arm, num_envs=4, seed=1, scene=scene)
    command = cfg.commands["target"]
    assert command.target_position_range.z == pytest.approx((1.1, 1.3))
    assert command.object_pose_range.z == pytest.approx((0.92, 0.93))
    assert command.object_pose_range.x == pytest.approx((0.4, 0.55))


def test_generated_evaluation_keeps_staged_table_and_arm_mount(installed_arm, tmp_path):
    from types import SimpleNamespace

    from test_variety import variant
    from workshop.assets import AssetStore
    from workshop.robots import robot_definition
    from workshop.scene import EntityDefinition
    from workshop.training import templates
    from workshop.training.compile import object_definitions
    from workshop.training.models import TrainingRequest
    from workshop.training.service import TrainingService
    from workshop.worlds.compose import structure_entity, yaw_quaternion
    from workshop.worlds.structures import StructureSpec

    train = variant(1, 6, (-2, 0, 0.55))
    held = variant(2, 8, (2, 0, 0.55))
    held_source = held.source_environment.model_copy(update={"split": "evaluation"})
    layouts = {
        1: SimpleNamespace(source=train.source_environment, entities=(train.entities[1],)),
        2: SimpleNamespace(source=held_source, entities=(held.entities[1],)),
    }
    environments = SimpleNamespace(
        get=lambda job: SimpleNamespace(id=job, variants=[held_source]),
        asset=lambda job, seed: layouts[seed],
    )
    table = structure_entity(
        AssetStore(tmp_path / "assets"),
        "worktop",
        "platform",
        StructureSpec(size=(2, 1), height=0.8),
        (0, 0, 0),
        0,
        {},
    )
    arm = robot_definition(installed_arm, "robot_1", (0, 0, 0.8)).model_copy(
        update={"quaternion": yaw_quaternion(90)}
    )
    parcel = EntityDefinition(
        id="parcel",
        name="Parcel",
        shape="box",
        mass=0.1,
        size=(0.04, 0.04, 0.04),
        position=(0.1, 0.4, 0.82),
        color="#f5a626",
    )
    layouts[1].entities = (*layouts[1].entities, parcel)
    held_parcel = parcel.model_copy(update={"position": (0.15, 0.35, 0.82)})
    layouts[2].entities = (*layouts[2].entities, held_parcel)
    scene = train.model_copy(update={"entities": (*train.entities[:2], table, arm, parcel)})
    service = TrainingService(tmp_path, environments=environments)
    request = TrainingRequest(spec={"extends": "place", "scene_objects": {"item": "parcel"}})
    scene, excluded = service.validate(
        request, SimpleNamespace(scene=scene, backend="mjlab"), arm.id
    )
    assert parcel.id not in excluded
    assert next(e for e in scene.entities if e.id == arm.id).quaternion == arm.quaternion
    evaluated = service._evaluation_scene(scene)
    assert "generated" in templates.load("place").worlds
    assert evaluated.source_environment == held_source
    assert {e.id: e for e in evaluated.entities} == {
        "ground": scene.entities[0],
        "floor": held.entities[1],
        "worktop": table,
        "robot_1": arm,
        "parcel": held_parcel,
    }
    assert (
        object_definitions(templates.resolve(request.spec), evaluated)["item"].position
        == held_parcel.position
    )
    assert object_definitions(templates.load("place"), evaluated)["item"].position[
        2
    ] == pytest.approx(0.82)
    with pytest.raises(ValueError, match="supporting surface"):
        service._evaluation_scene(scene.model_copy(update={"entities": (*train.entities[:2], arm)}))
    layouts[2].entities = (held.entities[1],)
    with pytest.raises(ValueError, match="lacks bound movable props"):
        service._evaluation_scene(scene)


def test_an_arm_spawns_bolted_and_moves_its_gripper_on_cpu_physics(installed_arm):
    from workshop.actions import JointTarget, MoveJoints
    from workshop.contracts import SpawnRobot
    from workshop.scene import drop_scene
    from workshop.session import SimulationSession

    scene = drop_scene()
    session = SimulationSession(
        device="cpu", scene=scene.model_copy(update={"entities": scene.entities[:1]})
    )
    try:
        session.submit("prepare").result(300)
        spawned = session.submit(
            SpawnRobot(scene_version=0, asset_id=installed_arm, position=(0.5, 0, 0.3))
        ).result(300)
        arm = next(e for e in spawned.entities if e.id.startswith("robot"))
        assert arm.position == pytest.approx((0.5, 0, 0.3))
        # Its links stand on the base where it was put, not twice as far out.
        link = next(b for b in arm.bodies if b.name == "link1")
        assert link.position == pytest.approx((0.5, 0, 0.4), abs=1e-4)
        move = MoveJoints(
            scene_id=spawned.scene.id,
            scene_version=spawned.scene.version,
            episode=spawned.episode,
            entity_id=arm.id,
            targets=(
                JointTarget(name="shoulder", position=0.4),
                JointTarget(name="finger_joint1", position=0.01),
            ),
            minimum_duration=0.5,
            timeout=10,
        )
        session.submit(move).result(30)
        session.submit("play").result(30)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            action = session.snapshot().action
            if action and action.status not in ("queued", "accepted", "running"):
                break
            time.sleep(0.2)
        session.submit("pause").result(30)
        done = session.snapshot()
        assert done.action.status == "succeeded"
        joints = {
            j.name: j.position for j in next(e for e in done.entities if e.id == arm.id).joints
        }
        assert joints["shoulder"] == pytest.approx(0.4, abs=0.02)
        assert joints["finger_joint2"] == pytest.approx(0.01, abs=0.003)
        # Bolted: the base never moved.
        base = next(e for e in done.entities if e.id == arm.id).position
        assert base == pytest.approx((0.5, 0, 0.3), abs=1e-6)
    finally:
        session.close()


def test_an_arms_training_world_collides_only_within_its_reach(installed_arm):
    from workshop.scene import EntityDefinition, MeshGeometry, TriangleMesh
    from workshop.training import bodies
    from workshop.training.service import REACH_MARGIN, beyond
    from workshop.worlds.compose import collider

    # Two links of 0.3 m, the hand and its fingers: under a meter laid end to end.
    reach = bodies.reach(installed_arm)
    assert 0.7 < reach < 1.1

    def block(x):
        mesh = collider([[x + dx, dy, z] for dx in (0, 0.5) for dy in (-0.5, 0.5) for z in (0, 1)])
        return TriangleMesh(vertices=mesh.vertices, faces=mesh.faces)

    kitchen = EntityDefinition(
        id="kitchen",
        name="Kitchen",
        shape="mesh",
        size=(6, 1, 1),
        position=(0, 0, 0),
        color="#888888",
        mesh=MeshGeometry(visual=block(0.5), colliders=(block(0.5), block(5.0))),
    )
    trained = beyond(kitchen, (0, 0, 0), reach + REACH_MARGIN)
    # The counter by the arm still collides; the fridge across the room is only drawn.
    assert [m.vertices for m in trained.mesh.colliders] == [kitchen.mesh.colliders[0].vertices]
    assert trained.mesh.visual == kitchen.mesh.visual


def test_a_task_object_rests_tilted_inside_an_upright_body(installed_arm):
    from workshop.geometry import entity_spec
    from workshop.training import templates
    from workshop.training.compile import object_definitions

    spec = templates.load("place")
    item = spec.objects["item"]
    # A 4 x 4 x 10 cm bottle standing on its end, laid on its side about x.
    bottle = item.model_copy(update={"size": (0.04, 0.04, 0.1), "tilt": (90.0, 0.0)})
    spec = spec.model_copy(update={"objects": {"item": bottle}})
    definition = object_definitions(spec, None)["item"]
    assert definition.tilt == pytest.approx((math.sqrt(0.5), math.sqrt(0.5), 0, 0))
    model = entity_spec(definition).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # The body stays upright; its box now lies along y, 10 cm long.
    assert data.qpos[3:7] == pytest.approx((1, 0, 0, 0))
    box = next(g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX)
    extent = np.abs(data.geom_xmat[box].reshape(3, 3)) @ model.geom_size[box]
    assert extent == pytest.approx((0.02, 0.05, 0.02), abs=1e-6)


def test_scene_reach_uses_the_placed_arm_and_rotated_target(installed_arm):
    from test_worlds import scene_with
    from workshop.robots import robot_definition
    from workshop.scene import EntityDefinition
    from workshop.training.task import learning_spec
    from workshop.worlds.compose import yaw_quaternion
    from workshop.worlds.reach import ArmReach, measure

    robot = robot_definition(installed_arm, "worker", (2, 3, 0.8)).model_copy(
        update={"quaternion": yaw_quaternion(90)}
    )
    spec = learning_spec(installed_arm)
    spec.bodies[1].pos, spec.bodies[1].quat = robot.position, robot.quaternion
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tip = data.site("grasp").xpos.copy()
    item = EntityDefinition(
        id="work",
        name="Work",
        shape="box",
        color="#999999",
        size=(0.2, 0.1, 0.05),
        position=tip - [0, 0.12, 0],
        quaternion=yaw_quaternion(90),
    )
    req = ArmReach(
        robot=robot.id,
        targets=[
            dict(object="work", offset=[0.12, 0, 0]),
            dict(object="work", offset=[3, 0, 0]),
        ],
    )
    near, far = measure(scene_with(robot, item), req)["targets"]
    assert near["world_m"] == pytest.approx(tip, abs=0.0001) and near["within_1cm"]
    assert far["error_m"] > 2 and not far["within_1cm"]


def test_pose_planner_uses_measured_target_and_rejects_a_blocked_fingertip(installed_arm):
    from scipy.spatial.transform import Rotation
    from workshop.actions import ArmPose
    from workshop.arm_planning import ArmPlanner, point
    from workshop.robots import robot_definition
    from workshop.scene import EntityDefinition, Snapshot, drop_scene

    base = drop_scene()
    robot = robot_definition(installed_arm, "robot_1", (0.4, 0, 0.7))
    scene = base.model_copy(update={"entities": (base.entities[0], robot)})
    snapshot = Snapshot(scene=scene, device="cpu", entities=scene.initial_states())
    planner = ArmPlanner(snapshot, robot.id)
    goal_q = planner.data.qpos[planner.addr].copy() + [0.36, -0.22]
    planner.data.qpos[planner.addr] = goal_q
    mujoco.mj_kinematics(planner.model, planner.data)
    tip = planner.data.site_xpos[planner.site].copy()
    quat = Rotation.from_matrix(planner.data.site_xmat[planner.site].reshape(3, 3)).as_quat(
        scalar_first=True
    )
    route = planner.route(snapshot, tip, 0, quaternion=quat)
    assert route[-1] == pytest.approx(goal_q, abs=1e-4)
    block = EntityDefinition(
        id="obstruction",
        name="Obstruction",
        shape="box",
        size=(0.12, 0.12, 0.12),
        position=tuple(tip),
        color="#a88055",
        mass=0,
    )
    blocked = scene.model_copy(update={"entities": (*scene.entities, block)})
    other = Snapshot(scene=blocked, device="cpu", entities=blocked.initial_states())
    with pytest.raises(ValueError, match="contact|Contact"):
        ArmPlanner(other, robot.id).route(other, tip, 0, quaternion=quat)
    observed = block.model_copy(update={"position": (2, 3, 4)})
    modified = other.model_copy(
        update={
            "entities": (
                *other.entities[:-1],
                other.entities[-1].model_copy(update={"position": observed.position}),
            )
        }
    )
    assert point(modified, block.id, (0, 0, 0.1)).tolist() == pytest.approx([2, 3, 4.1])
    with pytest.raises(ValueError):
        ArmPose(object=block.id, offset=(0, 0, 0), quaternion=(0, 0, 0, 0))
