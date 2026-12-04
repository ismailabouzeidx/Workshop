"""Kinematic queries on a frozen observation. Only the session advances physics."""

import re

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .geometry import entity_spec
from .scene import inspected_object
from .training.bodies import grasp_site, plan
from .worlds.check import owner, physics_spec


def point(snapshot, name, offset):
    _, state = inspected_object(snapshot, name)
    if state is None:
        raise ValueError(f"No object {name!r} in this scene.")
    rotation = Rotation.from_quat(state.quaternion, scalar_first=True)
    return np.asarray(state.position) + rotation.apply(offset)


class ArmPlanner:
    def __init__(self, snapshot, robot_id):
        self.robot, self.state = inspected_object(snapshot, robot_id)
        profile = plan(self.robot.asset_id) if self.robot and self.robot.shape == "robot" else None
        if profile is None or "arm" not in profile.kinds or not profile.gripper_joints:
            raise ValueError("Select a fixed-base arm with a supported gripper.")
        self.id = robot_id
        self.identity = (snapshot.scene.id, snapshot.scene.version, snapshot.episode)
        scene = physics_spec(snapshot.scene)
        for entity in snapshot.scene.entities:
            if entity.shape == "robot":
                spec = entity_spec(entity)
                if entity.id == robot_id:
                    grasp_site(spec, profile)
                spec.option.integrator = scene.option.integrator
                spec.option.cone = scene.option.cone
                spec.option.impratio = scene.option.impratio
                scene.attach(spec, prefix=entity.id + "/", frame=scene.worldbody.add_frame())
        self.model = scene.compile()
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site(robot_id + "/" + profile.grasp).id
        arm_names = [
            joint.name
            for joint in self.robot.initial_joints
            if re.fullmatch(profile.arm_joints, joint.name)
        ]
        self.names = tuple(arm_names)
        self.joints = [self.model.joint(robot_id + "/" + name).id for name in self.names]
        self.addr = self.model.jnt_qposadr[self.joints]
        self.low, self.high = self.model.jnt_range[self.joints].T
        self.fingers = [
            joint.name
            for joint in self.robot.initial_joints
            if re.fullmatch(profile.gripper_joints, joint.name)
        ]
        self.finger_geoms = set()
        self.pads = {robot_id + "/" + name: [] for name in profile.fingers}
        self.moving = set()
        self.owners = []
        for i in range(self.model.ngeom):
            body = self.model.geom_bodyid[i]
            name = self.model.body(body).name
            self.owners.append(owner(self.model, i))
            if name in self.pads:
                self.finger_geoms.add(i)
                if self.model.geom_contype[i]:
                    self.pads[name].append(i)
            if name.startswith(robot_id + "/") and self.model.body_weldid[body] != 0:
                self.moving.add(i)
        self.sync(snapshot)

    def sync(self, snapshot):
        if self.identity != (snapshot.scene.id, snapshot.scene.version, snapshot.episode):
            raise ValueError("The scene or episode changed during planning.")
        self.state = next(s for s in snapshot.entities if s.id == self.id)
        for state in snapshot.entities:
            for joint in state.joints:
                self.data.joint(state.id + "/" + joint.name).qpos[0] = joint.position
            j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, state.id + "/root")
            if j >= 0 and self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                start = self.model.jnt_qposadr[j]
                self.data.qpos[start : start + 7] = [*state.position, *state.quaternion]
        mujoco.mj_forward(self.model, self.data)

    def orientation(self):
        return Rotation.from_matrix(self.data.site_xmat[self.site].reshape(3, 3))

    def gripper_targets(self, opened):
        return {
            name: float(
                self.model.jnt_range[self.model.joint(self.id + "/" + name).id, int(opened)]
            )
            for name in self.fingers
        }

    def collision_geoms(self, entity):
        return [i for i, v in enumerate(self.owners) if v == entity and self.model.geom_contype[i]]

    def touching(self, first, second, tolerance=0.003):
        return any(
            mujoco.mj_geomDistance(self.model, self.data, a, b, tolerance + 0.001, None)
            <= tolerance
            for a in first
            for b in second
        )

    def route(self, snapshot, xyz, yaw, touching=None, carried=None, quaternion=None):
        try:
            from ompl import base as ob
            from ompl import geometric as og
        except ModuleNotFoundError as error:
            if error.name != "ompl":
                raise
            raise ValueError(
                "Collision-checked arm planning requires the OMPL Python bindings."
            ) from error

        self.sync(snapshot)
        m, d = self.model, self.data
        start = np.clip(d.qpos[self.addr].copy(), self.low, self.high)
        target_rot = Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_euler(
            "x", 180, degrees=True
        )
        if quaternion is not None:
            target_rot = Rotation.from_quat(quaternion, scalar_first=True)
        payload = None
        if carried:
            q = d.joint(carried + "/root").qpos
            wrist = self.orientation()
            payload = (
                q,
                wrist.inv().apply(q[:3] - d.site_xpos[self.site]),
                wrist.inv() * Rotation.from_quat(q[3:], scalar_first=True),
            )

        def pose(q):
            d.qpos[self.addr] = q
            mujoco.mj_kinematics(m, d)

        blocked = []

        def valid(q):
            blocked.clear()
            pose(q)
            if payload:
                free, offset, orientation = payload
                wrist = self.orientation()
                free[:3] = d.site_xpos[self.site] + wrist.apply(offset)
                free[3:] = (wrist * orientation).as_quat(scalar_first=True)
            mujoco.mj_fwdPosition(m, d)
            for c in d.contact[: d.ncon]:
                a, b = int(c.geom1), int(c.geom2)
                if c.dist >= -0.001:
                    continue
                if a in self.finger_geoms and b in self.finger_geoms:
                    continue
                # Only fingertip contact with the named item is intentional.
                if touching and (
                    (a in self.finger_geoms and self.owners[b] == touching)
                    or (b in self.finger_geoms and self.owners[a] == touching)
                ):
                    continue
                if (
                    a in self.moving
                    or b in self.moving
                    or (carried and carried in (self.owners[a], self.owners[b]))
                ):
                    blocked.append(f"{self.owners[a]} / {self.owners[b]} ({-c.dist * 1000:.1f} mm)")
                    return False
            return True

        def residual(q):
            pose(q)
            return np.r_[
                d.site_xpos[self.site] - xyz,
                0.30 * (self.orientation() * target_rot.inv()).as_rotvec(),
            ]

        if not valid(start):
            raise ValueError("Contact at the observed start: " + ", ".join(blocked))
        space = ob.RealVectorStateSpace(len(start))
        bounds = ob.RealVectorBounds(len(start))
        for i, (lo, hi) in enumerate(zip(self.low, self.high, strict=True)):
            bounds.setLow(i, float(lo))
            bounds.setHigh(i, float(hi))
        space.setBounds(bounds)
        setup = og.SimpleSetup(space)

        def values(state):
            return [state[i] for i in range(len(start))]

        setup.setStateValidityChecker(lambda state: valid(values(state)))
        si = setup.getSpaceInformation()
        si.setStateValidityCheckingResolution(min(0.5, 0.018 / space.getMaximumExtent()))
        planner = og.RRTConnect(si)
        planner.setRange(0.24)
        setup.setPlanner(planner)

        def state(q):
            s = space.allocState()
            for i, x in enumerate(q):
                s[i] = float(x)
            return s

        a = state(start)
        # Ruckig starts its reference at the held targets. Allow only a clear
        # connection from the measured pose to that reference before using it.
        targets = {joint.name: joint.position for joint in self.state.targets}
        command = np.array(
            [targets.get(name, q) for name, q in zip(self.names, start, strict=True)]
        )
        if not np.allclose(command, start, atol=1e-6):
            si.setup()
            command_state = state(command)
            if (
                not si.satisfiesBounds(command_state)
                or not valid(command)
                or not si.checkMotion(a, command_state)
            ):
                raise ValueError(
                    "The current measured and commanded poses have no clear connection."
                )
            a = command_state
        last_reason = "The pose is outside the joint-limited IK tolerance."
        for seed in (start, (self.low + self.high) / 2, 0.65 * self.low + 0.35 * self.high):
            ik = least_squares(residual, seed, bounds=(self.low, self.high), max_nfev=160)
            if np.linalg.norm(ik.fun[:3]) > 0.006 or np.linalg.norm(ik.fun[3:]) > 0.015:
                continue
            if not valid(ik.x):
                last_reason = "Goal contact: " + ", ".join(blocked)
                continue
            last_reason = "OMPL found no exact path within its solve budget."
            b = state(ik.x)
            setup.clear()
            setup.setStartAndGoalStates(a, b)
            setup.setup()
            if si.checkMotion(a, b):
                return [ik.x.tolist()]
            if setup.solve(0.65) and setup.haveExactSolutionPath():
                setup.simplifySolution(0.09)
                path = setup.getSolutionPath()
                if path.check():
                    return [values(path.getState(i)) for i in range(1, path.getStateCount())]
        raise ValueError(last_reason)


def plan_arm_motion(runtime, request):
    snap = runtime._observe()
    planner = ArmPlanner(snap, runtime.selected_id)
    goal = point(snap, request.object, request.offset)
    route = planner.route(snap, goal, request.yaw, quaternion=request.quaternion)
    return dict(
        scene_id=snap.scene.id,
        scene_version=snap.scene.version,
        episode=snap.episode,
        step=snap.steps,
        robot=planner.id,
        joints=planner.names,
        fingertip_m=goal.tolist(),
        waypoints_rad=route,
    )


def pick_place(runtime, request):
    from .actions import JointTarget, MoveJoints
    from .contracts import Command

    snap = runtime._observe()
    if snap.status != "paused" or (snap.action and snap.action.active):
        raise ValueError("Pause the scene and finish the active movement before a pick.")
    item, _ = inspected_object(snap, request.object)
    receiver, _ = inspected_object(snap, request.destination)
    if item is None or not item.mass or item.shape in ("robot", "plane"):
        raise ValueError("Choose a movable prop to pick.")
    if receiver is None or item.id == receiver.id or receiver.shape == "robot":
        raise ValueError("Choose a separate receiving surface.")
    planner = ArmPlanner(snap, runtime.selected_id)
    start = point(snap, item.id, (0, 0, 0))
    item_geoms = planner.collision_geoms(item.id)
    pick = point(snap, item.id, request.grasp_offset)
    release = point(snap, receiver.id, request.release_offset)
    travel_height = max(pick[2], release[2]) + request.clearance
    phases = []
    raised = 0.0

    def move(targets, tolerance):
        nonlocal snap
        fresh = runtime._observe()
        if (
            fresh.steps != snap.steps
            or fresh.status != "paused"
            or (fresh.action and fresh.action.active)
        ):
            raise ValueError("The scene moved after planning. Observe it again.")
        accepted = runtime._submit(
            MoveJoints(
                scene_id=snap.scene.id,
                scene_version=snap.scene.version,
                episode=snap.episode,
                expected_step=snap.steps,
                entity_id=planner.id,
                targets=tuple(JointTarget(name=k, position=v) for k, v in targets.items()),
                timeout=28,
                minimum_duration=0.45,
                tolerance=tolerance,
                straight_path=True,
            )
        )
        action_id = accepted.action.id
        runtime._owned_action = action_id

        def finished(s):
            if not s.action or s.action.id != action_id:
                raise RuntimeError("The movement was replaced during execution.")
            return not s.action.active

        try:
            runtime._submit(Command.PLAY)
            result = runtime._wait(finished, timeout=65)
            snap = runtime._submit(Command.PAUSE)
            if result.action.status != "succeeded":
                raise ValueError(result.action.message or "Joint movement failed.")
        except BaseException:
            runtime._cleanup()
            raise

    current_phase = ""

    def phase(name, xyz=None, grip=None, carry=False, contact=False):
        nonlocal current_phase
        current_phase = name
        waypoints = []
        if xyz is not None:
            waypoints = planner.route(
                snap,
                xyz,
                request.yaw,
                touching=item.id if contact or carry else None,
                carried=item.id if carry else None,
            )
            for q in waypoints:
                move(dict(zip(planner.names, q, strict=True)), 0.025)
        if grip is not None:
            # Fingers stall against the item during a grasp. The lift verifies purchase.
            move(planner.gripper_targets(grip), 0.008 if grip else 0.045)
        state = inspected_object(snap, item.id)[1]
        obs = inspected_object(snap, planner.id)[1]
        phases.append(
            dict(
                phase=name,
                step=snap.steps,
                time=snap.time,
                object_m=list(state.position),
                object_quaternion=list(state.quaternion),
                joints={j.name: j.position for j in obs.joints},
                targets={j.name: j.position for j in obs.targets},
                planned_waypoints=len(waypoints),
            )
        )
        if name in ("lift", "carry"):
            planner.sync(snap)
            contacts = [
                pad for pad, geoms in planner.pads.items() if planner.touching(geoms, item_geoms)
            ]
            phases[-1]["fingers_on_object"] = contacts
            if len(contacts) < 2:
                raise ValueError(
                    "Fewer than two fingers held the object at the end of " + name + "."
                )

    def result(passed, message):
        return dict(
            passed=passed,
            message=message,
            scene_id=snap.scene.id,
            scene_version=snap.scene.version,
            episode=snap.episode,
            robot=planner.id,
            object=item.id,
            destination=receiver.id,
            lift_m=round(raised, 4),
            phases=phases,
        )

    try:
        phase("open", grip=True)
        phase("approach", [*pick[:2], travel_height])
        phase("descend", pick, contact=True)
        phase("close", grip=False, contact=True)
        phase("lift", [*pick[:2], travel_height], carry=True)
        raised = point(snap, item.id, (0, 0, 0))[2] - start[2]
        if raised < 0.55 * (travel_height - pick[2]):
            raise ValueError("The object did not rise with the gripper.")
        phase("carry", [*release[:2], travel_height], carry=True)
        phase("lower", release, carry=True)
        phase("release", grip=True, contact=True)
        phase("withdraw", [*release[:2], travel_height], contact=True)
    except ValueError as error:
        return {**result(False, str(error)), "failed_phase": current_phase}
    planner.sync(snap)
    current = point(snap, item.id, request.grasp_offset)
    on_receiver = planner.touching(item_geoms, planner.collision_geoms(receiver.id))
    horizontal = float(np.linalg.norm((current - release)[:2]))
    state = inspected_object(snap, item.id)[1]
    speed = float(np.linalg.norm(state.velocity))
    passed = bool(on_receiver and horizontal <= 0.045 and speed < 0.035)
    return {
        **result(
            passed,
            "Released on the receiving surface."
            if passed
            else "The measured placement missed its receiving surface or did not settle.",
        ),
        "horizontal_error_m": round(horizontal, 4),
        "touching_destination": on_receiver,
        "release_speed_m_s": round(speed, 4),
    }
