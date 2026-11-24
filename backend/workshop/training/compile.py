"""Turn a task spec into mjlab's environment configuration for one robot and scene.

The spec says what the policy controls, senses and is rewarded for; the body plan
fills in the robot's own part names and motors; the scene supplies the ground and
obstacles. Evaluation episodes apply the spec's evaluation changes.
"""

import math
from functools import partial

from . import bodies, catalog
from .expressions import ExpressionTerm, compile_expression
from .spec import (
    Command,
    ContactSensor,
    HeightSensor,
    LidarSensor,
    NativeSensor,
    PlaceCommand,
    ScanSensor,
    TaskSpec,
    Termination,
)

# Sensor types each expression namespace reads; contact fields a sensor must record.
READS = {
    "contact": ("contact",),
    "height": ("terrain_height",),
    "distance": ("terrain_height", "ray_scan", "lidar"),
    "sensor": ("mujoco",),
    "ground": ("terrain_height", "ray_scan"),
}
RECORDS = {
    "found": "found",
    "force": "force",
    "air_time": None,
    "contact_time": None,
    "last_air_time": None,
    "last_contact_time": None,
}
# What world.<field> needs from the training world.
PLACES = {
    "goal": ("goal", "stairs terrain"),
    "step_height": ("step_height", "stairs terrain"),
    "inside": ("bounds", "terrain or a generated world"),
    "hurdle_height": ("hurdle_height", "hurdles terrain"),
    "last_hurdle": ("last_hurdle", "hurdles terrain"),
}
# mjlab's curriculum that moves robots between terrain difficulty levels, and how
# many patches of rising difficulty it trains on.
TERRAIN_LEVELS = "velocity.terrain_levels_vel"
LEVELS = 10
# World fields that differ from one training patch to the next, and between world
# variants; training terms cannot read them, evaluation (one patch, one world) can.
PER_PATCH = ("goal", "step_height", "hurdle_height")
PER_VARIANT = ("bounds",)
WITHHELD = "_withheld"


def world(scene):
    """What expressions may read about a training world as world.<field>, measured
    like every expression position from where the robot starts."""
    if scene is None:
        return {}
    x, y, _ = start(scene)
    described = {}
    if scene.source_environment is not None:
        low, high = scene.source_environment.bounds
        described["bounds"] = [[low[0] - x, low[1] - y], [high[0] - x, high[1] - y]]
    elif scene.terrain.kind != "flat":
        half = scene.terrain.size / 2
        # Difficulty levels lie in a row along x, patches side by side along y.
        described["bounds"] = [
            [-half * scene.terrain.levels - x, -half * scene.terrain.patches - y],
            [half * scene.terrain.levels - x, half * scene.terrain.patches - y],
        ]
    if scene.terrain.kind == "hurdles" and scene.source_environment is None:
        from ..terrain import last_hurdle

        described["hurdle_height"] = scene.terrain.hurdle_height
        described["last_hurdle"] = last_hurdle(scene.terrain)
    if (
        scene.terrain.kind == "stairs"
        and scene.source_environment is None
        and not scene.terrain.gridded  # Each patch's goal differs; training reads none.
    ):
        from ..terrain import terrain_goal

        goal = terrain_goal(scene.terrain)
        described["goal"] = [goal[0] - x, goal[1] - y, goal[2]]
        described["step_height"] = scene.terrain.step_height
    return described


def provided(source, uses, spec, described):
    """Refuse an expression that reads a sensor, field, command or part of the world
    that the task or its training world lacks."""
    for namespace, name, *field in sorted(uses):
        if namespace == "command":
            if name not in spec.commands:
                have = ", ".join(spec.commands) or "none"
                raise ValueError(f"'{source}' reads command {name!r}; the task has {have}.")
            continue
        if namespace == "object":
            if name not in spec.object_names:
                have = ", ".join(spec.object_names) or "none"
                raise ValueError(f"'{source}' reads object {name!r}; the task's objects: {have}.")
            continue
        if namespace == "world":
            key, needs = PLACES[name]
            if key in described.get(WITHHELD, ()):
                raise ValueError(
                    f"'{source}' reads world.{name}, which differs between the training "
                    "patches or world variants; only evaluation measures can read it."
                )
            if key not in described:
                raise ValueError(f"'{source}' reads world.{name}, which needs {needs}.")
            continue
        sensor = spec.sensors.get(name)
        if sensor is None or sensor.type not in READS[namespace]:
            have = [n for n, s in spec.sensors.items() if s.type in READS[namespace]]
            raise ValueError(
                f"'{source}' reads {namespace} sensor {name!r}; the task's "
                f"{' or '.join(READS[namespace])} sensors are {', '.join(have) or 'none'}."
            )
        if field:
            needed = RECORDS[field[0]]
            if needed is None and not sensor.air_time:
                raise ValueError(f"'{source}' needs sensor {name!r} to track air time.")
            if needed is not None and needed not in sensor.fields:
                raise ValueError(f"'{source}' needs sensor {name!r} to record {needed}.")


def reads(spec_term, sensors):
    """The sensors a term reads: those its expression names, or its params name."""
    if spec_term.expression is not None:
        uses = compile_expression(spec_term.expression).uses
        return {use[1] for use in uses if use[0] in READS}
    return {
        value.removeprefix("robot/")
        for value in spec_term.params.values()
        if isinstance(value, str)
    } & set(sensors)


def fitted(spec, plan):
    """`spec` for one robot. A contact sensor watching a role the robot lacks, such as
    "{foot_cores}" on a robot whose feet have none, is left out, and so is every term,
    measure and requirement that reads it."""
    roles = plan.roles
    absent = {
        name
        for name, sensor in spec.sensors.items()
        if isinstance(sensor, ContactSensor)
        and catalog.substitute(sensor.robot.pattern, roles) == []
    }
    if not absent:
        return spec

    def kept(terms):
        return {name: t for name, t in terms.items() if not reads(t, spec.sensors) & absent}

    measures = {
        name: measure
        for name, measure in spec.evaluation.measures.items()
        if not {use[1] for use in compile_expression(measure.expression).uses if use[0] in READS}
        & absent
    }
    evaluation = spec.evaluation.model_copy(
        update={
            "events": kept(spec.evaluation.events),
            "measures": measures,
            "requirements": tuple(
                r for r in spec.evaluation.requirements if r.measure in {"survival", *measures}
            ),
        }
    )
    data = spec.model_copy(
        update={
            "sensors": {n: s for n, s in spec.sensors.items() if n not in absent},
            "rewards": kept(spec.rewards),
            "terminations": kept(spec.terminations),
            "events": kept(spec.events),
            "metrics": kept(spec.metrics),
            "observations": {
                name: group.model_copy(update={"terms": kept(group.terms)})
                for name, group in spec.observations.items()
            },
            "evaluation": evaluation,
        }
    ).model_dump(mode="json")
    # Validated again, so leaving parts out cannot leave an empty group or gate.
    return TaskSpec.model_validate(data)


def term(spec_term, kind, roles, spec, described=None):
    """(function, params) for a spec term: a catalog entry or an expression."""
    if spec_term.expression is not None:
        if kind == "event":
            raise ValueError("Events change the simulation; use catalog event terms.")
        if kind == "curriculum":
            raise ValueError("Curricula change training as it runs; use catalog curriculum terms.")
        # Refuse a bad expression before any simulation is built.
        program = compile_expression(spec_term.expression)
        provided(spec_term.expression, program.uses, spec, described or {})
        params = {"source": spec_term.expression, "kind": kind}
        if any(use[0] == "world" for use in program.uses):
            params["world"] = described
        return ExpressionTerm, params
    found = catalog.entry(spec_term.term, kind)
    return found.target, catalog.parameters(found, spec_term.params, roles)


def staged(curriculum, spec, roles, described, num_envs):
    """A success curriculum's params: its test, checked like any expression, and its
    stages, each change converted as the term's own params are."""
    program = compile_expression(curriculum.success)
    provided(curriculum.success, program.uses, spec, described or {})
    kinds = {"rewards": "reward", "terminations": "termination", "events": "event"}
    stages = []
    for number, stage in enumerate(curriculum.stages, 1):
        built = {}
        for kinds_name, kind in kinds.items():
            owned = getattr(spec, kinds_name)
            for name, change in getattr(stage, kinds_name).items():
                if name not in owned:
                    raise ValueError(
                        f"Stage {number} changes {kind} {name!r}; the task's {kinds_name} "
                        f"are {', '.join(owned) or 'none'}."
                    )
                item, params = owned[name], {}
                if change.params:
                    if item.expression is not None:
                        raise ValueError(
                            f"Stage {number} sets params of {name!r}, an expression; an "
                            "expression's settings are its text. Change its weight, or "
                            "make it a catalog term."
                        )
                    found = catalog.entry(item.term, kind)
                    converted = catalog.parameters(found, {**item.params, **change.params}, roles)
                    params = {key: converted[key] for key in change.params}
                built.setdefault(kinds_name, {})[name] = {"params": params} | (
                    {"weight": change.weight} if change.weight is not None else {}
                )
        stages.append(built)
    found = {
        "success": curriculum.success,
        "stages": stages,
        "advance": curriculum.advance,
        # Judged on about one episode per robot.
        "window": max(64, num_envs),
    }
    if any(use[0] == "world" for use in program.uses):
        found["world"] = described
    return found


def noise(value):
    from mjlab.utils.noise import UniformNoiseCfg

    if value is None:
        return None
    low, high = (-value, value) if isinstance(value, int | float) else value
    return UniformNoiseCfg(n_min=low, n_max=high)


def observations(spec, roles, described):
    from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

    groups = {}
    for name, group in spec.observations.items():
        terms = {}
        for key, observation in group.terms.items():
            func, params = term(observation, "observation", roles, spec, described)
            terms[key] = ObservationTermCfg(
                func=func,
                params=params,
                noise=noise(observation.noise),
                clip=observation.clip,
                scale=observation.scale,
                history_length=observation.history,
            )
        groups[name] = ObservationGroupCfg(
            terms=terms,
            concatenate_terms=True,
            enable_corruption=group.noise,
            history_length=group.history,
            # A rare non-finite reading, such as a ray against a hurdle bar, is logged
            # with its term and replaced by zero; RSL-RL would end the whole run.
            nan_policy="warn",
        )
    return groups


def sensors(spec, plan, scene):
    from mjlab.sensor import (
        ContactMatch,
        ContactSensorCfg,
        GridPatternCfg,
        ObjRef,
        RayCastSensorCfg,
        RingPatternCfg,
        TerrainHeightSensorCfg,
    )

    from .sensors import PlanarLidarPattern, mount_site

    roles = plan.roles
    # Authored rooms and imported worlds both use group 5 for physical mesh surfaces.
    mesh_floor = scene is not None and (
        scene.source_environment or any(e.shape == "mesh" and not e.mass for e in scene.entities)
    )
    groups = (0, 5) if mesh_floor else (0,)

    def pattern(value):
        if value.type == "grid":
            return GridPatternCfg(size=value.size, resolution=value.resolution)
        return RingPatternCfg(
            rings=tuple(RingPatternCfg.Ring(r.radius, r.samples) for r in value.rings),
            include_center=value.center,
        )

    def frame(value):
        return ObjRef(type=value.kind, name=catalog.substitute(value.name, roles), entity="robot")

    def frames(values):
        """Each frame; a role such as "{feet}" gives one for each of the robot's parts."""
        found = []
        for value in values:
            names = catalog.substitute(value.name, roles)
            for name in names if isinstance(names, list) else [names]:
                found.append(ObjRef(type=value.kind, name=name, entity="robot"))
        return tuple(found)

    built = []
    for name, sensor in spec.sensors.items():
        if isinstance(sensor, LidarSensor):
            built.append(
                RayCastSensorCfg(
                    name=name,
                    frame=ObjRef(type="site", name=mount_site(name), entity="robot"),
                    pattern=PlanarLidarPattern(sensor.beams),
                    ray_alignment="base",
                    max_distance=sensor.max_distance,
                    exclude_parent_body=True,
                    # Terrain, primitives and Workshop collision meshes.
                    include_geom_groups=(0, 5),
                )
            )
        elif isinstance(sensor, ContactSensor):
            parts = catalog.substitute(sensor.robot.pattern, roles)
            mode = sensor.robot.mode
            if sensor.robot.pattern == "{feet}" and plan.foot_contact == "body":
                # Each foot as one part: its body, whichever of its sole shapes touch.
                mode, parts = "body", list(plan.foot_bodies)
            built.append(
                ContactSensorCfg(
                    name=name,
                    primary=ContactMatch(
                        mode=mode,
                        pattern=tuple(parts) if isinstance(parts, list) else parts,
                        entity="robot",
                        exclude=sensor.robot.exclude,
                    ),
                    secondary=None
                    if sensor.against == "anything"
                    else ContactMatch(mode="subtree", pattern="terrain")
                    if sensor.against == "terrain"
                    else ContactMatch(mode="subtree", pattern="body", entity=sensor.against),
                    fields=sensor.fields,
                    reduce=sensor.reduce,
                    num_slots=sensor.slots,
                    track_air_time=sensor.air_time,
                    history_length=sensor.history,
                )
            )
        elif isinstance(sensor, HeightSensor):
            built.append(
                TerrainHeightSensorCfg(
                    name=name,
                    frame=frames(sensor.frames),
                    pattern=pattern(sensor.pattern),
                    ray_alignment=sensor.alignment,
                    max_distance=sensor.max_distance,
                    exclude_parent_body=True,
                    include_geom_groups=groups,
                    reduction=sensor.reduction,
                )
            )
        elif isinstance(sensor, ScanSensor):
            built.append(
                RayCastSensorCfg(
                    name=name,
                    frame=frame(sensor.frame),
                    pattern=pattern(sensor.pattern),
                    ray_alignment=sensor.alignment,
                    max_distance=sensor.max_distance,
                    exclude_parent_body=True,
                    include_geom_groups=groups,
                )
            )
    return tuple(built)


def fixture_point(anchor, scene):
    """Resolve a fixture-local target, including individually selectable grouped copies."""
    from ..scene import expanded, rotated

    entities = expanded(scene.entities) if scene else ()
    fixture = next((e for e in entities if e.id == anchor.entity), None)
    if fixture is None or fixture.mass or fixture.shape == "robot":
        raise ValueError(f"Place target '{anchor.entity}' must be a static scene fixture.")
    offset = rotated(fixture.quaternion, anchor.offset)
    return tuple(p + d for p, d in zip(fixture.position, offset, strict=True))


def command(value: Command, scene, scene_objects):
    """Build mjlab velocity or lifting commands in each environment's coordinates."""
    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

    if isinstance(value, PlaceCommand):
        from mjlab.tasks.manipulation.mdp import LiftingCommandCfg

        x, y, _ = start(scene)
        z = floor(scene)

        def shifted(ranges, cfg):
            return cfg(
                x=tuple(v + x for v in ranges.x),
                y=tuple(v + y for v in ranges.y),
                z=tuple(v + z for v in ranges.z),
                **({"yaw": ranges.yaw} if hasattr(cfg(), "yaw") else {}),
            )

        target = shifted(value.target, LiftingCommandCfg.TargetPositionRangeCfg)
        if value.scene_target is not None:
            point = fixture_point(value.scene_target, scene)
            target = LiftingCommandCfg.TargetPositionRangeCfg(
                **{axis: (float(v), float(v)) for axis, v in zip("xyz", point, strict=True)}
            )
        randomize_start = value.object not in scene_objects or value.randomize_scene_start
        return LiftingCommandCfg(
            entity_name=value.object,
            resampling_time_range=value.resample_seconds,
            debug_vis=False,
            difficulty="dynamic",
            success_threshold=value.success,
            target_position_range=target,
            object_pose_range=shifted(value.start, LiftingCommandCfg.ObjectPoseRangeCfg)
            if value.start is not None and randomize_start
            else None,
        )
    return UniformVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=value.resample_seconds,
        debug_vis=True,
        heading_command=value.heading is not None,
        heading_control_stiffness=value.heading_stiffness,
        rel_standing_envs=value.standing_fraction,
        rel_heading_envs=value.heading_fraction,
        rel_world_envs=value.world_fraction,
        rel_forward_envs=value.forward_fraction,
        init_velocity_prob=value.start_moving,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=value.forward,
            lin_vel_y=value.lateral,
            ang_vel_z=value.turn,
            heading=value.heading,
        ),
    )


def action_scale(spec, plan):
    """'motor': one unit of action asks for a quarter of each motor's limit, or a
    quarter radian for motors without one."""
    from ..robots import robot_spec

    if isinstance(spec.control.scale, dict):
        # Joint patterns may name roles, as "{gripper_joints}" does on any arm.
        return {
            str(catalog.substitute(pattern, plan.roles)): value
            for pattern, value in spec.control.scale.items()
        }
    if spec.control.scale != "motor":
        return spec.control.scale
    source = robot_spec(plan.asset_id).compile()
    scales = {}
    for i in range(source.nu):
        joint = source.joint(int(source.actuator_trnid[i, 0])).name
        if plan.motor_limit == "none":
            scales[joint] = 0.25
            continue
        limit = float(getattr(source, f"actuator_{plan.motor_limit}")[i, 1])
        stiffness = plan.stiffness or float(source.actuator_gainprm[i, 0])
        scales[joint] = 0.25 * limit / stiffness
    return scales


def robot_entity(spec, plan, scene, relative=False):
    from mjlab.actuator import XmlActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    from ..controller import MenageriePdActuatorCfg, ScopedBodyEntityCfg
    from ..robots import robot_asset
    from .sensors import mounted_robot_spec
    from .task import learning_spec

    state = {"pos": (0, 0, standing(plan))}
    if scene is not None:
        definition = next(e for e in scene.entities if e.shape == "robot")
        state = {"pos": definition.position, "rot": definition.quaternion}
        if relative:
            # Across world variants each robot starts at its own world's spawn point,
            # its patch's origin; this is the height above it.
            state["pos"] = (0.0, 0.0, definition.position[2])
    mounted = {n: s for n, s in spec.sensors.items() if isinstance(s, (NativeSensor, LidarSensor))}
    asset = robot_asset(plan.asset_id)
    spec_fn = (
        partial(mounted_robot_spec, plan.asset_id, mounted)
        if mounted
        else partial(learning_spec, plan.asset_id)
    )
    if plan.actuators == "native":
        from ..controller import source_entity_cfg

        joints = asset.home_joints if scene is None else definition.initial_joints
        return source_entity_cfg(asset, spec_fn, state, joints)
    actuator = (
        MenageriePdActuatorCfg(
            target_names_expr=(".*_joint",), stiffness=plan.stiffness, damping=plan.damping
        )
        if plan.actuators == "pd"
        else XmlActuatorCfg(target_names_expr=plan.actuated, command_field="position")
    )
    entity_type = (
        ScopedBodyEntityCfg if any("/" in name for name in asset.body_names) else EntityCfg
    )
    robot = entity_type(
        spec_fn=spec_fn,
        init_state=EntityCfg.InitialStateCfg(
            **state,
            joint_pos={j.name: j.position for j in asset.home_joints},
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(actuator,), soft_joint_pos_limit_factor=spec.control.soft_limits
        ),
    )
    if mounted:
        # Validate the exact training articulation (including mjlab's actuators) on
        # CPU so a missing link, joint or reference fails before starting a worker.
        robot.build().spec.compile()
    return robot


def terrain_levels(spec):
    """Whether a spec's curriculum moves robots between terrain difficulty levels."""
    return any(item.term == TERRAIN_LEVELS for item in spec.curriculum.values())


def measures(spec, scene):
    """The task's evaluation measures as checked expression programs."""
    described = world(scene)
    programs = {}
    for name, measure in spec.evaluation.measures.items():
        programs[name] = compile_expression(measure.expression)
        provided(measure.expression, programs[name].uses, spec, described)
    return programs, described


def stepping(spec, plan):
    """The physics timestep and substeps per policy step. MuJoCo silently softens a
    contact whose time constant is under two timesteps, so a robot whose contacts
    need finer steps (Spot's are 4 ms) gets them; the policy keeps its control rate."""
    from ..robots import robot_asset, robot_spec

    physics = spec.physics
    model = robot_spec(plan.asset_id).compile()
    times = model.geom_solref[:, 0]
    finest = float(times[times > 0].min()) / 2 if (times > 0).any() else physics.timestep
    if plan.actuators == "native":
        finest = min(finest, robot_asset(plan.asset_id).source_timestep)
    if finest >= physics.timestep:
        return physics.timestep, physics.decimation
    control = physics.timestep * physics.decimation
    decimation = max(1, round(control / finest + 0.4999))
    return control / decimation, decimation


def standing(plan):
    """Root height to start from, just above the ground at the home pose."""
    return 0.3 if plan.height is None else round(plan.height + 0.02, 3)


def start(scene):
    """Where the robot starts: its saved place in the scene, or mjlab's default."""
    if scene is None:
        return (0.0, 0.0, 0.3)
    return next(e for e in scene.entities if e.shape == "robot").position


def floor(scene):
    """The height a task's heights count from: the top an arm is bolted to (a table's or
    a counter's), or the ground's 0 under a robot that moves."""
    from ..robots import robot_asset

    if scene is None:
        return 0.0
    robot = next(e for e in scene.entities if e.shape == "robot")
    return float(robot.position[2]) if robot_asset(robot.asset_id).fixed else 0.0


def bound_objects(spec, scene):
    """Resolve task aliases against the saved scene before building any GPU worlds."""
    if not spec.object_names:
        return {}
    entities = {e.id: e for e in scene.entities} if scene else {}
    for alias in spec.object_names:
        existing = entities.get(alias)
        if existing and (existing.shape == "robot" or not existing.mass):
            raise ValueError(f"Task object '{alias}' would hide another scene entity.")
    bound = {}
    for alias, source in spec.scene_objects.items():
        entity = entities.get(source)
        if entity is None or not entity.mass or entity.shape == "robot":
            raise ValueError(f"Task object '{alias}' needs a movable scene prop; got '{source}'.")
        bound[alias] = entity.model_copy(update={"id": alias})
    return bound


def object_definitions(spec, scene):
    """Use saved props in place. Create additional props relative to the robot's start."""
    from ..external.catalogs import label as catalog_label
    from ..scene import EntityDefinition
    from . import objects as models
    from .floors import floor_under, support_under

    x, y, _ = start(scene)
    # An arm's things stand on what it is bolted to (a counter), not on a cabinet above.
    mount = floor(scene)
    placed = bound_objects(spec, scene)
    for name, item in spec.objects.items():
        if name in placed:
            continue
        mesh, size = None, item.size
        if item.shape == "mesh":
            mesh = models.geometry(item.model, item.scale, colliding=True)
            size = tuple(float(value) for value in models.extent(item.model) * item.scale)
        elif item.model is not None:
            mesh = models.fitted(item.model, item.shape, item.size)
        at = x + item.position[0], y + item.position[1]
        if scene is None:
            under = 0.0
        elif mount:
            under = support_under(scene, *at, below=mount + 0.05)
        else:
            under = floor_under(scene, *at)
        roll, pitch = (math.radians(v) / 2 for v in item.tilt)
        # About x, then about y: q = q_y * q_x.
        tilt = (
            math.cos(pitch) * math.cos(roll),
            math.cos(pitch) * math.sin(roll),
            math.sin(pitch) * math.cos(roll),
            -math.sin(pitch) * math.sin(roll),
        )
        placed[name] = EntityDefinition(
            id=name,
            name=name,
            label=catalog_label(item.model, item.model) if item.model else name,
            source=item.model,
            tilt=tilt,
            shape=item.shape,
            size=size,
            position=(*at, under + item.position[2]),
            color=item.color,
            mass=item.mass,
            mesh=mesh,
        )
    return placed


def object_spec(definition, rolling):
    """A task object's model. MuJoCo's rolling friction is a torque per unit of normal
    force, so the rolling resistance is scaled by the object's rolling radius; only
    six-dimensional contacts apply it."""
    from ..geometry import entity_spec

    spec = entity_spec(definition)
    if rolling:
        size = definition.size
        radius = size[0] if definition.shape == "sphere" else min(size) / 2
        for geom in spec.geoms:
            if geom.contype or geom.conaffinity:
                geom.condim = 6
                geom.friction = (geom.friction[0], geom.friction[1], rolling * radius)
    return spec


def objects(spec, scene):
    """The task's movable objects as mjlab entities."""
    from mjlab.entity import EntityCfg

    return {
        name: EntityCfg(
            spec_fn=partial(
                object_spec,
                definition,
                0.0 if name in spec.scene_objects else spec.objects[name].rolling,
            ),
            init_state=EntityCfg.InitialStateCfg(
                pos=definition.position, rot=definition.quaternion
            ),
        )
        for name, definition in object_definitions(spec, scene).items()
    }


def held(scene):
    """The world evaluation tests: one patch of the terrain at its own settings."""
    if scene is None or not scene.terrain.gridded:
        return scene
    return scene.model_copy(update={"terrain": scene.terrain.held()})


def compile_task(
    spec: TaskSpec, *, asset_id, num_envs, seed, scene=None, evaluation=False, variants=()
):
    """mjlab's ManagerBasedRlEnvCfg for `spec` on robot `asset_id` in `scene`. Training
    may lay out a grid of terrain patches (TerrainDefinition.patches and ranges), or
    train across generated-world `variants` besides the scene's own, each robot in one."""
    from mjlab.envs import ManagerBasedRlEnvCfg
    from mjlab.envs.mdp.actions import JointPositionActionCfg
    from mjlab.managers.curriculum_manager import CurriculumTermCfg
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.termination_manager import TerminationTermCfg
    from mjlab.scene import SceneCfg
    from mjlab.sim import MujocoCfg, SimulationCfg
    from mjlab.terrains import TerrainEntityCfg
    from mjlab.viewer import ViewerConfig

    plan = bodies.plan(asset_id)
    if spec.robots and not set(spec.robots) & set(plan.kinds):
        raise ValueError(
            f"{spec.title} is for {', '.join(spec.robots)} robots; {asset_id} is a "
            f"{', '.join(plan.kinds)}."
        )
    control = "source_actuator" if plan.actuators == "native" else "joint_position"
    if spec.control.type != control:
        raise ValueError(f"{asset_id} requires {control} controls.")
    spec = fitted(spec, plan)
    gridded = scene is not None and scene.source_environment is None and scene.terrain.gridded
    if variants and (evaluation or scene is None or scene.source_environment is None):
        raise ValueError("World variants train across a generated world's train split.")
    if variants and spec.object_names:
        raise ValueError(
            "Task objects are placed on the floor under one start, so they train in one "
            "world; train across world variants without them."
        )
    # Measures are checked before training too, in the world evaluation tests, so a bad
    # one cannot waste a run; training terms cannot read what differs between patches.
    _, described = measures(spec, held(scene))
    withheld = (*(PER_PATCH if gridded else ()), *(PER_VARIANT if variants else ()))
    if withheld:
        described = {k: v for k, v in world(scene).items() if k not in withheld}
        described[WITHHELD] = withheld
    roles = plan.roles
    rewards = {}
    for name, reward in spec.rewards.items():
        func, params = term(reward, "reward", roles, spec, described)
        rewards[name] = RewardTermCfg(func=func, weight=reward.weight, params=params)
    terminations = {}
    for name, termination in spec.terminations.items():
        func, params = term(termination, "termination", roles, spec, described)
        terminations[name] = TerminationTermCfg(
            func=func, params=params, time_out=termination.time_out
        )
    # A robot whose physics returned NaN is reset, and counted, in every task: left
    # running, it fed zeroed observations to training (a thin floor did this to 0.3%
    # of steps, and the policy learned nothing) and its failures went unseen.
    unstable, _ = term(Termination(term="mdp.nan_detection"), "termination", roles, spec)
    if not any(t.func is unstable for t in terminations.values()):
        terminations.setdefault("unstable_physics", TerminationTermCfg(func=unstable))
    events = dict(spec.events)
    if evaluation:
        events.update(spec.evaluation.events)
        for name in spec.evaluation.skip_events:
            events.pop(name, None)
    built_events = {}
    for name, event in events.items():
        func, params = term(event, "event", roles, spec)
        built_events[name] = EventTermCfg(
            func=func, params=params, mode=event.mode, interval_range_s=event.interval_seconds
        )
    metrics = {}
    for name, metric in spec.metrics.items():
        func, params = term(metric, "metric", roles, spec, described)
        metrics[name] = MetricsTermCfg(func=func, params=params, reduce=metric.reduce)
    # Evaluation holds the task at its own difficulty, so curricula only train.
    curriculum = {}
    leveled = gridded and scene.terrain.levels > 1
    if not evaluation:
        if terrain_levels(spec) and not leveled:
            raise ValueError(
                f"{spec.title} moves robots between terrain difficulty levels; it needs "
                "stairs, rough or hurdles terrain, which gets levels for training."
            )
        for name, item in spec.curriculum.items():
            if item.success is not None:
                from .stages import SuccessStages

                params = staged(item, spec, roles, described, num_envs)
                curriculum[name] = CurriculumTermCfg(func=SuccessStages, params=params)
                continue
            func, params = term(item, "curriculum", roles, spec)
            curriculum[name] = CurriculumTermCfg(func=func, params=params)
    physics = spec.physics
    timestep, decimation = stepping(spec, plan)
    if gridded or variants:
        from ..terrain import terrain_generator_cfg, variant_generator_cfg

        # mjlab's terrain entity owns a grid of patches: it starts each robot at its
        # patch's origin, and its curriculum moves robots to harder or easier rows.
        # Every robot begins on the easiest row.
        terrain = TerrainEntityCfg(
            terrain_type="generator",
            terrain_generator=terrain_generator_cfg(scene.terrain)
            if gridded
            else variant_generator_cfg((scene, *variants), seed),
            max_init_terrain_level=0,
        )
    else:
        terrain = None if scene is not None else TerrainEntityCfg()
    scene_cfg = SceneCfg(
        num_envs=num_envs,
        extent=2.0,
        terrain=terrain,
        entities={
            "robot": robot_entity(spec, plan, scene, relative=bool(variants)),
            **objects(spec, scene),
        },
        sensors=sensors(spec, plan, scene),
    )
    if scene is not None:
        from ..terrain import add_world_geometry

        scene_cfg.spec_fn = partial(
            add_world_geometry,
            scene=scene,
            renderer="training",
            terrain=not gridded,
            entities=not variants,
        )
    # Contacts a task's movable objects add, as the engine counts its props': mujoco_warp
    # writes up to four per convex shape against the ground or a neighbour, and a box on a
    # box makes eight. A bowl of sixteen pieces alone filled the place task's budget.
    extra = sum(
        8 * max(1, len(definition.mesh.colliders) if definition.mesh else 1)
        for definition in object_definitions(spec, scene).values()
    )
    from ..robots import robot_asset

    asset = robot_asset(asset_id)
    if spec.control.type == "source_actuator":
        from .source_actions import SourceActionCfg

        fractions = ()
        if spec.control.torque_scale == "inertia":
            period = timestep * decimation
            fractions = tuple(1 / max(1.0, rate * period) for rate in asset.torque_rates)
        actions = {"source_control": SourceActionCfg(entity_name="robot", fractions=fractions)}
    else:
        actions = {
            "joint_pos": JointPositionActionCfg(
                entity_name="robot",
                actuator_names=spec.control.joints,
                scale=action_scale(spec, plan),
                use_default_offset=True,
            )
        }
    return ManagerBasedRlEnvCfg(
        decimation=decimation,
        scene=scene_cfg,
        observations=observations(spec, roles, described),
        actions=actions,
        events=built_events,
        seed=seed,
        sim=SimulationCfg(
            nconmax=max(physics.contacts, asset.contact_capacity) + extra,
            njmax=max(physics.constraints, asset.constraint_capacity) + 4 * extra,
            contact_sensor_maxmatch=physics.contact_matches,
            mujoco=MujocoCfg(
                timestep=timestep,
                iterations=physics.iterations,
                ls_iterations=physics.line_search_iterations,
                cone=physics.cone,
                impratio=physics.impratio,
                disableflags=physics.disable,
                ccd_iterations=physics.ccd_iterations,
            ),
        ),
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name=plan.base,
            distance=1.5,
            elevation=-10.0,
        ),
        episode_length_s=spec.evaluation.episode_seconds if evaluation else spec.episode_seconds,
        rewards=rewards,
        terminations=terminations,
        commands={
            name: command(value, scene, spec.scene_objects)
            for name, value in {
                **spec.commands,
                **(spec.evaluation.commands if evaluation else {}),
            }.items()
        },
        metrics=metrics,
        curriculum=curriculum,
    )


def environment(cfg, device):
    """mjlab's environment for `cfg`, without MuJoCo Warp's print each time a world's solver
    or its line search uses every iteration the task allows. Tasks cap those for speed, as
    mjlab's own do, and the prints (one per world and step) filled a job's log with hundreds
    of megabytes. Overflows that drop contacts or constraints still print."""
    from mjlab.envs import ManagerBasedRlEnv
    from mujoco_warp import OverflowType

    env = ManagerBasedRlEnv(cfg, device=device)
    opt = env.sim.wp_model.opt
    capped = OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS
    opt.warn_overflow = int(opt.warn_overflow) & ~int(capped)
    # The step's CUDA graph keeps the warnings it was captured with.
    env.sim.create_graph()
    return env
