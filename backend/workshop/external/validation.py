"""Bounded headless physical probes, using MuJoCo's contacts and integration."""

import mujoco
import numpy as np

from ..scene import SceneDefinition, drop_scene
from ..terrain import add_world_geometry
from .models import EnvironmentValidation, SpawnProbe

# Half extents of the free space a spawned robot needs around its root.
CLEARANCE = (0.35, 0.18, 0.18)
# Half extents of the body dropped at each spawn to find its support.
FOOTPRINT = (0.2, 0.12, 0.05)


def probe_spec(entities, source):
    # Movable objects stand where they start, as obstacles a spawn must keep clear of.
    scene = SceneDefinition(
        entities=(drop_scene().entities[0], *(e.model_copy(update={"mass": 0}) for e in entities)),
        source_environment=source,
    )
    spec = mujoco.MjSpec()
    spec.option.timestep = 1 / 240
    add_world_geometry(spec, scene)
    probe = spec.worldbody.add_body(name="probe")
    probe.add_freejoint()
    return spec, probe


def clearance_check(entities, source):
    """Where a robot-sized box at a point runs deepest into the world, as validation
    checks it; None where the point is clear."""
    spec, probe = probe_spec(entities, source)
    probe.add_geom(name="clearance", type=mujoco.mjtGeom.mjGEOM_BOX, size=CLEARANCE, mass=1)
    model = spec.compile()
    data = mujoco.MjData(model)

    def obstruction(point):
        data.qpos[:3] = point
        data.qpos[3:7] = (1, 0, 0, 0)
        mujoco.mj_forward(model, data)
        if data.ncon == 0:
            return None
        deepest = int(np.argmin(data.contact.dist[: data.ncon]))
        return tuple(float(v) for v in data.contact.pos[deepest])

    return obstruction


class Sightlines:
    """Open space and lines of sight in an asset's static geometry, as MuJoCo sees it:
    where a camera can stand, and what it can see from there. The same world as
    validation's probes, so a wall stops a sightline exactly where it stops a robot."""

    def __init__(self, entities, source, radius=0.3):
        spec, probe = probe_spec(entities, source)
        probe.add_geom(name="eye", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(radius, 0, 0), mass=1)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.probe = self.model.body("probe").id
        mujoco.mj_forward(self.model, self.data)

    def open(self, point):
        """Whether a sphere of the eye's radius at `point` touches nothing."""
        self.data.qpos[:3] = point
        self.data.qpos[3:7] = (1, 0, 0, 0)
        mujoco.mj_forward(self.model, self.data)
        return self.data.ncon == 0

    def sees(self, eye, target):
        """Whether nothing stands on the straight line from `eye` to `target`."""
        eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
        distance = float(np.linalg.norm(target - eye))
        if distance < 1e-6:
            return True
        hit = mujoco.mj_ray(
            self.model,
            self.data,
            eye,
            (target - eye) / distance,
            # Every group: an imported world's hulls are in group 5. Its hidden ground
            # plane is too, but these lines all run above the floor.
            None,
            1,
            self.probe,
            np.zeros(1, dtype=np.int32),
        )
        return hit < 0 or hit >= distance - 0.05

    def covered(self, point, reach=12.0):
        """Whether something stands overhead within `reach`: indoors, not open air."""
        hit = mujoco.mj_ray(
            self.model,
            self.data,
            np.asarray(point, dtype=float),
            np.array((0.0, 0.0, 1.0)),
            None,
            1,
            self.probe,
            np.zeros(1, dtype=np.int32),
        )
        return 0 <= hit <= reach


def validate_asset(asset):
    obstruction = clearance_check(asset.entities, asset.source)
    spec, probe = probe_spec(asset.entities, asset.source)
    # A robot-sized footprint: it settles on sloped ground where a robot stands, which a
    # sphere would roll down.
    probe.add_geom(
        name="probe_footprint",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=FOOTPRINT,
        mass=1,
        friction=(0.8, 0.005, 0.0001),
    )
    model = spec.compile()
    results = []
    for spawn in asset.source.spawn_points:
        blocked = obstruction(spawn)
        data = mujoco.MjData(model)
        data.qpos[:3] = spawn
        for _ in range(600):
            mujoco.mj_step(model, data)
        speed = float(np.linalg.norm(data.qvel[:3]))
        inside = all(
            asset.source.bounds[0][i] <= spawn[i] <= asset.source.bounds[1][i] for i in (0, 1)
        )
        settled = bool(
            np.isfinite(data.qpos).all()
            and data.ncon > 0
            and speed < 0.1
            and -32 < data.qpos[2] < spawn[2]
        )
        passed = blocked is None and inside and settled
        # Which check failed, and where, so the spawn can be moved to fix it.
        at = f"({spawn[0]:.2f}, {spawn[1]:.2f})"
        if blocked is not None:
            x, y, z = blocked
            reason = (
                f"Spawn {at} is blocked: a robot-sized box there runs into geometry at "
                f"({x:.2f}, {y:.2f}, {z:.2f}). Move the spawn into open floor."
            )
        elif not inside:
            reason = f"Spawn {at} lies outside the world's bounds."
        else:
            reason = f"Spawn {at} has no stable floor: a robot dropped there does not come to rest."
        results.append(
            SpawnProbe(
                spawn=spawn,
                settled_position=tuple(data.qpos[:3]),
                speed=speed,
                contacts=data.ncon,
                passed=passed,
                message="Clear spawn and settled on physical support." if passed else reason,
            )
        )
    return EnvironmentValidation(
        content_sha256=asset.source.content_sha256,
        passed=all(p.passed for p in results),
        probes=tuple(results),
        message="Physical spawn/support checks passed."
        if all(p.passed for p in results)
        else "Physical validation failed; this variant cannot be loaded.",
    )
