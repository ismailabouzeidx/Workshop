"""Bounded headless physical probes, using MuJoCo's contacts and integration."""

import mujoco
import numpy as np

from ..scene import SceneDefinition, drop_scene
from ..terrain import add_world_geometry
from .models import EnvironmentValidation, SpawnProbe


def validate_asset(asset):
    scene = SceneDefinition(
        entities=(drop_scene().entities[0], *asset.entities), source_environment=asset.source
    )
    spec = mujoco.MjSpec()
    spec.option.timestep = 1 / 240
    add_world_geometry(spec, scene)
    probe = spec.worldbody.add_body(name="probe")
    probe.add_freejoint()
    clearance = probe.add_geom(
        name="clearance", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.35, 0.18, 0.18), mass=1
    )
    clearance_model = spec.compile()
    spec.delete(clearance)
    probe.add_geom(
        name="probe_sphere",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=(0.08, 0, 0),
        mass=1,
        friction=(0.8, 0.005, 0.0001),
    )
    model = spec.compile()
    results = []
    for spawn in asset.source.spawn_points:
        clearance_data = mujoco.MjData(clearance_model)
        clearance_data.qpos[:3] = spawn
        mujoco.mj_forward(clearance_model, clearance_data)
        clear = clearance_data.ncon == 0
        data = mujoco.MjData(model)
        data.qpos[:3] = spawn
        for _ in range(600):
            mujoco.mj_step(model, data)
        speed = float(np.linalg.norm(data.qvel[:3]))
        inside = all(
            asset.source.bounds[0][i] <= spawn[i] <= asset.source.bounds[1][i] for i in (0, 1)
        )
        passed = bool(
            clear
            and inside
            and np.isfinite(data.qpos).all()
            and data.ncon > 0
            and speed < 0.1
            and -32 < data.qpos[2] < spawn[2]
        )
        results.append(
            SpawnProbe(
                spawn=spawn,
                settled_position=tuple(data.qpos[:3]),
                speed=speed,
                contacts=data.ncon,
                passed=passed,
                message="Clear spawn and settled on physical support."
                if passed
                else "Spawn intersects geometry, lies outside the world, or has no stable floor.",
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
