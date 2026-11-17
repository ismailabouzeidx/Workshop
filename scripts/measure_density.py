"""measure_density.py PHASE [SCALE] [ENVS]: what a dense world costs on this machine.

    prepare            convert the park's models once (kept beside the catalog's downloads)
    engine SCALE       build the physics and robot-camera world twice, as an edit does (the old
                       world stays while the new one builds), step the Go2, capture a camera
    render SCALE       compile the editor's model and draw Filament frames at 1280 x 720
    check SCALE        check_world's physics check
    train SCALE ENVS   a walk training environment: its build and steps per second

The park at scale 1: 150 trees, 60 shrubs, 1,000 flowers (the eight gazania members), 40 rocks
over 60 x 60 m around a Go2, as groups of copies with at most four collision hulls each (as
arranged models keep) and flowers without any (ground cover). One JSON line per run goes to
artifacts/density/results.jsonl with the process's peak memory and GPU memory. Run each phase
in its own process under a memory cap and the GPU lock; artifacts/density/run.sh does.
Run with the Workshop venv and PYTHONPATH=backend.
"""

import gc
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "density"
PROJECT = ROOT / "project"
SIDE = 60.0
# (asset, scale, triangles, member, label, copies at scale 1, spacing among its own kind,
# body radius others keep clear of, hulls kept)
KINDS = [
    ("tree_small_02", 1.7, 120_000, None, "tree", 150, 4.0, 0.5, 4),
    ("searsia_lucida", 1.0, 100_000, None, "shrub", 60, 2.5, 0.8, 4),
    *(("flower_gazania", 1.0, 250_000, m, "flower", 125, 0.25, 0.1, 0) for m in "abcdefgh"),
    ("boulder_01", 1.0, 15_000, None, "rock", 40, 3.0, 1.0, 4),
]


def memory():
    """This process's resident and peak memory, in MB."""
    status = Path("/proc/self/status").read_text()
    field = {
        line.split(":")[0]: int(line.split()[1]) // 1024
        for line in status.splitlines()
        if line.startswith(("VmRSS", "VmHWM"))
    }
    return field["VmRSS"], field["VmHWM"]


class GpuPeak(threading.Thread):
    """The most GPU memory this process held, sampled from nvidia-smi."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.running = 0, True

    def run(self):
        import os

        while self.running:
            query = "--query-compute-apps=pid,used_memory"
            out = subprocess.run(
                ["nvidia-smi", query, "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            ).stdout
            for line in out.strip().splitlines():
                pid, used = (part.strip() for part in line.split(","))
                if pid == str(os.getpid()):
                    self.peak = max(self.peak, int(used))
            time.sleep(0.25)


def project():
    from workshop.projects import create_project, open_project

    if (PROJECT / "project.workshop").is_file():
        return open_project(PROJECT)
    ROOT.mkdir(parents=True, exist_ok=True)
    return create_project(ROOT, "project", "go2_check")


def spread(count, spacing, body, label, rng, taken):
    """`count` points over the square: `spacing` from their own kind, their `body` clear of
    other kinds' bodies (flowers under a tree's crown, not in its trunk), and 3 m clear of
    the Go2 at the origin. `taken` holds every earlier point's (x, y), label and body."""
    found = []
    for _ in range(count * 60):
        if len(found) == count:
            break
        point = rng.uniform(-SIDE / 2, SIDE / 2, 2)
        if math.hypot(*point) < 3.0:
            continue
        if taken:
            points = np.array([t[0] for t in taken])
            need = np.array([spacing if t[1] == label else t[2] + body for t in taken])
            if np.any(np.hypot(*(points - point).T) < need):
                continue
        found.append(point)
        taken.append((point, label, body))
    return found


def park(scale):
    """The park at `scale` with its asset store."""
    from workshop.geometry import volume
    from workshop.scene import CameraDefinition, CopyPose
    from workshop.worlds.compose import model_entity

    base = project()
    store = base.assets()
    rng = np.random.default_rng(7)
    taken, entities = [], list(base.document.scene.entities)
    for index, (asset, size, triangles, member, label, count, spacing, body, hulls) in enumerate(
        KINDS
    ):
        entity, _ = model_entity(
            store,
            f"{label}_{index}",
            asset,
            (0.0, 0.0, 0.0),
            0.0,
            scale=size,
            triangles=triangles,
            member=member,
            label=label,
        )
        colliders = sorted(entity.mesh.colliders, key=volume, reverse=True)[:hulls]
        points = spread(max(1, round(count * scale)), spacing, body, label, rng, taken)
        copies = tuple(
            CopyPose(number=n + 1, position=(float(x), float(y), 0.0), yaw=float(yaw))
            for n, ((x, y), yaw) in enumerate(zip(points, rng.uniform(0, 360, len(points))))
        )
        entities.append(
            entity.model_copy(
                update={
                    "copies": copies,
                    "mesh": entity.mesh.model_copy(update={"colliders": tuple(colliders)}),
                }
            )
        )
    # Straight down from 40 m: the middle 46 m of the park.
    camera = CameraDefinition(
        id="park_cam", position=(0, 0, 40), quaternion=(1, 0, 0, 0), width=512, height=384
    )
    scene = base.document.scene.model_copy(
        update={"entities": tuple(entities), "cameras": (camera,)}
    )
    return scene, store


def describe(scene):
    from workshop.projects import geom_count
    from workshop.scene import expanded

    distinct, drawn = {}, 0
    for e in scene.entities:
        if e.mesh:
            for s in e.mesh.surfaces:
                distinct[s.mesh.sha256] = s.triangles
                drawn += s.triangles * max(len(e.copies), 1)
    return {
        "objects": len(expanded(scene.entities)),
        "estimated_shapes": geom_count(scene),
        "distinct_triangles": sum(distinct.values()),
        "drawn_triangles": drawn,
    }


def engine_phase(scene, store):
    import io

    from PIL import Image
    from workshop.engine import MjlabEngine

    found = {}
    started = time.time()
    first = MjlabEngine(scene, "cuda:0", 0.005, assets=store)
    first.warmup()
    found["build_s"] = round(time.time() - started, 1)
    found["after_build_mb"] = memory()[0]
    started = time.time()
    second = MjlabEngine(scene, "cuda:0", 0.005, assets=store)
    second.warmup()
    found["rebuild_s"] = round(time.time() - started, 1)
    found["both_alive_mb"] = memory()[0]
    first.close()
    del first
    gc.collect()
    model = second.sim.mj_model
    warp = second.sim.model
    found.update(
        ngeom=int(model.ngeom),
        nmesh=int(model.nmesh),
        nmeshface=int(model.nmeshface),
        collision_pairs=int(getattr(warp, "nxn_pairid_filtered").shape[0]),
        broadphase=str(getattr(warp.opt, "broadphase", "?")),
    )
    started = time.time()
    for _ in range(200):
        second.step()
    second.snapshot()
    found["step_ms"] = round(1000 * (time.time() - started) / 200, 2)
    second.capture_camera("park_cam")  # The first capture compiles the renderer's kernels.
    started = time.time()
    frame = second.capture_camera("park_cam")
    found["capture_s"] = round(time.time() - started, 2)
    values = np.asarray(Image.open(io.BytesIO(frame["segmentation_png"])))
    found["distinct_values"] = int(len(np.unique(values)))
    second.close()
    return found


def render_phase(scene, store):
    import mujoco
    from workshop.desktop.render_model import compile_render_model
    from workshop.filament import Frames, free_camera

    started = time.time()
    built = compile_render_model(scene, store)
    found = {"compile_s": round(time.time() - started, 1), "after_compile_mb": memory()[0]}
    data = mujoco.MjData(built.model)
    mujoco.mj_forward(built.model, data)
    frames = Frames(built.model)
    camera = free_camera(np.array([-25.0, -25.0, 8.0]), np.array([0.0, 0.0, 2.0]))
    times = []
    try:
        for _ in range(12):
            started = time.time()
            frames.render(data, camera, (1280, 720), fovy=60)
            times.append(time.time() - started)
    finally:
        frames.close()
    found["frame_ms"] = round(1000 * float(np.median(times[2:])), 1)
    return found


def check_phase(scene, store):
    from workshop.worlds.check import check

    started = time.time()
    report = check(scene)
    return {
        "check_s": round(time.time() - started, 1),
        "problems": len(report["problems"]),
        "budgets": report["budgets"],
    }


def train_phase(scene, store, envs):
    import torch
    from workshop.training import templates
    from workshop.training.bodies import plan
    from workshop.training.compile import compile_task, environment, fitted

    spec = fitted(templates.load("walk"), plan("unitree_go2"))
    started = time.time()
    cfg = compile_task(spec, asset_id="unitree_go2", num_envs=envs, seed=0, scene=scene)
    env = environment(cfg, "cuda:0")
    env.reset()
    found = {"build_s": round(time.time() - started, 1)}
    hold = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    with torch.inference_mode():
        for _ in range(10):
            env.step(hold)
        torch.cuda.synchronize()
        started = time.time()
        for _ in range(100):
            env.step(hold)
        torch.cuda.synchronize()
    seconds = time.time() - started
    found["env_steps_per_s"] = round(envs * 100 / seconds)
    env.close()
    return found


def prepare():
    from workshop.worlds.convert import convert

    for asset, size, triangles, member, *_ in KINDS:
        started = time.time()
        convert(asset, size, triangles=triangles, member=member)
        print(f"{asset} {member or ''}: {time.time() - started:.0f} s", flush=True)


def main():
    phase = sys.argv[1]
    if phase == "prepare":
        prepare()
        return
    scale = float(sys.argv[2])
    gpu = GpuPeak()
    gpu.start()
    scene, store = park(scale)
    found = {"phase": phase, "scale": scale, **describe(scene)}
    if phase == "engine":
        found.update(engine_phase(scene, store))
    elif phase == "render":
        found.update(render_phase(scene, store))
    elif phase == "check":
        found.update(check_phase(scene, store))
    elif phase == "train":
        found["envs"] = int(sys.argv[3])
        found.update(train_phase(scene, store, found["envs"]))
    else:
        raise SystemExit(__doc__)
    time.sleep(0.5)
    gpu.running = False
    found["peak_mb"] = memory()[1]
    found["gpu_peak_mb"] = gpu.peak
    line = json.dumps(found)
    print(line, flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "results.jsonl", "a") as results:
        results.write(line + "\n")


if __name__ == "__main__":
    main()
