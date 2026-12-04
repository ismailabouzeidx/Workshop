"""Train the built-in Go2 `walk` task from scratch, one seed at a time, through TrainingService,
wired as the editor wires it (mcp_server.project_runtime) but with no agent.

Usage: train_seeds.py OUT_DIR DEVICE SEED [SEED ...]
"""

import json
import sys
import time
from pathlib import Path
from uuid import uuid4

from workshop.contracts import Command
from workshop.external.service import EnvironmentService
from workshop.projects import create_project
from workshop.session import SimulationSession
from workshop.training.models import TrainingRequest
from workshop.training.report import curves
from workshop.training.service import TrainingService

out, device, seeds = Path(sys.argv[1]), sys.argv[2], [int(s) for s in sys.argv[3:]]
out.mkdir(parents=True, exist_ok=True)
summary = []
for seed in seeds:
    project = create_project(out, f"walk-seed-{seed}", "go2_check")
    session = SimulationSession(device, None, scene=project.document.scene, assets=project.assets())
    root = project.file.parent / ".workshop" / "training"
    environments = EnvironmentService(root.parent / "environments", assets=session.assets)
    service = TrainingService(root, environments=environments)
    try:
        snapshot = session.submit(Command.PREPARE).result(timeout=600)
        if snapshot.status == "running":
            snapshot = session.submit(Command.PAUSE).result(timeout=30)
        robot = next(e.id for e in snapshot.scene.entities if e.shape == "robot")
        request = TrainingRequest(seed=seed)  # defaults: 1500 iterations, 256 environments
        started = time.monotonic()
        job = service.start(request, snapshot, robot, uuid4())
        print(f"seed {seed}: job {job.id} on {job.device}, {request.iterations} it, "
              f"{request.num_envs} envs", flush=True)
        while service.get(job.id).active:
            time.sleep(10)
        job = service.get(job.id)
        minutes = (time.monotonic() - started) / 60
        evaluation = job.evaluation
        row = {
            "seed": seed,
            "job_id": str(job.id),
            "status": job.status,
            "message": job.message,
            "device": job.device,
            "iterations": job.iteration,
            "num_envs": request.num_envs,
            "wall_minutes": round(minutes, 2),
            "training_minutes": round(curves(Path(job.directory))[1] / 60, 2),
            "passed": evaluation.passed if evaluation else None,
            "survival": evaluation.survival_fraction if evaluation else None,
            "environments": evaluation.environments if evaluation else None,
            "measures": {k: m.value for k, m in evaluation.measures.items()} if evaluation else {},
            "checks": [c.model_dump(mode="json") for c in evaluation.checks] if evaluation else [],
            "baseline_measures": (
                {k: m.value for k, m in job.baseline.measures.items()} if job.baseline else {}
            ),
            "directory": job.directory,
            "versions": job.versions,
            "checkpoint_sha256": job.checkpoint_sha256,
        }
        summary.append(row)
        print(json.dumps({k: row[k] for k in ("seed", "status", "wall_minutes", "passed",
                                                "survival", "measures")}), flush=True)
    finally:
        service.close()
        session.close()
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
print("done", out / "summary.json")
