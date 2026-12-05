"""Learning contracts, model fidelity, process ownership, and real GPU integration."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from test_agent import wait_for
from test_language_agent import ToolModel, call, language_request
from test_session import TestEngine, control
from workshop.agents.approval import APPROVE, REFUSE
from workshop.agents.environment import SessionEnvironment
from workshop.agents.runtime import AgentRuntime, describe_error
from workshop.contracts import SpawnRobot
from workshop.robots import robot_spec
from workshop.session import SimulationSession
from workshop.training import templates
from workshop.training.compile import compile_task
from workshop.training.models import TrainingRequest
from workshop.training.service import TrainingService, learning_progress
from workshop.training.task import go2_spec


def approve(question):
    return APPROVE


def world():
    session = SimulationSession(engine_factory=TestEngine)
    control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    return session


def test_progress_uses_learning_iterations_not_elapsed_seconds(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter

    with SummaryWriter(str(tmp_path)) as writer:
        writer.add_scalar("Perf/total_fps", 2000, 7)
        writer.add_scalar("Train/mean_reward/time", 12.5, 800)
        # A blown-up robot's diagnostics are NaN for one step; they are left out.
        writer.add_scalar("Metrics/slip_velocity_mean", float("nan"), 7)
    events = EventAccumulator(str(tmp_path)).Reload()
    metrics, iteration = learning_progress(events)
    assert iteration == 8
    assert metrics["Train/mean_reward/time"] == 12.5
    assert "Metrics/slip_velocity_mean" not in metrics


def test_a_failed_worker_names_its_error_and_what_to_do_about_memory(tmp_path):
    from workshop.training.service import failure

    log = tmp_path / "worker.log"
    log.write_text(
        "Traceback (most recent call last):\n"
        '  File "collision_convex.py", line 1320, in convex_narrowphase\n'
        "RuntimeError: Failed to allocate 2516582400 bytes on device 'cuda:0'\n"
    )
    message = failure(1, log, 4096)
    assert "RuntimeError: Failed to allocate 2516582400 bytes" in message
    assert "ran out of memory for 4096 environments; train fewer" in message
    log.write_text("ValueError: Unknown reward term 'reach'.\n")
    assert failure(1, log, 64) == (
        "Worker exited with code 1: ValueError: Unknown reward term 'reach'. "
        "worker.log has the details."
    )
    assert failure(-9, tmp_path / "missing.log", 64).startswith("Worker exited with code -9.")


def test_task_preserves_source_physics_and_names():
    source, task = robot_spec("unitree_go2").compile(), go2_spec().compile()
    for field in (
        "body_mass",
        "body_inertia",
        "jnt_range",
        "jnt_damping",
        "dof_armature",
        "actuator_gear",
        "actuator_ctrlrange",
    ):
        # MuJoCo exposes damping per DOF rather than joint.
        if field == "jnt_damping":
            field = "dof_damping"
        np.testing.assert_array_equal(getattr(source, field), getattr(task, field))
    assert task.nu == 12 and task.nbody == 14
    cfg = compile_task(templates.load("walk"), asset_id="unitree_go2", num_envs=32, seed=42)
    assert cfg.decimation * cfg.sim.mujoco.timestep == 0.02
    # The normalized action space respects the different hip/calf motor limits.
    assert cfg.actions["joint_pos"].scale["FL_hip_joint"] == pytest.approx(23.7 / (4 * 45))
    assert cfg.actions["joint_pos"].scale["FL_calf_joint"] == pytest.approx(45.43 / (4 * 45))
    assert cfg.commands["twist"].init_velocity_prob == 0
    assert cfg.scene.entities["robot"].articulation.actuators[0].stiffness == 45


@pytest.mark.parametrize(
    "arguments",
    [
        {"iterations": 0},
        {"iterations": 10001},
        {"num_envs": 8192},
        {"seed": -1},
        {"script": "arbitrary"},
    ],
)
def test_training_budget_and_extra_arguments_rejected(arguments):
    with pytest.raises(ValueError):
        TrainingRequest.model_validate(arguments)


@pytest.mark.parametrize("answer", [REFUSE, None])
def test_training_starts_only_once_the_person_approves_its_gpu_time(tmp_path, answer):
    """A refusal, or no answer, starts nothing; the model is told why and not to retry."""
    session = world()
    service = TrainingService(tmp_path / "runs", python="/bin/false")
    model = ToolModel(
        responses=[
            call("discover_tools"),
            call("start_training", {"iterations": 10, "num_envs": 32}),
            AIMessage(content="Training was not approved, so nothing trained."),
        ]
    )
    runtime = AgentRuntime(
        SessionEnvironment(session), model_factory=lambda: model, training=service
    )
    asked = []
    runtime.relay_question = lambda question: asked.append(question) or answer
    try:
        runtime.start(language_request(session, "teach the go2 to walk"))
        wait_for(lambda: not runtime.working, timeout=20)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert service.jobs() == ()
        (question,) = asked
        assert question.options == (APPROVE, REFUSE)
        assert "go2_1" in question.question and "h of GPU time" in question.question
        stage = next(s for s in record.stages if s.title == "start_training")
        reason = "refused" if answer else "gave no answer"
        assert stage.status == "rejected" and f"The person {reason}" in stage.message
        assert "Do not ask again" in stage.message
    finally:
        runtime.close()
        service.close()
        session.close()


def test_the_cpu_trains_only_a_small_check_of_the_loop_and_asks_only_for_that(tmp_path):
    """On the CPU the training tools are offered, a full-size job is refused before the person
    is asked to approve it, and a job within the CPU limit is approved and started."""
    from workshop.training.service import cpu_limit

    assert cpu_limit(TrainingRequest(), "cuda:0") is None
    assert cpu_limit(TrainingRequest(iterations=10, num_envs=32), "cpu") is None
    assert "20 iterations and 64 environments" in cpu_limit(TrainingRequest(), "cpu")
    assert cpu_limit(TrainingRequest(iterations=10, num_envs=128), "cpu")
    session = SimulationSession(engine_factory=TestEngine, device="cpu")
    control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    service = TrainingService(tmp_path / "runs", python="/bin/false")
    with pytest.raises(ValueError, match="limited to 20 iterations"):
        service.start(TrainingRequest(), session.snapshot(), "go2_1", uuid4())
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "training"}),
            call("start_training", {}),
            call("start_training", {"iterations": 10, "num_envs": 32}),
            AIMessage(content="Started a 10-iteration check of the training loop."),
        ]
    )
    runtime = AgentRuntime(
        SessionEnvironment(session), model_factory=lambda: model, training=service
    )
    asked = []
    runtime.relay_question = lambda question: asked.append(question) or APPROVE
    try:
        runtime.start(language_request(session, "check that training the go2 works"))
        wait_for(lambda: not runtime.working, timeout=20)
        record = runtime.snapshot()
        full, small = [s for s in record.stages if s.title == "start_training"]
        assert full.status == "rejected" and "limited to 20 iterations" in full.message
        assert small.status == "succeeded", small.message
        assert len(asked) == 1 and len(service.jobs()) == 1
    finally:
        runtime.close()
        service.close()
        session.close()


def test_mac_uses_metal_for_the_policy_and_records_cpu_physics(tmp_path, monkeypatch):
    from torch.backends import mps
    from workshop.training import service as training_service

    with monkeypatch.context() as detection:
        detection.setattr(training_service, "sys", SimpleNamespace(platform="darwin"))
        detection.setattr(mps, "is_available", lambda: False)
        assert training_service.policy_device_for("cpu") == "cpu"
        detection.setattr(mps, "is_available", lambda: True)
        assert training_service.policy_device_for("cuda:0") == "cuda:0"
        device = training_service.policy_device_for("cpu")
        assert device == "mps"
    monkeypatch.setattr(training_service, "policy_device_for", lambda _: device)

    session = SimulationSession(engine_factory=TestEngine, device="cpu")
    service = TrainingService(tmp_path / "runs", python="/bin/false")
    try:
        control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
        request = TrainingRequest(iterations=21, num_envs=32)
        job = service.start(request, session.snapshot(), "go2_1", uuid4())
        assert job.device == "cpu" and job.policy_device == "mps" and job.learning_device == "mps"
        manifest = json.loads((Path(job.directory) / "job.json").read_text())
        assert manifest["device"] == "cpu" and manifest["policy_device"] == "mps"
        manifest.pop("policy_device")
        assert type(job).model_validate(manifest).learning_device == "cpu"
    finally:
        service.close()
        session.close()


def test_language_training_discovery_start_and_cancel_own_process(tmp_path):
    session = world()
    # /bin/false deliberately exercises a real failing subprocess without GPU training.
    service = TrainingService(tmp_path / "runs", python="/bin/false")
    model = ToolModel(
        responses=[
            call("discover_tools"),
            call("observe"),
            call("start_training", {"iterations": 10, "num_envs": 32}),
            AIMessage(content="Training started; inspect its job status."),
        ]
    )
    runtime = AgentRuntime(
        SessionEnvironment(session), model_factory=lambda: model, training=service
    )
    runtime.relay_question = approve  # The person approves the GPU time.
    before = session.snapshot()
    try:
        runtime.start(language_request(session, "train a policy to teach the go2 to walk"))
        wait_for(lambda: not runtime.working, timeout=20)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert model.bindings[0] == ("discover_tools", "ask_user")
        assert "start_training" in model.bindings[1]
        discovered = {tool["name"] for tool in record.stages[0].result["tools"]}
        assert discovered == set(model.bindings[1])
        # The model reads which spec trained, not the whole spec.
        reply = next(s.result for s in record.stages if s.result and "spec_sha256" in s.result)
        assert "spec" not in reply and reply["spec_id"] == "walk"
        wait_for(lambda: not service.jobs()[0].active, timeout=20)
        job = service.jobs()[0]
        assert job.status == "failed" and job.evaluation is None
        assert service.preview(job.id) is None
        assert job.agent_run_id == record.id and job.scene_id == before.scene.id
        assert session.snapshot().scene == before.scene and session.snapshot().steps == before.steps
        # Its job finished, so the same run may train another attempt.
        again = service.start(job.request, session.snapshot(), "go2_1", record.id)
        assert again.id != job.id and again.agent_run_id == record.id
        wait_for(lambda: not service.get(again.id).active, timeout=20)
        restored = TrainingService(service.root)
        assert restored.get(job.id).status == "failed"
        restored.close()
    finally:
        runtime.close()
        service.close()
        session.close()


def test_training_runs_are_listed_briefly_and_not_reread_at_once(tmp_path):
    session = world()
    service = TrainingService(tmp_path / "runs", python="/bin/false")
    earlier = service.start(
        TrainingRequest(iterations=10, num_envs=32), session.snapshot(), "go2_1", uuid4()
    )
    wait_for(lambda: not service.get(earlier.id).active, timeout=20)
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "training"}),
            call("list_training_runs"),
            call("list_training_runs"),
            AIMessage(content="One earlier run failed."),
        ]
    )
    runtime = AgentRuntime(
        SessionEnvironment(session), model_factory=lambda: model, training=service
    )
    try:
        runtime.start(language_request(session, "what training has this robot had?"))
        wait_for(lambda: not runtime.working, timeout=20)
        stages = runtime.snapshot().stages
        listed = stages[1].result
        assert listed["jobs"] == [
            {
                "job_id": str(earlier.id),
                "task": "walk",
                "title": "Walk forward",
                "status": "failed",
                "iteration": 0,
                "iterations": 10,
                "passed": None,
                "continued_from": None,
                "created_at": earlier.created_at.isoformat(timespec="seconds"),
            }
        ]
        # Asking again at once cannot tell it anything new.
        assert stages[2].status == "rejected" and "just gave this answer" in stages[2].message
    finally:
        runtime.close()
        service.close()
        session.close()


@pytest.mark.failure("F27")
def test_the_same_setup_is_not_validated_twice_in_a_row(tmp_path):
    """A model once validated one setup 22 times; asking again at once is refused."""
    session = world()
    service = TrainingService(tmp_path / "runs", python="/bin/false")
    setup = {"task": "walk", "num_envs": 64, "iterations": 100}
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "training"}),
            call("validate_training", setup),
            call("validate_training", setup),
            AIMessage(content="The setup is valid."),
        ]
    )
    runtime = AgentRuntime(
        SessionEnvironment(session), model_factory=lambda: model, training=service
    )
    try:
        runtime.start(language_request(session, "Check this training setup."))
        wait_for(lambda: not runtime.working, timeout=20)
        stages = runtime.snapshot().stages
        assert stages[1].title == "validate_training" and stages[1].status == "succeeded"
        assert stages[2].status == "rejected" and "just gave this answer" in stages[2].message
    finally:
        runtime.close()
        service.close()
        session.close()


class JobModel(ToolModel):
    """Scripted calls whose job_id "JOB" becomes the job the run started last."""

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        result = await super()._agenerate(messages, stop, run_manager, **kwargs)
        started = [
            json.loads(m.content)["id"]
            for m in messages
            if isinstance(m, ToolMessage) and m.name == "start_training" and m.status != "error"
        ]
        for generation in result.generations:
            calls = [
                {
                    **c,
                    "args": {
                        k: started[-1] if v == "JOB" and started else v
                        for k, v in c["args"].items()
                    },
                }
                for c in generation.message.tool_calls
            ]
            generation.message = generation.message.model_copy(update={"tool_calls": calls})
        return result


def slow_worker(folder, seconds):
    """A stand-in for the training worker that runs `seconds`, then fails."""
    script = folder / "slow-worker"
    script.write_text(f"#!/bin/sh\nsleep {seconds}\nexit 1\n")
    script.chmod(0o755)
    return str(script)


def test_the_agent_waits_for_training_reads_the_report_and_tries_again(tmp_path):
    session = world()
    service = TrainingService(tmp_path / "runs", python=slow_worker(tmp_path, 2))
    attempt = {"iterations": 10, "num_envs": 32}
    model = JobModel(
        responses=[
            call("discover_tools"),
            call("start_training", attempt),
            call("observe"),
            call("wait_for_training", {"job_id": "JOB"}),
            call("start_training", {**attempt, "seed": 7}),
            call("wait_for_training", {"job_id": "JOB"}),
            AIMessage(content="Neither attempt trained: the worker exited each time."),
        ]
    )
    runtime = AgentRuntime(
        SessionEnvironment(session), model_factory=lambda: model, training=service
    )
    asked = []
    # The person approves the request's GPU time once; the second attempt is covered.
    runtime.relay_question = lambda question: asked.append(question) or APPROVE
    try:
        runtime.start(language_request(session, "teach the go2 to walk"))
        wait_for(lambda: not runtime.working, timeout=60)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert "2 training attempts: none passed its evaluation" in record.message
        assert len(asked) == 1
        # While a job trains, the model can only wait on it, read it or stop it.
        assert set(model.bindings[2]) == {
            "wait_for_training",
            "training_report",
            "training_status",
            "cancel_training",
        }
        stages = record.stages
        assert stages[2].status == "rejected" and "is running" in stages[2].message
        first = stages[3].result
        assert first["status"] == "failed" and first["progress"]["iterations"] == 10
        assert first["budget"]["hours"] == 3.0 and first["budget"]["attempts"] == 1
        assert first["budget"]["remaining_minutes"] > 179
        # Once it had finished, the next attempt could start.
        assert stages[5].result["budget"]["attempts"] == 2
        jobs = service.jobs()
        assert len(jobs) == 2 and {j.agent_run_id for j in jobs} == {record.id}
        assert {j.request.seed for j in jobs} == {42, 7}
    finally:
        runtime.close()
        service.close()
        session.close()


def test_training_stops_when_the_requests_budget_runs_out(tmp_path):
    session = world()
    service = TrainingService(tmp_path / "runs", python=slow_worker(tmp_path, 30))
    attempt = {"iterations": 10, "num_envs": 32}
    model = JobModel(
        responses=[
            call("discover_tools"),
            call("start_training", attempt),
            call("wait_for_training", {"job_id": "JOB"}),
            call("start_training", attempt),
            AIMessage(content="The budget ran out before training finished."),
        ]
    )
    runtime = AgentRuntime(
        SessionEnvironment(session), model_factory=lambda: model, training=service
    )
    runtime.relay_question = approve  # The person approves the GPU time.
    try:
        # 1.8 seconds of training for the whole request.
        request = language_request(session, "teach the go2 to walk")
        runtime.start(request.model_copy(update={"training_hours": 0.0005}))
        wait_for(lambda: not runtime.working, timeout=60)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        waited = record.stages[2].result
        assert waited["status"] == "cancelled" and "budget ran out" in waited["note"]
        assert waited["budget"]["remaining_minutes"] == 0
        assert record.stages[3].status == "rejected"
        assert "training budget of 0.0005 h is used up" in record.stages[3].message
        assert len(service.jobs()) == 1
    finally:
        runtime.close()
        service.close()
        session.close()


def test_robots_and_task_objects_start_on_the_floor_beneath_them():
    from workshop.contracts import AddObject
    from workshop.training import bodies
    from workshop.training.compile import object_definitions, standing
    from workshop.training.floors import floor_under

    session = world()
    try:
        robot = next(e for e in session.snapshot().scene.entities if e.id == "go2_1")
        x, y = robot.position[:2]
        # A 5 cm stage, turned 30° about the vertical, under the robot and its ball.
        stage = dict(
            id="stage",
            shape="box",
            size=(3, 2, 0.05),
            position=(x + 0.5, y, 0.025),
            quaternion=(0.9659, 0, 0, 0.2588),
        )
        control(session, AddObject(scene_version=session.snapshot().scene.version, **stage))
        request = TrainingRequest(task="push-ball")
        scene, _ = TrainingService.validate(request, session.snapshot(), "go2_1")
    finally:
        session.close()
    start = next(e for e in scene.entities if e.id == "go2_1").position
    assert start[2] == pytest.approx(0.05 + standing(bodies.plan("unitree_go2")))
    ball = object_definitions(templates.for_request(request, scene), scene)["ball"]
    assert ball.position[2] == pytest.approx(0.05 + 0.1)
    # Off the stage, and under a post or a tabletop, the floor is the ground.
    stage_entity = next(e for e in scene.entities if e.id == "stage")
    assert floor_under(scene, x + 3, y + 3) == 0
    post = stage_entity.model_copy(update={"size": (0.1, 0.1, 1.2), "position": (x, y, 0.6)})
    table = stage_entity.model_copy(update={"size": (1, 1, 0.05), "position": (x, y, 0.7)})
    for other in (post, table):
        assert floor_under(scene.model_copy(update={"entities": (other,)}), x, y) == 0


def test_an_attempt_continues_an_earlier_policy_only_where_it_fits(tmp_path):
    session = world()
    service = TrainingService(tmp_path / "runs", python="/bin/false")
    try:
        first = service.start(
            TrainingRequest(iterations=10, num_envs=32), session.snapshot(), "go2_1", uuid4()
        )
        wait_for(lambda: not service.get(first.id).active, timeout=20)
        follow = TrainingRequest(iterations=10, num_envs=32, continue_from=first.id)
        with pytest.raises(ValueError, match="saved no checkpoint to continue from"):
            service.start(follow, session.snapshot(), "go2_1", uuid4())
        # A cancelled job continues from its last checkpoint.
        for iteration in (5, 10):
            (Path(first.directory) / f"model_{iteration}.pt").write_bytes(b"%d" % iteration)
        job = service.start(follow, session.snapshot(), "go2_1", uuid4())
        assert job.start_checkpoint == str(Path(first.directory) / "model_10.pt")
        assert job.start_checkpoint_sha256 == hashlib.sha256(b"10").hexdigest()
        wait_for(lambda: not service.get(job.id).active, timeout=20)
        # The ball's task senses the ball: the walking policy's networks cannot take it.
        sensing = TrainingRequest(task="push-ball", continue_from=first.id)
        with pytest.raises(ValueError, match="changes observation group 'actor'"):
            service.start(sensing, session.snapshot(), "go2_1", uuid4())
        # The term name stays the same but its underlying sensor has changed.
        changed_scan = follow.model_copy(
            update={
                "spec": {
                    "extends": "walk",
                    "sensors": {"foot_height_scan": {"max_distance": 2.0}},
                }
            }
        )
        with pytest.raises(ValueError, match="observed sensor 'foot_height_scan'"):
            service.start(changed_scan, session.snapshot(), "go2_1", uuid4())
        with pytest.raises(ValueError, match="Unknown training job"):
            service.start(
                TrainingRequest(continue_from=uuid4()), session.snapshot(), "go2_1", uuid4()
            )
    finally:
        service.close()
        session.close()


def test_training_rejects_incompatible_world_before_launch(tmp_path):
    service = TrainingService(tmp_path / "runs")
    session = world()
    try:
        snapshot = session.snapshot().model_copy(update={"device": "cpu"})
        with pytest.raises(ValueError, match="CUDA"):
            service.start(TrainingRequest(), snapshot, "go2_1", uuid4())
        with pytest.raises(ValueError, match="Training needs a selected robot on mjlab"):
            service.start(TrainingRequest(), session.snapshot(), "cube", uuid4())
        assert not service.jobs() and not service.root.exists()
    finally:
        service.close()
        session.close()


def test_training_refuses_a_slab_too_thin_to_stand_apart_from_the_ground():
    from workshop.contracts import AddObject
    from workshop.training.floors import thin_slabs

    session = world()
    try:
        # The agent's football pitch: feet sink 13 mm, through it into the ground.
        version = session.snapshot().scene.version
        pitch = dict(id="pitch", shape="box", size=(16, 10, 0.004), position=(0.5, 1.5, 0.002))
        control(session, AddObject(scene_version=version, mass=0, **pitch))
        with pytest.raises(ValueError, match="'pitch' lies on the ground and is only 4 mm thick"):
            TrainingService.validate(TrainingRequest(), session.snapshot(), "go2_1")
        scene = session.snapshot().scene
    finally:
        session.close()
    box = next(e for e in scene.entities if e.id == "pitch")
    on_edge = box.model_copy(
        update={"size": (1, 1, 0.02), "position": (0, 0, 0.5), "quaternion": (0.7071, 0.7071, 0, 0)}
    )
    kept = [
        box.model_copy(update={"id": "mat", "size": (2, 2, 0.03), "position": (0, 0, 0.015)}),
        box.model_copy(update={"id": "post", "size": (0.1, 0.1, 1.2), "position": (3, 0, 0.6)}),
        box.model_copy(update={"id": "tabletop", "size": (1, 1, 0.01), "position": (0, 0, 0.7)}),
        on_edge.model_copy(update={"id": "board"}),
        box.model_copy(update={"id": "crate", "mass": 0.5}),
    ]
    assert thin_slabs(scene.model_copy(update={"entities": tuple(kept)})) == []
    # The same board laid flat on the ground is a slab, and so is a line painted as a
    # 4 mm box on a 4 cm pitch: feet would stand on both.
    flat = on_edge.model_copy(
        update={"id": "tile", "position": (0, 0, 0.01), "quaternion": (1, 0, 0, 0)}
    )
    pitch = flat.model_copy(
        update={"id": "pitch", "size": (18, 10, 0.04), "position": (0, 0, 0.02)}
    )
    line = flat.model_copy(
        update={"id": "line", "size": (0.1, 10, 0.004), "position": (2, 0, 0.042)}
    )
    slabs = thin_slabs(scene.model_copy(update={"entities": (flat, pitch, line)}))
    assert slabs == [("tile", "the ground", 0.02), ("line", "'pitch'", pytest.approx(0.004))]


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1" or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires CUDA training",
)
def test_real_training_job_checkpoint_evaluation_and_cancellation(tmp_path):
    session = world()
    service = TrainingService(tmp_path / "runs", python=sys.executable)
    try:
        job = service.start(
            TrainingRequest(iterations=10, num_envs=32), session.snapshot(), "go2_1", uuid4()
        )
        wait_for(lambda: not service.get(job.id).active, timeout=240)
        job = service.get(job.id)
        assert job.status == "succeeded", (
            job.message + "\n" + (Path(job.directory) / "worker.log").read_text()[-2000:]
        )
        assert job.iteration == 10 and job.checkpoint
        # Solver iterations are capped by design; a print at every capped step filled logs.
        assert "iterations limit reached" not in (Path(job.directory) / "worker.log").read_text()
        assert job.evaluation and job.baseline and not job.evaluation.passed
        assert job.evaluation.seconds == 20 and job.evaluation.environments == 8
        directory = Path(job.directory)
        preview = service.preview(job.id)
        assert preview.job_id == job.id
        assert 1 <= preview.iteration <= 10 and 0 < preview.step <= 240
        assert preview.time == pytest.approx(preview.step * 0.02)
        assert np.isfinite(preview.position).all()
        assert len(preview.joints) == 12 and len(preview.bodies) == 13
        assert (directory / "preview.json").stat().st_size < 65536
        original = (directory / "preview.json").read_text()
        other_job = preview.model_copy(update={"job_id": uuid4()})
        (directory / "preview.json").write_text(other_job.model_dump_json())
        with pytest.raises(ValueError, match="another job"):
            service.preview(job.id)
        invalid = json.loads(original)
        invalid["joints"][0]["position"] = float("nan")
        (directory / "preview.json").write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            service.preview(job.id)
        (directory / "preview.json").write_bytes(b" " * 65537)
        with pytest.raises(ValueError, match="viewing limit"):
            service.preview(job.id)
        (directory / "preview.json").write_text(original)
        # The recent motion a picture of training in progress is drawn from.
        recent = json.loads((directory / "recent.json").read_text())["samples"]
        assert 1 <= len(recent) <= 48
        assert recent[-1]["time"] - recent[0]["time"] <= 12.0
        # And its close-up: every control step of one simulated second.
        burst = json.loads((directory / "burst.json").read_text())["samples"]
        assert [s["step"] - burst[0]["step"] for s in burst] == list(range(50))
        assert (
            hashlib.sha256((directory / "initial.pt").read_bytes()).digest()
            != hashlib.sha256(Path(job.checkpoint).read_bytes()).digest()
        )
        rollout = json.loads((directory / "rollout.json").read_text())
        assert len(rollout["frames"]) == 1000
        # The learned policy's evaluation is filmed at 50 fps, one frame per control
        # step, so a policy vibrating at half the control rate cannot hide.
        import imageio_ffmpeg

        assert job.video == str(directory / "evaluation.mp4")
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(job.video)
        assert frames == 1000 and seconds == pytest.approx(20, abs=0.1)
        assert not (directory / "evaluation.partial.mp4").exists()
        assert len(rollout["frames"][-1]["joints"]) == 12
        assert len(rollout["frames"][-1]["bodies"]) == 13
        assert all(np.isfinite(frame["position"]).all() for frame in rollout["frames"])
        assert job.metrics and session.snapshot().steps == 0
        previous_process = service._process
        next_job = service.start(
            TrainingRequest(iterations=100), session.snapshot(), "go2_1", uuid4()
        )
        with pytest.raises(ValueError, match=f"{next_job.id} is already running"):
            service.start(TrainingRequest(), session.snapshot(), "go2_1", uuid4())
        wait_for(lambda: service._process is not previous_process, timeout=10)
        process = service._process
        service.cancel(next_job.id)
        wait_for(lambda: process.poll() is not None, timeout=10)
        assert service.get(next_job.id).status == "cancelled"
        assert service.get(job.id).evaluation == job.evaluation
    finally:
        service.close()
        session.close()


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1" or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires CUDA training",
)
def test_a_real_job_continues_from_an_earlier_jobs_policy(tmp_path):
    import torch

    session = world()
    service = TrainingService(tmp_path / "runs", python=sys.executable)
    budget = dict(iterations=10, num_envs=32)
    try:
        first = service.start(TrainingRequest(**budget), session.snapshot(), "go2_1", uuid4())
        wait_for(lambda: not service.get(first.id).active, timeout=240)
        assert service.get(first.id).status == "succeeded"
        follow = TrainingRequest(**budget, continue_from=first.id)
        second = service.start(follow, session.snapshot(), "go2_1", uuid4())
        wait_for(lambda: not service.get(second.id).active, timeout=240)
        second = service.get(second.id)
        log = (Path(second.directory) / "worker.log").read_text()[-2000:]
        assert second.status == "succeeded", second.message + "\n" + log
        # It counted its own ten iterations, starting from the first job's networks.
        assert second.iteration == 10
        ended = torch.load(Path(first.directory) / "policy.pt", weights_only=False)
        began = torch.load(Path(second.directory) / "initial.pt", weights_only=False)
        for part in ("actor_state_dict", "critic_state_dict"):
            for name, weights in ended[part].items():
                assert torch.equal(began[part][name], weights), (part, name)
        assert began["iter"] == 0
        # Its baseline is the policy it started from.
        assert second.baseline.measures.keys() == service.get(first.id).evaluation.measures.keys()
    finally:
        service.close()
        session.close()


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1" or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires CUDA physics",
)
def test_preflight_steps_the_real_task_and_reports_problems(tmp_path):
    session = world()
    service = TrainingService(tmp_path / "runs", python=sys.executable)
    try:
        snapshot = session.snapshot()
        report = service.preflight(TrainingRequest(), snapshot, "go2_1")
        assert report.passed and not report.problems and report.spec_id == "walk"
        assert report.actions == 12 and report.observations["actor"] == 48
        names = {(term.kind, term.name) for term in report.terms}
        assert {("reward", "upright"), ("termination", "fell_over")} <= names
        assert ("observation", "actor/joint_pos") in names
        height = next(t for t in report.terms if (t.kind, t.name) == ("measure", "body_height"))
        assert 0.2 < height.mean < 0.4
        broken = templates.resolve(
            {
                "extends": "walk",
                "id": "broken",
                "title": "Broken",
                "rewards": {"nan": {"expression": "log(base.height - 1)", "weight": 1.0}},
                "terminations": {"always": {"expression": "base.height > 0"}},
            }
        )
        report = service.preflight(TrainingRequest(), snapshot, "go2_1", spec=broken)
        assert not report.passed
        assert any(p.startswith("reward nan is not finite") for p in report.problems)
        ended = next(p for p in report.problems if p.startswith("Termination always ended"))
        # It ends on the first step, so the report says so.
        assert float(re.search(r"each within ([\d.]+) s", ended).group(1)) <= 0.05
        unbuildable = templates.resolve(
            {
                "extends": "walk",
                "id": "unbuildable",
                "title": "Unbuildable",
                "rewards": {"upright": {"params": {"std": "wide"}}},
            }
        )
        with pytest.raises(ValueError, match="could not be built and stepped: TypeError"):
            service.preflight(TrainingRequest(), snapshot, "go2_1", spec=unbuildable)
        assert not service.jobs() and not service.root.exists()
    finally:
        service.close()
        session.close()


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1" or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires CUDA physics",
)
def test_jobs_print_overflows_but_not_every_capped_solver_step():
    import torch
    from mujoco_warp import OverflowType
    from workshop.training.compile import environment

    cfg = compile_task(templates.load("walk"), asset_id="unitree_go2", num_envs=4, seed=0)
    env = environment(cfg, "cuda:0")
    try:
        flags = env.sim.wp_model.opt.warn_overflow
        assert not flags & (OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS)
        # Dropped contacts or constraints still say so.
        assert flags & OverflowType.NEFC and flags & OverflowType.NARROWPHASE
        env.reset()
        hold = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        for _ in range(5):
            env.step(hold)  # The step graph captured again still runs.
        assert torch.isfinite(env.scene["robot"].data.root_link_pos_w).all()
    finally:
        env.close()


def test_previews_fit_any_robot_within_their_viewing_limits():
    from workshop.training.models import TrainingPreview

    def preview(joints, bodies, contacts=()):
        return {
            "job_id": str(uuid4()),
            "published_at": 1.0,
            "step": 1,
            "iteration": 1,
            "episode": 0,
            "time": 0.02,
            "position": (0, 0, 0.5),
            "quaternion": (1, 0, 0, 0),
            "joints": [{"name": f"j{i}", "position": 0.0, "velocity": 0.0} for i in range(joints)],
            "bodies": [
                {"name": f"b{i}", "position": (0, 0, 0), "quaternion": (1, 0, 0, 0)}
                for i in range(bodies)
            ],
            "forward_velocity": 0.0,
            "foot_contacts": contacts,
        }

    arm = TrainingPreview.model_validate(preview(7, 8))
    assert arm.foot_contacts == () and len(arm.joints) == 7
    humanoid = TrainingPreview.model_validate(preview(29, 30, (True, False)))
    assert humanoid.foot_contacts == (True, False)
    pushing = preview(12, 13)
    pushing["objects"] = [{"id": "ball", "position": (1, 0, 0.1), "quaternion": (1, 0, 0, 0)}]
    assert TrainingPreview.model_validate(pushing).objects[0].id == "ball"
    with pytest.raises(ValueError):
        TrainingPreview.model_validate(preview(65, 8))


def test_language_custom_task_is_looked_up_validated_and_started(tmp_path):
    session = world()
    # /bin/false: the job is accepted and recorded, without GPU training.
    service = TrainingService(tmp_path / "runs", python="/bin/false")
    custom = {
        "extends": "walk",
        "id": "walk-tall",
        "title": "Walk tall",
        "rewards": {"tall": {"expression": "clamp(base.height / 0.3, 0, 1)", "weight": 0.5}},
    }
    misnamed = {**custom, "rewards": {"tall": {"term": "velocity.stand_tall", "weight": 1.0}}}
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "training"}),
            call("list_training_tasks"),
            call("list_training_terms", {"kind": "reward", "query": "upright"}),
            call("describe_training_task", {"task": "walk"}),
            call("validate_training", {"spec": misnamed}),
            call("validate_training", {"spec": custom, "iterations": 10, "num_envs": 32}),
            call("start_training", {"spec": custom, "iterations": 10, "num_envs": 32}),
            AIMessage(content="Started the walk-tall task."),
        ]
    )
    runtime = AgentRuntime(
        SessionEnvironment(session), model_factory=lambda: model, training=service
    )
    runtime.relay_question = approve  # The person approves the GPU time.
    try:
        runtime.start(language_request(session, "teach the go2 to walk tall"))
        wait_for(lambda: not runtime.working, timeout=30)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert {"describe_training_task", "list_training_terms", "preflight_training"} <= set(
            model.bindings[1]
        )
        stages = record.stages
        tasks = {task["task"]: task for task in stages[1].result["tasks"]}
        choices = stages[1].result["selected_robot"]
        assert choices["asset_id"] == "unitree_go2" and "walk" in choices["tasks_here"]
        assert "joint-pose" not in choices["tasks_here"]
        sensing = stages[1].result["training_sensors"]
        assert sensing["lidar"]["beams"] == 360 and "touch" in sensing["sensor_types"]
        assert {"walk", "turn", "stairs"} <= set(tasks)
        # What passing needs reads in each measure's unit, so "2" is not taken for meters.
        assert "Ascent ≥ 2 steps" in tasks["stairs"]["passes_when"]
        assert "survival ≥ 0.875" in tasks["stairs"]["passes_when"]
        assert stages[2].result["terms"][0]["name"] == "velocity.upright"
        assert 'joint.pos["FL_.*"]' in stages[2].result["expressions"]
        assert stages[3].result["id"] == "walk" and "upright" in stages[3].result["rewards"]
        assert stages[4].status == "rejected"
        assert "No term 'velocity.stand_tall' in the catalog" in stages[4].message
        assert stages[5].result["task"]["task"] == "walk-tall"
        assert "tall" in stages[5].result["task"]["rewards"]
        # Bounds named after body parts read as this robot's own numbers.
        passes = stages[5].result["task"]["passes_when"]
        assert any(p.startswith("Body height ≥ 0.") for p in passes), passes
        # The job's scenes are summed up, not repeated in full.
        assert stages[6].result["training_scene"]["objects"] == len(job_scene_entities(service))
        job = service.jobs()[0]
        assert job.spec.id == "walk-tall" and job.spec.rewards["tall"].weight == 0.5
        assert job.request.spec == custom and job.spec_sha256 == job.spec.sha256
    finally:
        runtime.close()
        service.close()
        session.close()


def job_scene_entities(service):
    return service.jobs()[0].training_scene.entities


def test_custom_specs_are_checked_when_requested():
    with pytest.raises(ValueError, match="custom task spec is invalid: .*not a built-in task"):
        TrainingRequest(spec={"extends": "fly", "id": "x", "title": "X"})
    with pytest.raises(ValueError, match="at most 64 KB"):
        TrainingRequest(spec={"extends": "walk", "description": "x" * 70000})
    request = TrainingRequest(spec={"extends": "turn", "id": "turn-left", "title": "Turn left"})
    assert templates.for_request(request, None).id == "turn-left"
    # A model's usual slip: what passing needs, written next to evaluation, not in it.
    stray = {"extends": "push-ball", "requirements": [{"measure": "survival", "at_least": 0.9}]}
    with pytest.raises(ValueError) as error:
        TrainingRequest(spec=stray)
    assert "Write requirements inside evaluation, as evaluation.requirements" in str(error.value)
    # The agent reads each problem where it is, without Pydantic's documentation links.
    with pytest.raises(ValueError) as error:
        TrainingRequest(spec={"extends": "walk", "evaluation": {"measures": {"far": {}}}})
    message = describe_error(error.value)
    assert "evaluation.measures.far.title: Field required" in message
    assert "errors.pydantic.dev" not in message


def test_video_captions_keep_the_frame():
    from workshop.training.video import caption

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    captioned = caption(frame, "Jump in place · 3.0 s")
    assert captioned.shape == frame.shape and captioned.dtype == np.uint8
    assert captioned[:80, :400].any() and not captioned[200:].any()


def test_video_floor_lines_stay_fixed_to_the_world():
    from workshop.training.video import grid

    # A line connector's position is where it starts.
    starts = [line.pos.copy() for line in grid(np.array([0.3, 0.2, 0.3]))]
    assert len(starts) == 50 and all(abs(s[2] - 0.003) < 1e-6 for s in starts)
    # Lines across the walking direction sit every half meter whatever the camera
    # follows, so a walking robot is seen passing them. The rest start 6 m behind.
    across = sorted({round(float(s[0]), 4) for s in starts} - {-5.7})
    assert across == pytest.approx([x / 2 for x in range(-12, 13)])


def test_training_starts_robots_facing_plus_x_with_their_own_roll_and_pitch():
    import math

    from workshop.training.service import facing_x

    assert facing_x((0, 0, 0, 1)) == pytest.approx((1, 0, 0, 0))  # Turned around.
    assert facing_x((math.cos(0.4), 0, 0, math.sin(0.4))) == pytest.approx((1, 0, 0, 0))
    rolled = (math.cos(0.1), math.sin(0.1), 0, 0)
    assert facing_x(rolled) == pytest.approx(rolled)


def test_a_finished_jobs_rollout_reaches_the_model_as_two_pictures(tmp_path):
    """The evaluation video becomes twelve frames spread over the test and twelve over
    its middle second, each tiled in one JPEG that the model's next call carries; a job
    without a video adds nothing."""
    from io import BytesIO
    from types import SimpleNamespace

    import mediapy
    from PIL import Image
    from workshop.agents.language import LanguageTools
    from workshop.training.video import NAME

    # 20 s at 10 fps, each frame brighter than the last.
    frames = np.zeros((200, 72, 128, 3), dtype=np.uint8)
    frames[..., 0] = np.linspace(0, 255, 200, dtype=np.uint8)[:, None, None]
    mediapy.write_video(tmp_path / NAME, frames, fps=10)
    session = world()
    try:
        tools = LanguageTools(AgentRuntime(SessionEnvironment(session)))
        job = SimpleNamespace(
            id="job", task="walk", spec=templates.load("walk"), directory=str(tmp_path)
        )
        assert tools.queue_rollout(job)
        message = tools.pending_message
        assert "first of 8 test robots over 20 s" in message.content[0]["text"]
        assert "its middle second at about 12 per second" in message.content[0]["text"]
        import base64

        sheets = []
        for block in message.content[1:]:
            header, data = block["image_url"]["url"].split(",", 1)
            assert header == "data:image/jpeg;base64"
            sheets.append(np.asarray(Image.open(BytesIO(base64.b64decode(data)))))
        overview, close = sheets
        # Four frames 400 px wide in three rows, each kept to an even height.
        assert overview.shape[:2] == close.shape[:2] == (3 * 226, 4 * 400)
        first, last = overview[:226, :400, 0].mean(), overview[452:, 1200:, 0].mean()
        assert first < 40 and last > 200  # The overview spans the whole test.
        first, last = close[:226, :400, 0].mean(), close[452:, 1200:, 0].mean()
        assert 110 < first < last < 150  # The close-up is one second from the middle.
        tools.pending_message = None
        empty = SimpleNamespace(**{**vars(job), "directory": str(tmp_path / "none")})
        assert not tools.queue_rollout(empty) and tools.pending_message is None
    finally:
        session.close()


def preview_sample(step, joints=12, bodies=13):
    """A training preview of environment 0 at `step`, 0.02 s apart."""
    return {
        "job_id": str(uuid4()),
        "published_at": 1.0,
        "step": step,
        "iteration": (step - 1) // 24 + 1,
        "episode": step // 500,
        "time": round(step * 0.02, 6),
        "position": (0, 0, 0.3),
        "quaternion": (1, 0, 0, 0),
        "joints": [{"name": f"j{i}", "position": 0.0, "velocity": 0.0} for i in range(joints)],
        "bodies": [
            {"name": f"b{i}", "position": (0, 0, 0), "quaternion": (1, 0, 0, 0)}
            for i in range(bodies)
        ],
        "forward_velocity": 0.0,
    }


def test_the_preview_writer_keeps_the_robots_last_seconds_of_motion(tmp_path, monkeypatch):
    from workshop.training import preview
    from workshop.training.models import TrainingPreview

    monkeypatch.setattr(preview, "RECENT_EVERY", 0.0)
    writer = preview.LatestPreviewWriter(tmp_path / "preview.json")
    try:
        # 40 s of simulated time: only the last 12 s are kept, thinned to 48 samples.
        for step in range(1, 2001):
            writer._keep(TrainingPreview.model_validate(preview_sample(step)))
    finally:
        writer.close()
    saved = json.loads((tmp_path / "recent.json").read_text())["samples"]
    times = [sample["time"] for sample in saved]
    assert len(saved) == 48 and times == sorted(times)
    assert times[-1] == 40.0 and times[0] == pytest.approx(28.0, abs=0.02)
    # A close-up burst is written whole, beside it.
    writer = preview.LatestPreviewWriter(tmp_path / "preview.json")
    try:
        burst = [TrainingPreview.model_validate(preview_sample(step)) for step in range(1, 51)]
        writer.submit_burst(burst)
    finally:
        writer.close()
    saved = json.loads((tmp_path / "burst.json").read_text())["samples"]
    assert [sample["step"] for sample in saved] == list(range(1, 51))


def test_a_running_jobs_picture_is_drawn_fresh_in_its_own_process(tmp_path, monkeypatch):
    from types import SimpleNamespace

    directory = tmp_path / "job"
    directory.mkdir()
    (directory / "job.json").write_text("{}")
    # A stand-in interpreter for `python -m workshop.training.video MANIFEST`.
    drawing = tmp_path / "drawing"
    drawing.write_text(
        '#!/bin/sh\ncd "$(dirname "$3")"\nprintf JPEG > progress.jpg\n'
        "[ -e burst.json ] && printf CLOSE > progress-closeup.jpg\nexit 0\n"
    )
    failing = tmp_path / "failing"
    failing.write_text("#!/bin/sh\nexit 1\n")
    for script in (drawing, failing):
        script.chmod(0o755)
    service = TrainingService(tmp_path / "runs", python=str(drawing))
    job = SimpleNamespace(status="training", directory=str(directory))
    monkeypatch.setattr(service, "get", lambda job_id: job)
    try:
        assert service.progress_frames("job") is None  # No motion published yet.
        samples = {"samples": [{"iteration": 3}, {"iteration": 7}]}
        (directory / "recent.json").write_text(json.dumps(samples))
        assert service.progress_frames("job") == (b"JPEG", None, 7)
        (directory / "burst.json").write_text(json.dumps(samples))
        assert service.progress_frames("job") == (b"JPEG", b"CLOSE", 7)
        # A picture from an earlier call is never returned for a failed one.
        service.python = str(failing)
        assert service.progress_frames("job") is None
        assert not (directory / "progress.jpg").exists()
        assert not (directory / "progress-closeup.jpg").exists()
        service.python, job.status = str(drawing), "succeeded"
        assert service.progress_frames("job") is None
    finally:
        service.close()


def test_a_report_on_a_running_job_shows_the_model_its_robot(tmp_path):
    from types import SimpleNamespace

    from workshop.agents.language import LanguageTools

    session = world()
    try:
        drawn = {"job": (b"\xff\xd8 sheet", b"\xff\xd8 close", 7)}
        training = SimpleNamespace(progress_frames=lambda job_id: drawn.get(job_id))
        tools = LanguageTools(AgentRuntime(SessionEnvironment(session), training=training))
        job = SimpleNamespace(id="job", request=SimpleNamespace(iterations=100))
        assert tools.queue_progress(job)
        message = tools.pending_message
        assert "at iteration 7 of 100" in message.content[0]["text"]
        assert "cancel the job and change the task now" in message.content[0]["text"]
        assert "its latest second at about 12 per second" in message.content[0]["text"]
        assert [block["type"] for block in message.content] == ["text", "image_url", "image_url"]
        assert message.content[2]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        tools.pending_message = None
        assert not tools.queue_progress(SimpleNamespace(**{**vars(job), "id": "young"}))
        assert tools.pending_message is None
    finally:
        session.close()


def test_videos_film_the_robot_from_its_sunlit_side():
    from workshop.scene import LightDefinition, SceneLook, drop_scene
    from workshop.training.video import lit_azimuth

    scene = drop_scene()
    assert lit_azimuth(scene) == 130.0  # The studio keeps its view.
    # Sunlight traveling toward +y: the camera looks along it, 35 degrees aside.
    sun = LightDefinition(id="sun", kind="sun", direction=(0.0, 0.6, -0.8), intensity=60000)
    lit = scene.model_copy(update={"look": SceneLook(lights=(sun,))})
    assert lit_azimuth(lit) == pytest.approx(90.0 + 35.0)


def test_a_cancelled_job_names_its_last_finished_checkpoint(tmp_path):
    import os
    import time

    from workshop.training.service import last_checkpoint

    for iteration, age in ((100, 60), (1000, 30), (1500, 0)):
        path = tmp_path / f"model_{iteration}.pt"
        path.write_bytes(b"x")
        os.utime(path, (time.time() - age, time.time() - age))
    # By iteration, not name order; the one written this instant may still be open.
    assert last_checkpoint(tmp_path).name == "model_1000.pt"
    assert last_checkpoint(tmp_path / "none") is None
