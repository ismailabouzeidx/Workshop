"""External provenance, physical gating, rollback and actual Blender integration."""

import os
import time

import pytest
import trimesh
from langchain_core.messages import AIMessage
from test_agent import wait_for
from test_language_agent import ToolModel, call
from test_session import TestEngine
from workshop.agents.approval import APPROVE
from workshop.agents.environment import SessionEnvironment
from workshop.agents.models import LanguageRequest
from workshop.agents.runtime import AgentRuntime
from workshop.external.models import (
    EnvironmentAsset,
    EnvironmentJob,
    EnvironmentVariant,
    GenerateEnvironment,
)
from workshop.external.providers import BlenderProvider, ProviderRegistry, gpu_devices
from workshop.external.service import EnvironmentService
from workshop.external.validation import validate_asset
from workshop.external.worker import blender_failure, digest, run_blender, script_output, usage
from workshop.meshes import triangle_mesh
from workshop.projects import create_project, open_project, save_project
from workshop.scene import (
    EntityDefinition,
    EnvironmentSource,
    MeshGeometry,
)
from workshop.session import SimulationSession
from workshop.training.files import write_json
from workshop.training.models import TrainingRequest
from workshop.training.service import TrainingService


def managed_asset(tmp_path, *, floor=True):
    mesh = triangle_mesh(trimesh.creation.box((8, 8, 0.2)))
    entity = EntityDefinition(
        id="asset_0",
        name="Floor",
        shape="mesh",
        size=(8, 8, 0.2),
        position=(0, 0, -0.1 if floor else 3),
        color="#445566",
        mesh=MeshGeometry(visual=mesh, colliders=(mesh,)),
    )
    request = GenerateEnvironment(
        description="Test floor", authoring_code="unused", spawn_points=((0, 0, 0.55),)
    )
    job = EnvironmentJob(request=request, status="ready")
    source = EnvironmentSource(
        job_id=job.id,
        seed=42,
        split="train",
        description="Test floor",
        content_sha256="a" * 64,
        manifest_sha256=digest([entity.model_dump(mode="json")]),
        spawn_points=request.spawn_points,
        bounds=((-4, -4, -0.2), (4, 4, 3.1)),
    )
    asset = EnvironmentAsset(source=source, entities=(entity,))
    variant = EnvironmentVariant(
        seed=42,
        split="train",
        content_sha256=source.content_sha256,
        manifest_sha256=source.manifest_sha256,
        bounds=source.bounds,
        objects=1,
        collision_hulls=1,
    )
    job = job.model_copy(update={"variants": (variant,)})
    root = tmp_path / "environments"
    (root / str(job.id) / "variants" / "42").mkdir(parents=True)
    write_json(root / str(job.id) / "job.json", job.model_dump(mode="json"))
    write_json(root / str(job.id) / "variants" / "42" / "asset.json", asset.model_dump(mode="json"))
    return EnvironmentService(root, registry=ProviderRegistry((BlenderProvider(None),))), job, asset


def test_request_dataset_and_provider_validation():
    with pytest.raises(ValueError, match=r"must not repeat train_seeds \(both contain \[1\]\)"):
        GenerateEnvironment(
            description="x", authoring_code="x", train_seeds=(1,), evaluation_seeds=(1,)
        )
    with pytest.raises(ValueError, match="one meter"):
        GenerateEnvironment(
            description="x", authoring_code="x", spawn_points=((0, 0, 0.5), (0.1, 0, 0.5))
        )
    provider = BlenderProvider(None)
    assert not provider.availability()[0]
    with pytest.raises(ValueError, match="unique"):
        ProviderRegistry((provider, provider))
    with pytest.raises(ValueError, match="Unknown"):
        ProviderRegistry((provider,)).get("shell")


def test_physical_gate_portable_mesh_and_owner_load(tmp_path):
    service, job, asset = managed_asset(tmp_path)
    session = SimulationSession(engine_factory=TestEngine)
    try:
        initial = session.submit("prepare").result(5)
        with pytest.raises(ValueError, match="Validate physical"):
            service.load_command(job.id, 42, 0)
        report = service.validate(job.id, 42)
        # The robot-sized footprint rests flat on the floor on its four corners.
        assert report.passed and report.probes[0].contacts == 4
        assert report.probes[0].settled_position[2] == pytest.approx(0.05, abs=0.001)
        changed = session.submit(service.load_command(job.id, 42, 0)).result(5)
        assert changed.scene.source_environment == asset.source
        assert changed.scene.version == 1 and changed.episode == 1 and changed.steps == 0
        assert [e.shape for e in changed.scene.entities] == ["plane", "mesh"]
        with pytest.raises(ValueError, match="version changed"):
            session.submit(service.load_command(job.id, 42, 0)).result(5)
        assert session.snapshot().scene == changed.scene
        project = create_project(tmp_path, "Portable", "empty")
        saved = save_project(project, changed.scene)
        assert open_project(saved.file).document.scene == changed.scene
        reopened = EnvironmentService(service.root)
        assert reopened.asset(job.id, 42) == asset
        assert initial.scene.source_environment is None
    finally:
        service.close()
        session.close()


def test_a_blocked_spawn_says_where_it_is_blocked(tmp_path):
    service, _, asset = managed_asset(tmp_path)
    service.close()
    # The slab rises through the spawn: its top runs into the robot's free space.
    slab = asset.entities[0].model_copy(update={"position": (0, 0, 0.45)})
    report = validate_asset(asset.model_copy(update={"entities": (slab,)}))
    message = report.probes[0].message
    assert not report.passed
    assert message.startswith("Spawn (0.00, 0.00) is blocked: a robot-sized box there runs into")
    assert "Move the spawn into open floor." in message


def test_absent_floor_cannot_use_hidden_ground(tmp_path):
    service, job, asset = managed_asset(tmp_path, floor=False)
    try:
        report = validate_asset(asset)
        assert not report.passed and report.probes[0].contacts == 0
        assert report.probes[0].message == (
            "Spawn (0.00, 0.00) has no stable floor: a robot dropped there does not come to rest."
        )
        service.validate(job.id, 42)
        with pytest.raises(ValueError, match="Validate physical"):
            service.load_command(job.id, 42, 0)
    finally:
        service.close()


def test_managed_geometry_tampering_rejected(tmp_path):
    service, job, asset = managed_asset(tmp_path)
    try:
        service.validate(job.id, 42)
        file = service.root / str(job.id) / "variants" / "42" / "asset.json"
        changed = asset.model_copy(
            update={"entities": (asset.entities[0].model_copy(update={"position": (1, 0, -0.1)}),)}
        )
        write_json(file, changed.model_dump(mode="json"))
        with pytest.raises(ValueError, match="checksum"):
            service.asset(job.id, 42)
        file.unlink()
        file.symlink_to(tmp_path / "outside")
        with pytest.raises(ValueError, match="Invalid managed"):
            service.asset(job.id, 42)
    finally:
        service.close()


def test_asset_tools_load_adopts_identity_without_mesh_tokens(tmp_path):
    service, job, _ = managed_asset(tmp_path)
    service.validate(job.id, 42)
    session = SimulationSession(engine_factory=TestEngine)
    initial = session.submit("prepare").result(5)
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "assets"}),
            call("list_environments"),
            call("load_environment", {"job_id": str(job.id), "seed": 42, "scene_version": 0}),
            AIMessage(content="Loaded physically validated geometry."),
        ]
    )
    runtime = AgentRuntime(
        SessionEnvironment(session), model_factory=lambda: model, environments=service
    )
    # The person approves replacing the scene.
    runtime.relay_question = lambda question: APPROVE
    try:
        runtime.start(
            LanguageRequest(
                scene_id=initial.scene.id,
                scene_version=0,
                episode=0,
                entity_id="world",
                prompt="Load the generated floor.",
            )
        )
        wait_for(lambda: not runtime.working, timeout=30)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert record.current_identity.scene_version == 1 and record.request.scene_version == 0
        assert "mesh" not in record.stages[-1].result["scene"]["entities"][1]
        assert "load_environment" in model.bindings[1]
        assert (
            "generate_environment" not in model.bindings[1]
        )  # No executable installed in fixture.
        assert session.snapshot().steps == 0
    finally:
        runtime.close()
        session.close()
        service.close()


def test_generated_training_preserves_floor_and_rejects_eval(tmp_path):
    service, job, asset = managed_asset(tmp_path)
    project = create_project(tmp_path, "Go2", "go2_check")
    scene = project.document.scene.model_copy(
        update={
            "entities": (*project.document.scene.entities, *asset.entities),
            "source_environment": asset.source,
        }
    )
    from workshop.scene import Snapshot

    state = Snapshot(scene=scene, entities=scene.initial_states(), device="cuda:0", ready=True)
    config, _ = TrainingService.validate(TrainingRequest(), state, "go2_1")
    assert config.source_environment == asset.source
    assert config.entities[1].position == (0, 0, 0.55)
    eval_scene = scene.model_copy(
        update={"source_environment": asset.source.model_copy(update={"split": "evaluation"})}
    )
    with pytest.raises(ValueError, match="train split"):
        TrainingService.validate(
            TrainingRequest(), state.model_copy(update={"scene": eval_scene}), "go2_1"
        )
    service.close()


BLENDER = os.getenv("WORKSHOP_TEST_BLENDER") == "1"
CODE = """import bpy, random
assert not __import__('pathlib').Path('/home').exists()
random.seed(seed)
def box(name, location, dimensions):
 bpy.ops.mesh.primitive_cube_add(size=1,location=location)
 o=bpy.context.object; o.name=name; o.scale=dimensions
box('Floor',(0,0,-.1),(8,8,.2))
box('Obstacle',(random.uniform(1,2),2,.5),(1,1,1))
"""


def wait_job(service, job):
    deadline = time.monotonic() + 240
    while service.get(job.id).active and time.monotonic() < deadline:
        time.sleep(0.05)
    return service.get(job.id)


@pytest.mark.skipif(not BLENDER, reason="Requires installed Blender and Bubblewrap")
def test_real_blender_dataset_reproducibility_and_duplicate_rejection(tmp_path):
    service = EnvironmentService(tmp_path / "external")
    try:
        request = GenerateEnvironment(
            description="Seeded floor",
            authoring_code=CODE,
            train_seeds=(42,),
            evaluation_seeds=(1042,),
            spawn_points=((0, 0, 0.55),),
            look="materials",
        )
        first = wait_job(service, service.start(request))
        assert first.status == "ready", first.message
        assert first.variants[0].content_sha256 != first.variants[1].content_sha256
        assert service.validate(first.id, 42).passed and service.validate(first.id, 1042).passed
        repeat = wait_job(service, service.start(request))
        assert repeat.status == "ready", repeat.message
        assert repeat.variants[0].content_sha256 == first.variants[0].content_sha256
        assert repeat.variants[0].manifest_sha256 == first.variants[0].manifest_sha256
        duplicate = wait_job(
            service,
            service.start(
                request.model_copy(
                    update={"authoring_code": CODE.replace("random.uniform(1,2)", "1")}
                )
            ),
        )
        assert duplicate.status == "failed" and "identical" in duplicate.message
        variant = service.root / str(first.id) / "variants" / "42"
        assert (variant / "import" / "environment.blend").is_file()
    finally:
        service.close()


def test_blender_failure_reports_author_traceback_without_runner_frames(tmp_path):
    log = tmp_path / "blender.log"
    log.write_text(
        "startup noise\nTraceback (most recent call last):\n"
        '  File "/runner.py", line 18, in <module>\n    exec(compile(code))\n    ~~~~^^^^\n'
        '  File "authoring.py", line 3, in <module>\n    obj.scale = (1, 1)\n'
        "ValueError: sequences should contain 3 items, not 2\n\n"
        "Error: script failed, file: '/runner.py', exiting.\nBlender quit\n"
    )
    message = blender_failure(log, 1)
    assert message.startswith("Blender authoring failed:")
    assert 'File "authoring.py", line 3' in message and "not 2" in message
    assert "/runner.py" not in message and "Blender quit" not in message
    log.write_text("Segmentation fault\n")
    assert blender_failure(log, 139) == "Blender exited 139; inspect blender.log."
    log.write_text("bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted\n")
    message = blender_failure(log, 1)
    assert "sandbox could not start (bwrap: loopback" in message and "Do not retry" in message


def test_blocked_sandbox_hides_generation_with_its_reason(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, script in (
        ("bwrap", "echo 'bwrap: setting up uid map: Permission denied' >&2; exit 1"),
        ("prlimit", "exit 0"),
        ("blender", "exit 0"),
    ):
        (bin_dir / name).write_text(f"#!/bin/sh\n{script}\n")
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    available, reason = BlenderProvider(bin_dir / "blender").availability()
    assert not available
    assert "sandbox" in reason and "uid map: Permission denied" in reason
    service = EnvironmentService(
        tmp_path / "environments",
        registry=ProviderRegistry((BlenderProvider(bin_dir / "blender"),)),
    )
    try:
        with pytest.raises(ValueError, match="uid map"):
            service.start(GenerateEnvironment(description="x", authoring_code="pass"))
        assert not service.jobs()
    finally:
        service.close()


@pytest.mark.skipif(not BLENDER, reason="Requires installed Blender and Bubblewrap")
def test_failed_generation_is_returned_so_the_model_can_correct_its_code(tmp_path):
    service = EnvironmentService(tmp_path / "external")
    session = SimulationSession(engine_factory=TestEngine)
    initial = session.submit("prepare").result(5)
    request = {"description": "Seeded floor", "spawn_points": [[0, 0, 0.55]], "look": "materials"}
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "assets"}),
            call(
                "generate_environment",
                {**request, "authoring_code": CODE.replace("(8,8,.2)", "(8,8)")},
            ),
            call("generate_environment", {**request, "authoring_code": CODE}),
            call("generate_environment", {**request, "authoring_code": CODE}),
            AIMessage(content="The corrected floor generated."),
        ]
    )
    runtime = AgentRuntime(
        SessionEnvironment(session), model_factory=lambda: model, environments=service
    )
    try:
        runtime.start(
            LanguageRequest(
                scene_id=initial.scene.id,
                scene_version=0,
                episode=0,
                entity_id="world",
                prompt="Generate a floor.",
            )
        )
        wait_for(lambda: not runtime.working, timeout=300)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        failed, ready, repeat = record.stages[1:]
        assert failed.status == "failed" and failed.result["status"] == "failed"
        assert 'File "authoring.py"' in failed.result["message"]
        assert ready.status == "succeeded" and ready.result["status"] == "ready"
        # Generating again after a ready job is a revision (test_vision covers its limits).
        assert repeat.status == "succeeded" and repeat.result["status"] == "ready"
        assert (runtime._generations, runtime._revisions) == (3, 1)
        assert session.snapshot().scene == initial.scene  # Nothing loads without validation.
    finally:
        runtime.close()
        session.close()
        service.close()


@pytest.mark.skipif(not BLENDER, reason="Requires installed Blender and Bubblewrap")
def test_real_blender_cancel_reaps_worker(tmp_path):
    service = EnvironmentService(tmp_path / "external")
    try:
        job = service.start(
            GenerateEnvironment(
                description="Cancel authoring", authoring_code="import time\ntime.sleep(60)"
            )
        )
        wait_for(lambda: service.get(job.id).status == "generating", timeout=20)
        service.cancel(job.id)
        wait_for(lambda: service._process is None, timeout=10)
        assert service.get(job.id).status == "cancelled"
        assert not service._thread.is_alive()
    finally:
        service.close()


@pytest.mark.skipif(os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Requires real CUDA physics")
def test_generated_floor_ray_clearance_uses_physical_hulls(tmp_path):
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from workshop.robots import robot_definition
    from workshop.scene import SceneDefinition, drop_scene
    from workshop.training import templates
    from workshop.training.compile import compile_task
    from workshop.training.models import TrainingRequest

    service, job, asset = managed_asset(tmp_path)
    actor = robot_definition("unitree_go2", "go2_1", (0, 0, 0.3))
    scene = SceneDefinition(
        entities=(drop_scene().entities[0], *asset.entities, actor),
        next_robot=2,
        source_environment=asset.source,
    )
    spec = templates.for_request(TrainingRequest(), scene)
    assert spec.id == "walk-terrain"
    cfg = compile_task(
        spec, asset_id="unitree_go2", num_envs=2, seed=42, scene=scene, evaluation=True
    )
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        env.reset()
        for _ in range(60):
            env.step(torch.zeros((2, 12), device="cuda:0"))
        scan = env.scene["terrain_scan"].data
        root = env.scene["robot"].data.root_link_pos_w
        distance = (scan.hit_pos_w[:, :, :2] - root[:, None, :2]).square().sum(-1)
        nearest = distance.masked_fill(scan.distances < 0, float("inf")).argmin(1)
        ground_z = scan.hit_pos_w[:, :, 2].gather(1, nearest[:, None]).squeeze(1)
        assert bool((scan.distances >= 0).any(1).all())
        assert torch.allclose(ground_z, torch.zeros_like(ground_z), atol=0.002)
        assert bool((root[:, 2] - ground_z > 0.23).all())
    finally:
        env.close()
        service.close()


@pytest.mark.skipif(not BLENDER, reason="Requires installed Blender and Bubblewrap")
def test_language_authorship_validation_and_import_complete_workflow(tmp_path):
    service = EnvironmentService(tmp_path / "external")
    session = SimulationSession(engine_factory=TestEngine)
    first = session.submit("prepare").result(5)

    class AuthoringModel(ToolModel):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            index = len(self.inputs)
            if index in (2, 3, 4):
                # Explicit test model chooses the next call from the actual
                # returned job identity, never a production phrase matcher.
                job = service.jobs()[-1]
                args = {"job_id": str(job.id), "seed": 1042 if index == 3 else 42}
                if index == 4:
                    args["scene_version"] = 0
                self.responses[index] = call(
                    "load_environment" if index == 4 else "validate_environment", args
                )
            return await super()._agenerate(messages, stop, run_manager, **kwargs)

    model = AuthoringModel(
        responses=[
            call("discover_tools", {"group": "assets"}),
            call(
                "generate_environment",
                GenerateEnvironment(
                    description="Language-authored fixture",
                    authoring_code=CODE,
                    train_seeds=(42,),
                    evaluation_seeds=(1042,),
                    spawn_points=((0, 0, 0.55),),
                    look="materials",
                ).model_dump(mode="json", exclude={"kind"}),
            ),
            AIMessage(content="placeholder"),
            AIMessage(content="placeholder"),
            AIMessage(content="placeholder"),
            AIMessage(
                content="Generated distinct layouts, checked support and loaded training geometry."
            ),
        ]
    )
    runtime = AgentRuntime(
        SessionEnvironment(session), model_factory=lambda: model, environments=service
    )
    # The person approves replacing the scene.
    runtime.relay_question = lambda question: APPROVE
    try:
        runtime.start(
            LanguageRequest(
                scene_id=first.scene.id,
                scene_version=0,
                episode=0,
                entity_id="world",
                prompt="Generate a new seeded Blender scene, validate both layouts and load it.",
            )
        )
        wait_for(lambda: not runtime.working, timeout=240)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert [s.title for s in record.stages] == [
            "discover_tools",
            "generate_environment",
            "validate_environment",
            "validate_environment",
            "load_environment",
        ]
        assert all(s.status == "succeeded" for s in record.stages)
        assert (
            session.snapshot().steps == 0 and session.snapshot().scene.source_environment.seed == 42
        )
        assert record.current_identity.scene_version == 1 and record.request.scene_version == 0
        assert "assets" in record.stages[0].result["groups"]
        assert service.jobs()[0].variants[0].validation.passed
        assert service.jobs()[0].variants[1].validation.passed
        assert "authoring_code" not in record.stages[1].result["request"]
    finally:
        runtime.close()
        service.close()
        session.close()


def test_drafts_are_unbaked_quick_looks_that_cannot_be_loaded(tmp_path):
    request = GenerateEnvironment(
        description="Draft", authoring_code="pass", look="baked", draft=True
    )
    assert request.look == "materials"  # A draft never bakes.
    assert GenerateEnvironment(description="Final", authoring_code="pass").look == "baked"
    service, job, _ = managed_asset(tmp_path)
    try:
        draft = job.model_copy(update={"request": request})
        service._update(draft)
        with pytest.raises(ValueError, match="draft"):
            service.validate(draft.id, 42)
        with pytest.raises(ValueError, match="draft=false"):
            service.load_command(draft.id, 42, 0)
    finally:
        service.close()


def test_an_environment_of_as_many_parts_as_the_importer_makes_can_be_recorded_and_loaded():
    from workshop.contracts import LoadEnvironment
    from workshop.external import importer
    from workshop.external.models import EnvironmentAsset
    from workshop.scene import MAX_SCENE_ENTITIES

    # One limit: a 52-part forest built for 22 minutes, then failed on a stale cap of 48.
    for model in (EnvironmentAsset, LoadEnvironment):
        limit = next(
            m.max_length
            for m in model.model_fields["entities"].metadata
            if hasattr(m, "max_length")
        )
        # Static parts and the movable objects tagged with workshop_mass.
        assert limit == importer.MAX_PARTS + importer.MAX_BODIES
    # A full environment still leaves the project room for robots and objects.
    assert MAX_SCENE_ENTITIES >= importer.MAX_PARTS + importer.MAX_BODIES + 16


@pytest.mark.skipif(not BLENDER, reason="Requires installed Blender and Bubblewrap")
def test_real_blender_keeps_colors_of_live_lit_and_vertex_painted_surfaces(tmp_path):
    """A baked scene's surfaces too fine to bake keep their procedural color, an image
    multiplied by white vertex colors (Poly Haven's bark and twigs) shows its image and
    bakes as bright as the image alone (Cycles reads a missing color attribute as black),
    and a card cut out by its texture's alpha keeps live lighting rather than baking black."""
    import json

    import numpy as np
    from PIL import Image
    from scipy.spatial.transform import Rotation

    code = """
import bpy
from workshop_blender import box
box('ground', (6, 6, 0.2), (0, 0, -0.1))
# Thousands of small blades all reusing one UV square, as grass does: too fine to bake.
vertices, faces = [], []
for i in range(3000):
    x, y = 1.0 + (i % 60) * 0.02, -0.5 + (i // 60) * 0.02
    base = len(vertices)
    vertices += [(x, y, 0.0), (x + 0.004, y, 0.0), (x + 0.004, y, 0.1), (x, y, 0.1)]
    faces.append((base, base + 1, base + 2, base + 3))
mesh = bpy.data.meshes.new('grass')
mesh.from_pydata(vertices, [], faces)
layer = mesh.uv_layers.new(name='UVMap')
layer.uv.foreach_set('vector', [0, 0, 1, 0, 1, 1, 0, 1] * 3000)
grass = bpy.data.objects.new('grass', mesh)
bpy.context.scene.collection.objects.link(grass)
material = bpy.data.materials.new('blades')
nodes, links = material.node_tree.nodes, material.node_tree.links
ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].color = (0.05, 0.2, 0.02, 1)
ramp.color_ramp.elements[1].color = (0.1, 0.4, 0.05, 1)
links.new(nodes.new('ShaderNodeTexCoord').outputs['UV'], ramp.inputs['Fac'])
links.new(ramp.outputs['Color'], nodes['Principled BSDF'].inputs['Base Color'])
grass.data.materials.append(material)
bpy.ops.mesh.primitive_plane_add(size=1.0, location=(-1.5, 0, 0.5), rotation=(1.57, 0, 0))
bark = bpy.context.object
bark.name = 'bark'
bark.data.color_attributes.new('Col', 'BYTE_COLOR', 'CORNER').data.foreach_set('color', [1.0] * 16)
image = bpy.data.images.new('bark_diff', 16, 16)
image.pixels.foreach_set([0.3, 0.2, 0.1, 1.0] * 256)
painted = bpy.data.materials.new('bark')
nodes, links = painted.node_tree.nodes, painted.node_tree.links
texture = nodes.new('ShaderNodeTexImage')
texture.image = image
mix = nodes.new('ShaderNodeMix')
mix.data_type, mix.blend_type = 'RGBA', 'MULTIPLY'
mix.inputs[0].default_value = 1.0
links.new(texture.outputs['Color'], mix.inputs[6])
links.new(nodes.new('ShaderNodeVertexColor').outputs['Color'], mix.inputs[7])
links.new(mix.outputs[2], nodes['Principled BSDF'].inputs['Base Color'])
bark.data.materials.append(painted)
# The same image on its own beside it, as the brightness the painted bark should bake to.
bpy.ops.mesh.primitive_plane_add(size=1.0, location=(-2.6, 0, 0.5), rotation=(1.57, 0, 0))
bare = bpy.data.materials.new('bare')
nodes, links = bare.node_tree.nodes, bare.node_tree.links
texture = nodes.new('ShaderNodeTexImage')
texture.image = image
links.new(texture.outputs['Color'], nodes['Principled BSDF'].inputs['Base Color'])
bpy.context.object.data.materials.append(bare)
bpy.ops.mesh.primitive_plane_add(size=1.0, location=(1.5, 1.5, 0.5), rotation=(1.57, 0, 0))
card = bpy.context.object
leaf = bpy.data.materials.new('leaf')
nodes, links = leaf.node_tree.nodes, leaf.node_tree.links
texture = nodes.new('ShaderNodeTexImage')
texture.image = image
links.new(texture.outputs['Color'], nodes['Principled BSDF'].inputs['Base Color'])
links.new(texture.outputs['Alpha'], nodes['Principled BSDF'].inputs['Alpha'])
card.data.materials.append(leaf)
spawn = bpy.data.objects.new('workshop_spawn', None)
bpy.context.scene.collection.objects.link(spawn)
spawn.location = (0, 1.5, 0.55)
"""
    service = EnvironmentService(tmp_path / "external")
    try:
        request = GenerateEnvironment(
            description="Grass and bark", authoring_code=code, look="baked"
        )
        job = wait_job(service, service.start(request))
        assert job.status == "ready", job.message
        scene = json.loads(
            (service.root / str(job.id) / "variants" / "42" / "import" / "scene.json").read_text()
        )
        kinds = {entry["name"]: entry["kind"] for entry in scene["materials"]}
        assert kinds["blades"] == "swatch"  # Not the default white of an unbaked color.
        assert kinds["bark"] == "image"
        # The bark plane (x -2..-1, z 0..1) reads its lightmap where its image shows.
        blobs = service.root / str(job.id) / "blobs"
        texels, cards = {"bark": [], "bare": []}, 0
        for entity in service.asset(job.id, 42, require_validated=False).entities:
            w, x, y, z = entity.quaternion
            turn = Rotation.from_quat([x, y, z, w]).as_matrix()
            for surface in entity.mesh.surfaces if entity.mesh else ():
                if not (surface.texture and "#lightmap" in surface.texture.source):
                    continue
                lines = next(blobs.glob(surface.mesh.sha256 + "*")).read_text().splitlines()
                vertices = np.array(
                    [[float(v) for v in ln.split()[1:4]] for ln in lines if ln.startswith("v ")]
                )
                texcoords = np.array(
                    [[float(v) for v in ln.split()[1:3]] for ln in lines if ln.startswith("vt ")]
                )
                faces = np.array(
                    [
                        [[int(i) - 1 for i in c.split("/")[:2]] for c in ln.split()[1:4]]
                        for ln in lines
                        if ln.startswith("f ")
                    ]
                )
                centres = vertices[faces[:, :, 0]].mean(axis=1) @ turn.T + entity.position
                card = (np.abs(centres[:, 0] - 1.5) < 0.45) & (np.abs(centres[:, 1] - 1.5) < 0.05)
                cards += int(card.sum())
                image = (
                    np.asarray(
                        Image.open(next(blobs.glob(surface.texture.sha256 + "*"))).convert("RGB")
                    )
                    / 255
                )
                size = image.shape[0]
                for name, middle in (("bark", -1.5), ("bare", -2.6)):
                    plane = (np.abs(centres[:, 0] - middle) < 0.45) & (np.abs(centres[:, 1]) < 0.05)
                    uv = texcoords[faces[plane][:, :, 1]].mean(axis=1)
                    rows = np.clip(((1 - uv[:, 1]) * size).astype(int), 0, size - 1)
                    columns = np.clip((uv[:, 0] * size).astype(int), 0, size - 1)
                    texels[name].extend(image[rows, columns].mean(axis=1))
        assert texels["bark"] and texels["bare"], texels
        assert np.mean(texels["bark"]) > 0.7 * np.mean(texels["bare"]), texels
        assert cards == 0  # The cut-out card is not in the lightmap.
        assert next(entry for entry in scene["materials"] if entry["name"] == "leaf")["cutout"]
    finally:
        service.close()


def test_blender_scratch_is_budgeted_apart_and_removed(tmp_path):
    import sys

    # Cycles caches a large bake's tiles in the sandbox's /tmp, the job's scratch folder:
    # gigabytes that must not count against the job's outputs, nor outlive Blender.
    (tmp_path / ".scratch").mkdir()
    write = (
        f"import pathlib; root = pathlib.Path({str(tmp_path)!r});"
        "(root / '.scratch' / 'tile.exr').write_bytes(bytes(3 << 20));"
        "(root / 'out.txt').write_text('done')"
    )
    run_blender(tmp_path, [sys.executable, "-c", write], seconds=30, files=8, size=2 << 20)
    assert (tmp_path / "out.txt").read_text() == "done"
    assert not (tmp_path / ".scratch").exists()
    # The outputs themselves stay within the job's budget.
    out = tmp_path / "out.bin"
    big = f"import pathlib; pathlib.Path({str(out)!r}).write_bytes(bytes(3 << 20))"
    with pytest.raises(ValueError, match="job budget"):
        run_blender(tmp_path, [sys.executable, "-c", big], seconds=30, files=8, size=2 << 20)


def test_job_folder_usage_leaves_out_scratch_and_finds_links(tmp_path):
    (tmp_path / "variants").mkdir()
    (tmp_path / "variants" / "scene.json").write_bytes(bytes(100))
    (tmp_path / ".scratch").mkdir()
    (tmp_path / ".scratch" / "tile.exr").write_bytes(bytes(5000))
    assert usage(tmp_path, skip=".scratch") == (2, False, 100)
    assert usage(tmp_path / ".scratch") == (1, False, 5000)
    assert usage(tmp_path / "gone") == (0, False, 0)  # Removed meanwhile: nothing to count.
    (tmp_path / "variants" / "link").symlink_to(tmp_path / ".scratch" / "tile.exr")
    assert usage(tmp_path, skip=".scratch")[1]


def test_what_authoring_code_printed_comes_back_bounded(tmp_path):
    directory = tmp_path / "job"
    (directory / "variants" / "42").mkdir(parents=True)
    assert script_output(directory, 42) == ""
    (directory / "variants" / "42" / "authoring.txt").write_text("x" * 3000 + "\nbench top 0.94\n")
    printed = script_output(directory, 42)
    assert printed.endswith("bench top 0.94\n") and len(printed) == 2000
    (directory / "variants" / "42" / "authoring.txt").unlink()
    (directory / "variants" / "42" / "authoring.txt").symlink_to("/etc/hostname")
    assert script_output(directory, 42) == ""  # Links out of the job are refused.


def test_gpu_lighting_bakes_need_an_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("WORKSHOP_BLENDER_GPU", raising=False)
    assert gpu_devices() == []
    monkeypatch.setenv("WORKSHOP_BLENDER_GPU", "1")
    devices = gpu_devices()
    assert devices == [] or devices[:2] == ["/dev/nvidiactl", "/dev/nvidia-uvm"]


def test_variants_saved_with_previews_and_photos_still_load():
    from workshop.external.models import EnvironmentVariant

    variant = EnvironmentVariant(
        seed=42,
        split="train",
        content_sha256="0" * 64,
        manifest_sha256="0" * 64,
        bounds=((-1, -1, 0), (1, 1, 1)),
        objects=1,
        collision_hulls=1,
    )
    saved = variant.model_dump(mode="json")
    shot = {"view": "robot", "file": "42-robot.jpg", "sha256": "0" * 64, "width": 8, "height": 6}
    saved |= {"previews": [shot], "preview_note": "", "photos": [shot], "photo_note": "No GPU."}
    assert EnvironmentVariant.model_validate(saved) == variant
