"""The live Blender scene: edits kept and replayed, looks, restarts, and its tools."""

import asyncio
import json
import os
import random
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest
from test_session import TestEngine, control
from workshop.contracts import SpawnRobot
from workshop.external import session as live
from workshop.external.session import BlenderSession, SessionStopped, replay_code

# Stands in for blender_session.py: the same inbox/outbox protocol in plain Python, with
# an edit's namespace as its "scene".
FAKE_RUNNER = textwrap.dedent(
    """
    import contextlib, io, json, random, sys, time, traceback
    from pathlib import Path
    from PIL import Image

    workspace = Path(sys.argv[1])
    inbox, outbox = workspace / "inbox", workspace / "outbox"
    request = json.loads((workspace / "request.json").read_text())
    random.seed(request["seed"])
    namespace = {"seed": request["seed"], "random": random}

    def respond(name, payload):
        (outbox / f"{name}.tmp").write_text(json.dumps(payload))
        (outbox / f"{name}.tmp").replace(outbox / f"{name}.json")

    respond("ready", {"blender": "fake"})
    while True:
        for path in sorted(inbox.glob("*.json")):
            command = json.loads(path.read_text())
            path.unlink()
            if command["kind"] == "close":
                respond(path.stem, {"closed": True})
                sys.exit(0)
            if command["kind"] == "edit":
                printed, error = io.StringIO(), None
                try:
                    with contextlib.redirect_stdout(printed):
                        exec(compile(command["code"], "edit", "exec"), namespace)
                except Exception:
                    error = traceback.format_exc()
                scene = sorted(k for k in namespace if k.startswith("placed"))
                respond(path.stem, {"ok": error is None, "output": printed.getvalue(),
                                    "error": error, "scene": {"placed": scene}})
            else:
                shots = []
                for index, view in enumerate(command["views"] or ["camera 1"], 1):
                    Image.new("RGB", (64, 36), (40, 90, 30)).save(outbox / f"look-{index}.png")
                    shots.append({"view": view, "file": f"look-{index}.png"})
                respond(path.stem, {"shots": shots, "seconds": [0.1] * len(shots),
                                    "width": 64, "height": 36})
        time.sleep(0.01)
    """
)


class FakeProvider:
    def __init__(self, folder):
        self.runner = folder / "fake_runner.py"
        self.runner.write_text(FAKE_RUNNER)

    def command(self, directory, kind="generate"):
        assert kind == "session"
        return [sys.executable, str(self.runner), str(directory)]


@pytest.fixture
def session(tmp_path):
    opened = BlenderSession(tmp_path / "sessions", FakeProvider(tmp_path))
    yield opened
    opened.close()


def test_replay_runs_the_edits_as_the_session_did():
    edits = [
        "placed = [random.random()]\nprint('one')",
        "placed.append(random.random())\nraise ValueError('half done')",
        "placed.append(random.random())",
    ]
    random.seed(42)
    session_side = {"random": random, "seed": 42}
    for code in edits:
        try:
            exec(compile(code, "edit", "exec"), session_side)
        except ValueError:
            pass
    random.seed(42)
    replayed = {"random": random, "seed": 42}
    exec(compile(replay_code(edits), "authoring.py", "exec"), replayed)
    # The raising edit's first step happened in both, and the later edit ran after it.
    assert len(replayed["placed"]) == 3 and replayed["placed"] == session_side["placed"]


def test_edits_looks_and_close(session):
    first = session.edit("placed_rock = 1\nprint('rock placed')")
    assert first["ok"] and first["output"].strip() == "rock placed"
    assert first["scene"] == {"placed": ["placed_rock"]}
    failed = session.edit("placed_tree = undefined + 1")
    assert not failed["ok"] and "NameError" in failed["error"]
    answer, images = session.look(("robot", "wide"), (), "quick")
    assert [view for view, _ in images] == ["robot", "wide"]
    assert all(data[:3] == b"\xff\xd8\xff" for _, data in images)  # JPEG
    assert session.edits == ["placed_rock = 1\nprint('rock placed')", "placed_tree = undefined + 1"]
    session.close()
    assert not session.alive and not session.directory.exists()


def test_a_crash_or_hang_loses_only_that_edit(session, monkeypatch):
    session.edit("placed_rock = 1")
    with pytest.raises(ValueError, match="Blender stopped during this edit"):
        session.edit("import os\nos._exit(3)")
    assert not session.alive and len(session.edits) == 1
    restored = session.edit("print(placed_rock)")
    assert restored["output"].strip() == "1" and "1 earlier edits replayed" in restored["note"]
    monkeypatch.setattr(live, "EDIT_SECONDS", 1)
    with pytest.raises(ValueError, match="was stopped"):
        session.edit("while True:\n    pass")
    assert len(session.edits) == 2
    with pytest.raises(SessionStopped):
        session.edit("import time\ntime.sleep(5)", stop=lambda: True)
    assert session.edit("print(placed_rock + 1)")["output"].strip() == "2"


def test_an_empty_scene_cannot_be_looked_at_or_built(session):
    with pytest.raises(ValueError, match="edit_blender_scene first"):
        session.look(("robot",))
    with pytest.raises(ValueError, match="edit_blender_scene first"):
        session.replay()


@pytest.fixture
def world():
    from workshop.session import SimulationSession

    simulation = SimulationSession(device="cpu", engine_factory=TestEngine)
    control(simulation, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    yield simulation
    simulation.close()


class Jobs:
    """An environment service that records what it was asked to build."""

    def __init__(self, session):
        self.session, self.requests, self.jobs = session, [], {}

    def available(self):
        return True, "Blender"

    def open_session(self):
        return self.session

    def start(self, request):
        from workshop.external.models import EnvironmentJob

        self.requests.append(request)
        job = EnvironmentJob(request=request, status="failed", message="Not built in tests.")
        self.jobs[job.id] = job
        return job

    def get(self, job_id):
        return self.jobs[job_id]


def test_mcp_client_edits_looks_at_and_builds_the_live_scene(world, session):
    from mcp import Client
    from workshop.agents.environment import SessionEnvironment
    from workshop.agents.mcp_server import build_server
    from workshop.agents.runtime import AgentRuntime

    service = Jobs(session)
    runtime = AgentRuntime(SessionEnvironment(world), environments=service)

    async def steps(client):
        edited = await client.call_tool("edit_blender_scene", {"code": "placed_floor = 1"})
        looked = await client.call_tool("look_at_blender_scene", {"views": ["robot"]})
        built = await client.call_tool(
            "build_blender_scene", {"description": "A test floor", "draft": True}
        )
        return edited, looked, built, runtime.snapshot()

    async def go():
        async with Client(build_server(runtime)) as client:
            return await steps(client)

    edited, looked, built, record = asyncio.run(go())
    assert not edited.is_error and edited.structured_content["scene"] == {
        "placed": ["placed_floor"]
    }
    assert not looked.is_error
    body = json.loads(looked.content[0].text)
    assert body["views"] == ["robot"] and "_images" not in body
    assert [block.type for block in looked.content[1:]] == ["text", "image"]
    request = service.requests[-1]
    assert request.authoring_code == replay_code(["placed_floor = 1"])
    assert request.train_seeds == (42,) and request.draft and request.look == "materials"
    assert built.structured_content["status"] == "failed"  # The stub never builds.
    titles = [s.title for s in record.stages]
    assert titles == ["edit_blender_scene", "look_at_blender_scene", "build_blender_scene"]
    assert runtime._looks == 1


def test_a_returning_agent_keeps_its_live_scene_and_another_does_not(world, tmp_path):
    from workshop.agents.environment import SessionEnvironment
    from workshop.agents.models import LanguageRequest
    from workshop.agents.runtime import AgentRuntime

    opened = []

    def open_session():
        opened.append(SimpleNamespace(closed=False, edits=[], close=lambda: closes.append(1)))
        return opened[-1]

    closes = []
    service = SimpleNamespace(open_session=open_session, available=lambda: (True, ""))
    runtime = AgentRuntime(SessionEnvironment(world), environments=service)
    snapshot = world.snapshot()
    request = LanguageRequest(
        scene_id=snapshot.scene.id,
        scene_version=snapshot.scene.version,
        episode=snapshot.episode,
        entity_id="go2_1",
        prompt="Drive the tools.",
    )
    runtime.host(request, client="Claude Code")
    first = runtime.blender_session()
    runtime.release("completed", "went idle")
    runtime.host(request, client="Claude Code")
    assert runtime.blender_session() is first and not closes
    runtime.release("completed", "disconnected")
    runtime.host(request, client="Codex")
    assert runtime._session is None and closes == [1]
    runtime.blender_session()
    runtime.release("completed", "disconnected")
    runtime.close()
    assert closes == [1, 1]


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_BLENDER") != "1", reason="Requires installed Blender and Bubblewrap"
)
def test_real_blender_session_looks_and_builds_what_it_showed(tmp_path):
    import time

    from PIL import Image
    from workshop.external.models import GenerateEnvironment
    from workshop.external.service import EnvironmentService

    service = EnvironmentService(tmp_path / "external")
    opened = service.open_session()
    try:
        first = opened.edit(
            "import bpy\nfrom workshop_blender import box\n"
            "box('ground', (8, 8, 0.2), (0, 0, -0.1))\n"
            "crate = box('crate', (0.6, 0.6, 0.6), (2, 0, 0.3))\n"
            "spawn = bpy.data.objects.new('workshop_spawn', None)\n"
            "bpy.context.scene.collection.objects.link(spawn)\n"
            "spawn.location = (0, 0, 0.55)\nprint('built')"
        )
        assert first["ok"], first["error"]
        assert first["scene"]["spawn_points"] == [[0.0, 0.0, 0.55]]
        assert first["scene"]["objects"] == {"MESH": 2, "EMPTY": 1}
        moved = opened.edit("crate.location.x = 1.5\nprint('moved')")
        assert moved["ok"] and moved["scene"]["bounds"][1][0] == 4.0
        # A tint the build would refuse fails the edit itself, not a build minutes later.
        bright = opened.edit(
            "from workshop_blender import use_material\n"
            "use_material(crate, 'no_such_texture', tint=(1.6, 1.5, 1.4))"
        )
        assert not bright["ok"] and "tint" in bright["error"]
        answer, images = opened.look(("robot",), (), "quick")
        assert answer["width"] == 640 and len(images) == 1
        from io import BytesIO

        assert Image.open(BytesIO(images[0][1])).size == (640, 360)
        # The look left nothing behind: the scene still holds what the edits made.
        assert opened.edit("print(len(bpy.context.scene.objects))")["output"].strip() == "3"
        job = service.start(
            GenerateEnvironment(
                description="Replayed session", authoring_code=opened.replay(), draft=True
            )
        )
        while service.get(job.id).active:
            time.sleep(0.5)
        job = service.get(job.id)
        assert job.status == "ready", job.message
        assert "built" in job.variants[0].output and "moved" in job.variants[0].output
    finally:
        opened.close()
        service.close()


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_BLENDER") != "1", reason="Requires installed Blender and Bubblewrap"
)
def test_real_blender_thins_a_model_made_only_of_cards(tmp_path):
    from workshop.external.service import EnvironmentService

    service = EnvironmentService(tmp_path / "external")
    opened = service.open_session()
    try:
        # A model of nothing but small cards (a tree whose trunk was removed) thins to its
        # scattered twin, leaving an empty solid part rather than failing the export.
        cards = opened.edit(
            "import bpy\nfrom workshop_blender import lighten_meshes, triangle_count\n"
            "mesh = bpy.data.meshes.new('cards')\n"
            "points, faces = [], []\n"
            "for i in range(300):\n"
            "    x, y, b = (i % 20) * 0.3, (i // 20) * 0.3, len(points)\n"
            "    points += [(x, y, 1), (x + 0.1, y, 1), (x + 0.1, y, 1.1)]\n"
            "    faces.append((b, b + 1, b + 2))\n"
            "mesh.from_pydata(points, [], faces)\n"
            "cards = bpy.data.objects.new('cards', mesh)\n"
            "bpy.context.scene.collection.objects.link(cards)\n"
            "_, _, twins = lighten_meshes([cards], 'cards', 0.2)\n"
            "print(triangle_count(cards.data), triangle_count(twins[cards].data))"
        )
        assert cards["ok"], cards["error"]
        assert cards["output"].split()[-2:] == ["0", "60"]
    finally:
        opened.close()
        service.close()


def fake_pair(cache):
    """A downloaded "model" holding two plants side by side, as Poly Haven's fir_tree_01
    does: each a trunk and 120 leaf cards whose vertex colors the material reads."""
    import trimesh

    folder = cache / "models" / "fake_pair"
    folder.mkdir(parents=True)
    scene = trimesh.Scene()
    for letter, x in (("a", 0.0), ("b", 6.0)):
        trunk = trimesh.creation.cylinder(radius=0.15, height=4.0, sections=24)
        trunk.apply_translation((x, 0.0, 2.0))
        cards = []
        for index in range(120):
            card = trimesh.creation.box((0.3, 0.02, 0.3))
            angle = index * 0.7
            card.apply_translation(
                (x + 0.8 * np.cos(angle), 0.8 * np.sin(angle), 1.5 + index * 0.02)
            )
            cards.append(card)
        plant = trimesh.util.concatenate([trunk, *cards])
        # glTF is Y-up; Blender's importer turns +Y back into +Z.
        plant.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))
        plant.visual.vertex_colors = np.tile([200, 120, 40, 255], (len(plant.vertices), 1))
        scene.add_geometry(plant, node_name=f"fake_pair_{letter}_LOD0", geom_name=f"plant_{letter}")
    files = trimesh.exchange.gltf.export_gltf(scene)
    for name, data in files.items():
        (folder / ("fake_pair_1k.gltf" if name.endswith(".gltf") else name)).write_bytes(data)
    (folder / "manifest.json").write_text(json.dumps({"id": "fake_pair", "kind": "models"}))


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_BLENDER") != "1", reason="Requires installed Blender and Bubblewrap"
)
def test_real_blender_splits_a_model_and_keeps_its_vertex_colors(tmp_path, monkeypatch):
    from workshop.external.service import EnvironmentService

    cache = tmp_path / "polyhaven"
    fake_pair(cache)
    monkeypatch.setenv("WORKSHOP_ASSET_CACHE", str(cache))
    service = EnvironmentService(tmp_path / "external")
    opened = service.open_session()
    try:
        answer = opened.edit(
            "import bpy\nfrom workshop_blender import bounds_of, model_parts, place_copy\n"
            "parts = model_parts('fake_pair', triangles=3000)\n"
            "print(sorted(parts))\n"
            "copy = place_copy(parts['fake_pair_a'], location=(10.0, 10.0, 0.0), rotation=1.0)\n"
            "def near(obj, x, y):\n"
            "    low, high = bounds_of(obj)\n"
            "    cx, cy = (low[0] + high[0]) / 2, (low[1] + high[1]) / 2\n"
            "    return abs(cx - x) < 1 and abs(cy - y) < 1\n"
            "for name, root in sorted(parts.items()):\n"
            "    print(name, near(root, 0, 0))\n"
            "print('copy', near(copy, 10, 10))\n"
            "for obj in copy.children:\n"
            "    colors = obj.data.color_attributes\n"
            "    print(obj.name, len(colors), obj.get('workshop_collision'))\n"
        )
        assert answer["ok"], answer["error"]
        lines = answer["output"].strip().splitlines()
        assert "['fake_pair_a', 'fake_pair_b']" in lines
        # Each part stands at its own foot at the origin; the copy where it was put.
        assert "fake_pair_a True" in lines and "fake_pair_b True" in lines
        assert "copy True" in lines
        children = [line for line in lines if line.startswith("fake_pair_a_LOD0")]
        # The thinned leaf cards kept their colors and are visual only; the trunk collides.
        assert any(line.endswith(" 1 False") and ".scatter" in line for line in children)
        assert any(line.endswith(" 1 None") and ".scatter" not in line for line in children)
    finally:
        opened.close()
        service.close()
