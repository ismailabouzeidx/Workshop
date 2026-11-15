"""The editor's three.js view: its payload from the render model, and display files."""

import io
import json
import os
import struct

import mujoco
import numpy as np
import pytest
import trimesh
from PIL import Image
from workshop.assets import SUFFIXES, AssetStore
from workshop.desktop.display_scene import build_view_scene, outline_box, poses
from workshop.desktop.render_model import compile_render_model
from workshop.external.display import check_glb, store_display
from workshop.meshes import triangle_mesh
from workshop.robots import robot_definition
from workshop.scene import EntityDefinition, MeshGeometry, drop_scene


def posed(scene):
    built = compile_render_model(scene)
    data = mujoco.MjData(built.model)
    mujoco.mj_kinematics(built.model, data)
    mujoco.mj_camlight(built.model, data)
    return built, data


def with_robot():
    base = drop_scene()
    return base.model_copy(
        update={"entities": (*base.entities, robot_definition("unitree_go2", "go2_1", (0, 0, 0.4)))}
    )


def read_mesh(view, entry):
    data = view.files[entry["url"].rsplit("/", 1)[1]][0]
    per_vertex = 3 + 3 * entry["normals"] + 2 * entry["uv"]
    floats = entry["count"] * per_vertex
    assert len(data) == 4 * floats + (12 * entry["triangles"] if entry["indexed"] else 0)
    positions = np.frombuffer(data, np.float32, 3 * entry["count"]).reshape(-1, 3)
    return positions


def test_robots_move_with_physics_while_the_floor_stays():
    built, data = posed(with_robot())
    view = build_view_scene(built, data)
    payload = view.payload
    assert payload["look"] == "studio" and payload["environment"] is None
    robot = [g for g in payload["geoms"] if g["entity"] == "go2_1"]
    floor = [g for g in payload["geoms"] if g["type"] == mujoco.mjtGeom.mjGEOM_PLANE]
    assert robot and all(g["dynamic"] for g in robot)
    assert floor and not any(g["dynamic"] for g in floor)
    assert len(view.dynamic) == sum(g["dynamic"] for g in payload["geoms"])
    # Every mesh decodes to finite vertices within reach, at the size its entry says.
    for entry in payload["meshes"]:
        positions = read_mesh(view, entry)
        assert np.isfinite(positions).all() and np.abs(positions).max() < 64
    # Each frame poses the moving geoms only: position and rotation, 12 numbers each.
    message = poses(view, data)
    assert message["version"] == payload["version"]
    assert len(message["geoms"]) == 12 * len(view.dynamic)
    cube = next(e for e in built.definition.entities if e.id == "cube")
    state = next(s for s in built.definition.initial_states() if s.id == "cube")
    assert len(outline_box(cube, state)) == 12 * 2 * 3  # Twelve edges.
    robot_entity = next(e for e in built.definition.entities if e.id == "go2_1")
    assert outline_box(robot_entity, state) == []


def test_environment_parts_drawn_from_display_answer_clicks_by_their_hulls():
    hull = triangle_mesh(trimesh.creation.box((4, 4, 0.2)))
    part = EntityDefinition(
        id="asset_0",
        name="floor",
        shape="mesh",
        size=(4, 4, 0.2),
        position=(0, 0, 0.1),
        color="#808080",
        mesh=MeshGeometry(visual=hull, colliders=(hull,)),
    )
    base = drop_scene()
    scene = base.model_copy(update={"entities": (*base.entities, part)})
    built, data = posed(scene)
    plain = build_view_scene(built, data)
    drawn = [g for g in plain.payload["geoms"] if g["entity"] == "asset_0"]
    assert drawn and not any(g["proxy"] for g in drawn)
    shown = build_view_scene(built, data, display={"glb": "workshop://asset/x.glb", "side": {}})
    proxies = [g for g in shown.payload["geoms"] if g["entity"] == "asset_0"]
    assert proxies and all(g["proxy"] for g in proxies)
    for g in proxies:
        if "mesh" in g:  # Hull meshes carry positions only, for picking.
            entry = shown.payload["meshes"][g["mesh"]]
            assert not entry["normals"] and not entry["uv"]
            read_mesh(shown, entry)
        else:  # An axis-aligned hull is one of MuJoCo's boxes.
            assert g["type"] == mujoco.mjtGeom.mjGEOM_BOX


def png(size=(16, 16)):
    buffer = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (*size, 3), np.uint8)).save(
        buffer, "PNG"
    )
    return buffer.getvalue()


def glb(document_extra=None, image_uri=False, buffer_uri=False, image=None, mesh=None, edit=None):
    mesh = mesh if mesh is not None else trimesh.creation.box((1, 1, 1))
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="workshop_bake_0", geom_name="box")
    data = scene.export(file_type="glb")
    if not (document_extra or image_uri or buffer_uri or image or edit):
        return data
    size = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + size])
    document.update(document_extra or {})
    if edit is not None:
        edit(document)
    binary = data[28 + size : 28 + size + struct.unpack_from("<I", data, 20 + size)[0]]
    if image is not None:  # Embedded as Blender's exporter embeds images.
        document["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(binary), "byteLength": len(image)}
        )
        view = len(document["bufferViews"]) - 1
        document["images"] = [{"name": "leaves", "bufferView": view, "mimeType": "image/png"}]
        binary += image + bytes(-len(image) % 4)
        document["buffers"][0]["byteLength"] = len(binary)
    if image_uri:
        document["images"] = [{"uri": "../../etc/passwd"}]
    if buffer_uri:
        document["buffers"][0]["uri"] = "https://example.com/x.bin"
    body = json.dumps(document).encode()
    body += b" " * (-len(body) % 4)
    total = 12 + 8 + len(body) + 8 + len(binary)
    return (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<I4s", len(body), b"JSON")
        + body
        + struct.pack("<I4s", len(binary), b"BIN\x00")
        + binary
    )


def write_display(folder, data=None, side=None, exr=b"\x76\x2f\x31\x01" + bytes(60)):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "display.glb").write_bytes(data or glb())
    (folder / "display-light-000.exr").write_bytes(exr)
    (folder / "display-sky.hdr").write_bytes(
        b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\x00\x00\x00\x00"
    )
    side = side or {
        "sky": {"file": "display-sky.hdr", "strength": 0.8, "rotation_z": 0.0},
        "exposure": 0.0,
        "view_transform": "AgX",
        "area_lights": [],
        "lightmaps": {"workshop_bake_0": {"uv": 1, "file": "display-light-000.exr", "sun": True}},
    }
    (folder / "display.json").write_text(json.dumps(side))


def test_display_files_are_checked_and_named_by_their_hashes(tmp_path):
    exported, blobs = tmp_path / "import", tmp_path / "blobs"
    blobs.mkdir()
    write_display(exported)
    display = store_display(exported, blobs)
    assert display.glb.media_type == "model/gltf-binary" and len(display.lightmaps) == 1
    assert display.sky.media_type == "image/vnd.radiance"
    side = json.loads((blobs / f"{display.side.sha256}.json").read_bytes())
    # The lightmap's alpha holds the sun's own light, which the view shades glints with.
    assert side["lightmaps"]["workshop_bake_0"] == {
        "uv": 1,
        "sha256": display.lightmaps[0].sha256,
        "sun": True,
    }
    assert side["sky"]["sha256"] == display.sky.sha256 and side["sky"]["strength"] == 0.8
    # The project's store reads them back hash-checked, like render files.
    store = AssetStore(tmp_path / "assets")
    for ref in (display.glb, display.side, display.sky, *display.lightmaps):
        store.ingest(blobs / f"{ref.sha256}{SUFFIXES[ref.media_type]}", ref)
        assert store.read(ref)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"data": glb(image_uri=True)}, "embedded"),
        ({"data": glb(buffer_uri=True)}, "own binary chunk"),
        ({"data": glb({"extensionsUsed": ["MSFT_lod"]})}, "unsupported extensions"),
        # Cut short when the sandbox's /tmp filled up under the exporter.
        ({"data": glb(image=png()[:-40])}, "leaves is cut short"),
        ({"data": b"PK\x03\x04" + bytes(40)}, "not a glTF"),
        ({"exr": b"\x89PNG" + bytes(60)}, "not an OpenEXR"),
        (
            {"side": {"lightmaps": {"elsewhere": {"uv": 1, "file": "display-light-000.exr"}}}},
            "lacks",
        ),
        (
            {"side": {"lightmaps": {"workshop_bake_0": {"uv": 1, "file": "../secret.exr"}}}},
            "pattern",
        ),
    ],
)
def test_untrusted_display_files_are_refused(tmp_path, change, reason):
    exported, blobs = tmp_path / "import", tmp_path / "blobs"
    blobs.mkdir()
    write_display(exported, **change)
    with pytest.raises(ValueError, match=reason):
        store_display(exported, blobs)


def test_a_glb_from_trimesh_passes_the_check():
    document = check_glb(glb())
    assert any(node.get("name") == "workshop_bake_0" for node in document["nodes"])
    # Whole embedded images pass too.
    assert check_glb(glb(image=png()))["images"][0]["name"] == "leaves"


DESKTOP = os.getenv("WORKSHOP_TEST_DESKTOP") == "1"


@pytest.mark.skipif(not DESKTOP, reason="Requires Qt WebEngine with a GPU")
def test_the_view_draws_a_robot_and_reports_clicks(qt_app):
    import base64

    from PIL import Image
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QMainWindow
    from workshop.desktop.display_view import DisplayView
    from workshop.scene import Snapshot

    scene = with_robot()
    snapshot = Snapshot(device="cpu", ready=True, scene=scene, entities=scene.initial_states())
    view = DisplayView(snapshot)
    # Hosted in a window, as the editor hosts it; Qt deletes it with the window.
    window = QMainWindow()
    window.setCentralWidget(view)
    window.resize(640, 360)
    window.show()
    loaded, picked, failed = [], [], []
    view.model_changed.connect(lambda: loaded.append(True))
    view.selected.connect(picked.append)
    view.render_failed.connect(failed.append)

    def wait(condition, seconds=60):
        loop = QEventLoop()
        timer = QTimer()
        timer.timeout.connect(lambda: loop.quit() if condition() or failed else None)
        timer.start(50)
        QTimer.singleShot(seconds * 1000, loop.quit)
        loop.exec()
        timer.stop()

    wait(lambda: loaded)
    assert not failed and loaded
    # Files outside the viewer folder and malformed asset names never resolve.
    assert view._resolve("viewer", "../../../etc/passwd") is None
    assert view._resolve("asset", "../project.workshop") is None
    assert view._resolve("viewer", "index.html")[1] == "text/html"
    view.set_selection("go2_1")
    view.frame_selection()
    captured = []
    view.page().runJavaScript("workshop.capture()", 0, captured.append)
    wait(lambda: captured)
    image = Image.open(io.BytesIO(base64.b64decode(captured[0].split(",", 1)[1]))).convert("RGB")
    pixels = np.asarray(image)
    # Not just the backdrop: the robot and its floor are drawn.
    assert pixels.std() > 10
    # A click on the framed robot, through the page's own picking.
    click = (
        "for (const type of ['pointerdown', 'pointerup']) document.querySelector('canvas')"
        ".dispatchEvent(new PointerEvent(type, {clientX: 320, clientY: 180, button: 0,"
        " buttons: type === 'pointerdown' ? 1 : 0, pointerId: 7, bubbles: true}));"
    )
    view.page().runJavaScript(click)
    wait(lambda: picked)
    assert picked == ["go2_1"]
    view.release()
    window.close()
    window.deleteLater()


@pytest.mark.skipif(not DESKTOP, reason="Requires Qt WebEngine with a GPU")
def test_the_view_compiles_a_texture_read_from_a_late_uv_set(qt_app, tmp_path):
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QMainWindow
    from workshop.desktop.display_view import DisplayView
    from workshop.scene import EnvironmentSource, Snapshot

    # Meshes merged from many models carry up to six UV sets; three.js shaders read four.
    box = trimesh.creation.box((3, 3, 3))
    box.visual = trimesh.visual.TextureVisuals(
        uv=(box.vertices[:, :2] + 1.5) / 3, image=Image.new("RGB", (16, 16), (230, 20, 20))
    )

    def late_set(document):
        for primitive in document["meshes"][0]["primitives"]:
            first = primitive["attributes"]["TEXCOORD_0"]
            primitive["attributes"].update({f"TEXCOORD_{n}": first for n in range(1, 6)})
        document["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] = 5

    exported, blobs = tmp_path / "import", tmp_path / "blobs"
    blobs.mkdir()
    red = io.BytesIO()
    Image.new("RGB", (16, 16), (230, 20, 20)).save(red, "PNG")
    # trimesh pads its image's view; the helper embeds a whole PNG as Blender does.
    data = glb(mesh=box, edit=late_set, image=red.getvalue())
    write_display(exported, data=data, side={"lightmaps": {}})
    display = store_display(exported, blobs)
    store = AssetStore(tmp_path / "assets")
    for ref in (display.glb, display.side):
        store.ingest(blobs / f"{ref.sha256}{SUFFIXES[ref.media_type]}", ref)
    source = EnvironmentSource(
        job_id="00000000-0000-0000-0000-000000000001",
        seed=0,
        split="train",
        description="a red box",
        content_sha256="0" * 64,
        manifest_sha256="0" * 64,
        spawn_points=((0, 0, 0),),
        bounds=((-2, -2, 0), (2, 2, 3)),
        display=display,
    )
    scene = drop_scene().model_copy(update={"source_environment": source})
    snapshot = Snapshot(device="cpu", ready=True, scene=scene, entities=scene.initial_states())
    view = DisplayView(snapshot, assets=store)
    window = QMainWindow()
    window.setCentralWidget(view)
    window.resize(640, 360)
    window.show()
    loaded, failed, logged = [], [], []
    view.model_changed.connect(lambda: loaded.append(True))
    view.page().javaScriptConsoleMessage = lambda level, message, line, source: logged.append(
        message
    )
    view.render_failed.connect(failed.append)

    def wait(condition, seconds=60):
        loop = QEventLoop()
        timer = QTimer()
        timer.timeout.connect(lambda: loop.quit() if condition() or failed else None)
        timer.start(50)
        QTimer.singleShot(seconds * 1000, loop.quit)
        loop.exec()
        timer.stop()

    wait(lambda: loaded)
    assert not failed and loaded
    drawn = []
    view.page().runJavaScript("workshop.capture()", 0, drawn.append)
    wait(lambda: drawn)
    # Every shader compiled: none reads a texture set three.js lacks.
    assert drawn and not [m for m in logged if "Shader Error" in m or "not valid" in m]
    view.release()
    window.close()
    window.deleteLater()
