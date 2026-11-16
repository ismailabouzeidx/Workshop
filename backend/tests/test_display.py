"""The display files an environment build exports, checked before a project keeps them."""

import io
import json
import struct

import numpy as np
import pytest
import trimesh
from PIL import Image
from workshop.assets import SUFFIXES, AssetStore
from workshop.external.display import check_glb, store_display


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
