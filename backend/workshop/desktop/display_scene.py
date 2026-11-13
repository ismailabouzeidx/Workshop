"""What the editor's three.js view draws, from the same render model as the MuJoCo view.

The payload lists every visible geom with its pose, material and mesh, so robots, props
and primitives look and move exactly as physics has them; an environment with a display
file (its authored scene as glTF, with a light-only lightmap) is drawn from that file
instead, and its collision hulls stay behind, invisible, to answer clicks. Qt-free.
"""

import io
from dataclasses import dataclass, field
from itertools import product

import mujoco
import numpy as np

# Collision proxies (3) and imported collision hulls (5) are not drawn.
HIDDEN_GROUPS = (3, 5)
HULL_GROUP = 5
# Reflection probes per environment variant and spawn: its rooms do not change.
_PROBES: dict = {}


@dataclass
class ViewScene:
    version: int
    payload: dict
    # Files the page fetches from <base>/<version>/<name>: (bytes, media type).
    files: dict[str, tuple[bytes, str]] = field(default_factory=dict)
    # Geoms that move with physics, posed every frame, and the scene cameras' ids.
    dynamic: tuple[int, ...] = ()
    cameras: tuple[int, ...] = ()


def _png(pixels: np.ndarray) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    mode = {1: "L", 3: "RGB", 4: "RGBA"}[pixels.shape[2]]
    Image.fromarray(pixels.squeeze(2) if mode == "L" else pixels, mode).save(
        buffer, "PNG", compress_level=1
    )
    return buffer.getvalue()


def _textures(model, files, base):
    """2D textures as PNG, in MuJoCo's row order (the page reads them without flipping)."""
    index, entries = {}, []
    for t in range(model.ntex):
        if model.tex_type[t] != mujoco.mjtTexture.mjTEXTURE_2D:
            continue
        w, h, c = int(model.tex_width[t]), int(model.tex_height[t]), int(model.tex_nchannel[t])
        start = int(model.tex_adr[t])
        pixels = np.asarray(model.tex_data[start : start + w * h * c], np.uint8).reshape(h, w, c)
        name = f"texture-{t}.png"
        files[name] = (_png(pixels), "image/png")
        index[t] = len(entries)
        entries.append({"url": f"{base}/{name}"})
    return index, entries


def _materials(model, texture_index):
    rgb = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
    materials = []
    for i in range(model.nmat):
        texid = int(model.mat_texid[i][rgb])
        materials.append(
            {
                "rgba": [float(v) for v in model.mat_rgba[i]],
                "emission": float(model.mat_emission[i]),
                "specular": float(model.mat_specular[i]),
                "shininess": float(model.mat_shininess[i]),
                "texture": texture_index.get(texid, -1),
                "repeat": [float(v) for v in model.mat_texrepeat[i]],
                "uniform": bool(model.mat_texuniform[i]),
                # The classic view's baked look: the texture already holds the light.
                "baked": model.material(i).name.startswith("baked_"),
            }
        )
    return materials


def mesh_arrays(model, m, positions_only=False):
    """One mesh's corners for drawing: indexed when MuJoCo keeps one normal and texture
    coordinate per vertex, else one entry per face corner."""
    v0, vn = int(model.mesh_vertadr[m]), int(model.mesh_vertnum[m])
    f0, fn = int(model.mesh_faceadr[m]), int(model.mesh_facenum[m])
    n0, nn = int(model.mesh_normaladr[m]), int(model.mesh_normalnum[m])
    t0, tn = int(model.mesh_texcoordadr[m]), int(model.mesh_texcoordnum[m])
    vertices = np.asarray(model.mesh_vert[v0 : v0 + vn], np.float32)
    faces = np.asarray(model.mesh_face[f0 : f0 + fn], np.int64)
    if positions_only:
        return {"indexed": True, "positions": vertices, "index": faces.astype(np.uint32)}
    normals = np.asarray(model.mesh_normal[n0 : n0 + nn], np.float32)
    face_normals = np.asarray(model.mesh_facenormal[f0 : f0 + fn], np.int64)
    has_uv = t0 >= 0 and tn > 0
    uvs = np.asarray(model.mesh_texcoord[t0 : t0 + tn], np.float32) if has_uv else None
    face_uvs = np.asarray(model.mesh_facetexcoord[f0 : f0 + fn], np.int64) if has_uv else None
    same = nn == vn and np.array_equal(face_normals, faces)
    if has_uv:
        same = same and tn == vn and np.array_equal(face_uvs, faces)
    if same:
        return {
            "indexed": True,
            "positions": vertices,
            "normals": normals,
            "uvs": uvs,
            "index": faces.astype(np.uint32),
        }
    return {
        "indexed": False,
        "positions": vertices[faces].reshape(-1, 3),
        "normals": normals[face_normals].reshape(-1, 3),
        "uvs": uvs[face_uvs].reshape(-1, 2) if has_uv else None,
    }


def _mesh_file(arrays):
    parts = [arrays["positions"].astype(np.float32).ravel()]
    if arrays.get("normals") is not None:
        parts.append(arrays["normals"].astype(np.float32).ravel())
    if arrays.get("uvs") is not None:
        parts.append(arrays["uvs"].astype(np.float32).ravel())
    data = b"".join(p.tobytes() for p in parts)
    if arrays["indexed"]:
        data += arrays["index"].astype(np.uint32).ravel().tobytes()
    return data


def _pose(data, g):
    return [float(v) for v in (*data.geom_xpos[g], *data.geom_xmat[g])]


def room_probes(entities, source):
    """The environment's reflection probes and floor plan, found once per variant."""
    from ..external.rooms import reflection_probes

    key = (str(source.job_id), source.seed, tuple(source.spawn_points[0]))
    if key not in _PROBES:
        _PROBES[key] = reflection_probes(entities, source)
    return _PROBES[key]


def build_view_scene(built, data, display=None, base="workshop://scene") -> ViewScene:
    """The payload for one scene version; `data` holds the poses to start from and
    `display` the environment's display files as URLs (glb, sky, side), if any."""
    model, definition = built.model, built.definition
    version = definition.version
    files: dict[str, tuple[bytes, str]] = {}
    base = f"{base}/{version}"
    texture_index, textures = _textures(model, files, base)
    materials = _materials(model, texture_index)
    environment_parts = set()
    if display is not None:
        # The display file draws the environment's static parts.
        environment_parts = {e.id for e in definition.entities if e.shape == "mesh" and not e.mass}
    meshes, mesh_index, hfields, geoms, dynamic = [], {}, [], [], []
    for g in range(model.ngeom):
        entity = built.geom_entities.get(g)
        group = int(model.geom_group[g])
        proxy = entity in environment_parts
        if proxy and group != HULL_GROUP:
            continue  # Drawn by the display file.
        if not proxy and group in HIDDEN_GROUPS:
            continue
        rgba = [float(v) for v in model.geom_rgba[g]]
        if rgba[3] <= 0 and not proxy:
            continue
        kind = int(model.geom_type[g])
        entry = {
            "entity": entity,
            "type": kind,
            "size": [float(v) for v in model.geom_size[g]],
            "material": int(model.geom_matid[g]),
            "rgba": rgba,
            "proxy": proxy,
            "dynamic": bool(model.body_weldid[model.geom_bodyid[g]] != 0),
            "pose": _pose(data, g),
        }
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            m = int(model.geom_dataid[g])
            key = (m, proxy)
            if key not in mesh_index:
                arrays = mesh_arrays(model, m, positions_only=proxy)
                name = f"mesh-{m}{'-proxy' if proxy else ''}.bin"
                files[name] = (_mesh_file(arrays), "application/octet-stream")
                mesh_index[key] = len(meshes)
                meshes.append(
                    {
                        "url": f"{base}/{name}",
                        "indexed": arrays["indexed"],
                        "count": int(len(arrays["positions"])),
                        "triangles": int(len(arrays["index"]))
                        if arrays["indexed"]
                        else int(len(arrays["positions"]) // 3),
                        "normals": arrays.get("normals") is not None,
                        "uv": arrays.get("uvs") is not None,
                    }
                )
            entry["mesh"] = mesh_index[key]
        elif kind == mujoco.mjtGeom.mjGEOM_HFIELD:
            h = int(model.geom_dataid[g])
            nrow, ncol = int(model.hfield_nrow[h]), int(model.hfield_ncol[h])
            start = int(model.hfield_adr[h])
            heights = np.asarray(model.hfield_data[start : start + nrow * ncol], np.float32)
            name = f"hfield-{h}.bin"
            if name not in files:
                files[name] = (heights.tobytes(), "application/octet-stream")
                hfields.append(
                    {
                        "url": f"{base}/{name}",
                        "nrow": nrow,
                        "ncol": ncol,
                        "size": [float(v) for v in model.hfield_size[h]],
                    }
                )
            entry["hfield"] = next(i for i, f in enumerate(hfields) if f["url"].endswith(name))
        if entry["dynamic"]:
            dynamic.append(g)
        geoms.append(entry)
    cameras, camera_ids = [], []
    for camera in definition.cameras:
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, f"camera/{camera.id}")
        if index >= 0:
            camera_ids.append(index)
            cameras.append(
                {"id": camera.id, "fovy": camera.fovy, "aspect": camera.width / camera.height}
            )
    source = definition.source_environment
    # Where the view's reflections are captured: a meter above the first spawn point,
    # which the environment keeps clear, so a room reflects itself rather than the sky,
    # and in each room that probe cannot see.
    probes = None
    if display is not None and source is not None:
        probes = room_probes(definition.entities, source)
    payload = {
        "version": version,
        "look": "environment" if source is not None else "studio",
        "sun": list(source.sun_direction) if source is not None and source.sun_direction else None,
        "environment": display,
        "probes": probes,
        "textures": textures,
        "materials": materials,
        "meshes": meshes,
        "hfields": hfields,
        "geoms": geoms,
        "cameras": cameras,
        "entities": {e.id: {"shape": e.shape, "size": list(e.size)} for e in definition.entities},
    }
    return ViewScene(version, payload, files, tuple(dynamic), tuple(camera_ids))


def outline_box(entity, state):
    """Segment end points of the selection box around a box, sphere or mesh entity."""
    if entity is None or state is None or entity.shape in ("plane", "robot"):
        return []
    half = np.array(entity.size) * (1.04 if entity.shape == "sphere" else 0.52)
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.array(state.quaternion, dtype=float))
    rotation = rotation.reshape(3, 3)
    corners = list(product((-1, 1), repeat=3))
    points = []
    for index, left in enumerate(corners):
        for right in corners[index + 1 :]:
            if sum(a != b for a, b in zip(left, right, strict=True)) == 1:
                points += [*(rotation @ (np.array(left) * half) + state.position)]
                points += [*(rotation @ (np.array(right) * half) + state.position)]
    return [float(v) for v in points]


def poses(view_scene: ViewScene, data, outline=()) -> dict:
    """This frame's poses of the moving geoms and scene cameras, and the selection box."""
    geoms = [v for g in view_scene.dynamic for v in _pose(data, g)]
    cameras = [float(v) for c in view_scene.cameras for v in (*data.cam_xpos[c], *data.cam_xmat[c])]
    return {
        "version": view_scene.version,
        "geoms": geoms,
        "cameras": cameras,
        "outline": list(outline),
    }
