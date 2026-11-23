"""Real-looking task objects from the asset catalog.

A task object's shape and size are its physics, and a model gives it its look. For
shape "mesh" the model's convex parts collide as well, split the way imported scenes
are (colliders.py). trimesh reads the model's glTF once; the result is kept beside
Poly Haven's download as Workshop mesh geometry with content-addressed surface files.
Jobs copy those files into the project's asset store, so the editor, replays and
evaluation videos draw the real model.
"""

import io

import numpy as np

from ..external import catalogs, polyhaven
from ..external.colliders import hull_mesh, hull_of, merge_hulls, part_hulls, thin
from ..external.importer import MAX_SURFACE_TRIANGLES, proxy_mesh, surface_obj
from ..external.worker import store_blob
from ..meshes import validate_geometry
from ..scene import MeshAppearance, MeshGeometry, TriangleMesh

# glTF is Y-up; Workshop is Z-up.
UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def folder(model):
    return polyhaven.cache_root() / "models" / model / "workshop"


def parts(model):
    """The model's textured meshes at real size, Z-up and centered on their bounds."""
    import trimesh

    polyhaven.fetch(model)
    root = polyhaven.cache_root() / "models" / model
    scene = trimesh.load(root / f"{model}_1k.gltf", force="scene")
    loaded = []
    for mesh in scene.dump(concatenate=False):
        material = getattr(mesh.visual, "material", None)
        loaded.append(
            (
                mesh.vertices @ UP.T,
                mesh.vertex_normals @ UP.T,
                np.asarray(mesh.faces),
                getattr(mesh.visual, "uv", None),
                getattr(material, "baseColorTexture", None),
            )
        )
    low = np.min([vertices.min(axis=0) for vertices, *_ in loaded], axis=0)
    high = np.max([vertices.max(axis=0) for vertices, *_ in loaded], axis=0)
    center = (low + high) / 2
    return [(vertices - center, *rest) for vertices, *rest in loaded]


def triangle_mesh(mesh):
    return TriangleMesh(vertices=mesh.vertices.tolist(), faces=mesh.faces.tolist())


def polyhaven_model(model):
    """Whether `model` is one of Poly Haven's (fetched on demand, as before); the other
    sources' models convert through the world tools' converter."""
    return catalogs.source_of(model) is None


def geometry(model, scale=1.0, colliding=False):
    """The model as Workshop mesh geometry at `scale`, centered on its middle. Its
    colliders are the model's convex parts when `colliding`, otherwise only its overall
    hull. Models from the other catalog sources (Amazon's, Google's scans, Objaverse) keep
    their own PBR materials and CoACD parts (worlds.convert)."""
    if colliding or not polyhaven_model(model):
        # A bowl must keep its hollow to hold what is put in it; the converter cuts
        # concave pieces of any size.
        from ..worlds.convert import convert

        if polyhaven_model(model):
            polyhaven.fetch(model)  # Downloaded on demand, as before.
        return convert(model, scale, centered=True).geometry
    path = folder(model) / f"{scale:.4f}-{'parts' if colliding else 'look'}.json"
    if path.is_file():
        return MeshGeometry.model_validate_json(path.read_text())
    # Downloaded first: Poly Haven's fetch moves the model into a folder of its own.
    loaded = parts(model)
    blobs = folder(model) / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    surfaces, points, faces, offset = [], [], [], 0
    for vertices, normals, triangles, uv, image in loaded:
        vertices = vertices * scale
        texture = None
        if image is not None:
            data = io.BytesIO()
            image.convert("RGB").save(data, "JPEG", quality=92)
            texture = store_blob(
                blobs,
                data.getvalue(),
                "image/jpeg",
                width=image.width,
                height=image.height,
                source=f"https://polyhaven.com/a/{model}",
                license=polyhaven.LICENSE,
            )
        for start in range(0, len(triangles), MAX_SURFACE_TRIANGLES):
            batch = triangles[start : start + MAX_SURFACE_TRIANGLES]
            data = surface_obj(vertices[batch], normals[batch], None if uv is None else uv[batch])
            surfaces.append(
                MeshAppearance(
                    mesh=store_blob(blobs, data, "model/obj"),
                    triangles=len(batch),
                    texture=texture,
                )
            )
        points.append(vertices)
        faces.append(triangles + offset)
        offset += len(vertices)
    points, faces = np.vstack(points), np.vstack(faces)
    if colliding:
        hulls = merge_hulls(part_hulls(points, faces, seed=0))
    else:
        hulls = [hull_of(points)]
    meshes = [hull_mesh(thin(*hull)[0]) for hull in hulls[:64]]
    result = validate_geometry(
        MeshGeometry(
            visual=proxy_mesh(meshes),
            colliders=tuple(triangle_mesh(mesh) for mesh in meshes),
            surfaces=tuple(surfaces),
        )
    )
    path.write_text(result.model_dump_json())
    return result


def extent(model):
    """The model's size along x, y and z in meters."""
    if not polyhaven_model(model):
        from ..worlds.convert import convert

        return np.asarray(convert(model, centered=True).size)
    vertices = np.array(geometry(model).visual.vertices)
    return vertices.max(axis=0) - vertices.min(axis=0)


def fitted(model, shape, size):
    """The model's look scaled to fit inside a box or sphere of `size`."""
    bounds = np.full(3, 2 * size[0]) if shape == "sphere" else np.asarray(size)
    return geometry(model, float(np.min(bounds / extent(model))))


def publish(model, mesh, store):
    """Copy a model geometry's surface files into a project's asset store."""
    from ..assets import AssetStore
    from ..worlds.convert import folder as converted

    caches = (
        AssetStore(converted(model) / "workshop-world" / "blobs"),
        AssetStore(folder(model) / "blobs"),
    )
    for surface in mesh.surfaces:
        for ref in (surface.mesh, surface.texture, surface.orm):
            if ref is None:
                continue
            path = next((c.path(ref) for c in caches if c.path(ref).is_file()), caches[0].path(ref))
            store.ingest(path, ref)
