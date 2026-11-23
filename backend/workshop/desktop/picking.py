"""Map a viewport hit on packed scenery to the object shown in the inspector."""

from dataclasses import dataclass, field

import mujoco
import numpy as np

from ..scene import EntityDefinition, EntityState, rotated


@dataclass
class ObjectIndex:
    objects: dict[str, tuple[EntityDefinition, EntityState]] = field(default_factory=dict)
    # geom id -> one integer per triangle, indexing names
    faces: dict[int, np.ndarray] = field(default_factory=dict)
    names: list[str] = field(default_factory=list)


def index_objects(definition, model):
    index = ObjectIndex()
    bounds, labels, legacy = {}, {}, []
    for entity in definition.entities:
        if not entity.mesh or entity.mass:
            continue
        rotation = np.array([rotated(entity.quaternion, axis) for axis in np.eye(3)])
        for number, surface in enumerate(entity.mesh.surfaces):
            name = entity.id if number == 0 else f"{entity.id}_surface_{number}"
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom < 0 or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = model.geom_dataid[geom]
            if (
                model.mesh_facenum[mesh] != surface.triangles
                or model.mesh(mesh).name != f"surface_{surface.mesh.sha256[:24]}"
            ):
                continue  # This surface is being drawn as a proxy.
            if not surface.objects:
                if definition.source_environment and entity.id.startswith("asset_"):
                    legacy.append(geom)
                continue
            faces = np.empty(surface.triangles, dtype=np.int32)
            start = 0
            for part in surface.objects:
                key = f"@{part.name}"
                if key not in labels:
                    labels[key] = len(index.names)
                    index.names.append(key)
                faces[start : part.end] = labels[key]
                start = part.end
                low, high = np.array(part.low), np.array(part.high)
                center = (high + low) / 2 @ rotation + entity.position
                half = (high - low) / 2 @ np.abs(rotation)
                a, b = center - half, center + half
                if key in bounds:
                    a = np.minimum(bounds[key][0], a)
                    b = np.maximum(bounds[key][1], b)
                bounds[key] = a, b
            index.faces[geom] = faces
    if legacy:
        _connected_parts(model, legacy, index, bounds)
    for key, (low, high) in bounds.items():
        entity = EntityDefinition(
            id=key,
            name=key[1:],
            shape="mesh",
            size=high - low,
            position=(low + high) / 2,
            color="#bbbbbb",
        )
        index.objects[key] = (entity, EntityState(id=key, position=entity.position))
    return index


def _mesh_arrays(model, geom):
    mesh = model.geom_dataid[geom]
    vertex, face = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
    return (
        model.mesh_vert[vertex : vertex + model.mesh_vertnum[mesh]],
        model.mesh_face[face : face + model.mesh_facenum[mesh]],
    )


def _connected_parts(model, geoms, index, bounds):
    """Old imports discarded names. Weld adjacent triangles across material and tile seams."""
    from trimesh.graph import connected_component_labels
    from trimesh.grouping import unique_rows

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    vertices, triangles, offset = [], [], 0
    for geom in geoms:
        verts, faces = _mesh_arrays(model, geom)
        vertices.append(verts @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])
        triangles.append(faces + offset)
        offset += len(verts)
    vertices = np.vstack(vertices)
    unique, welded = unique_rows(vertices, digits=4)
    vertices = vertices[unique]
    faces = welded[np.vstack(triangles)]
    labels = connected_component_labels(
        np.vstack((faces[:, :2], faces[:, 1:])), node_count=len(vertices)
    )
    face_labels = labels[faces[:, 0]]
    # Ignore any padding vertices inserted for MuJoCo's minimum mesh size.
    used, dense = np.unique(face_labels, return_inverse=True)
    low = np.full((labels.max() + 1, 3), np.inf)
    high = -low
    np.minimum.at(low, labels, vertices)
    np.maximum.at(high, labels, vertices)
    base = len(index.names)
    for number, component in enumerate(used, start=1):
        key = f"~Mesh part {number}"
        index.names.append(key)
        bounds[key] = low[component], high[component]
    start = 0
    for geom, faces in zip(geoms, triangles, strict=True):
        end = start + len(faces)
        index.faces[geom] = (dense[start:end] + base).astype(np.int32)
        start = end


def hit_object(built, data, geom, point):
    owner = built.geom_entities.get(geom)
    groups = built.object_index.faces.get(geom) if built.object_index else None
    if groups is None:
        return owner
    if groups.min() == groups.max():
        return built.object_index.names[groups[0]]
    # MuJoCo keeps OBJ face order but centers and rotates the compiled mesh.
    model = built.model
    verts, faces = _mesh_arrays(model, geom)
    local = (np.ravel(point) - data.geom_xpos[geom]) @ data.geom_xmat[geom].reshape(3, 3)
    triangles = verts[faces]
    candidates = np.flatnonzero(
        np.all(
            (triangles.min(axis=1) <= local + 1e-4) & (triangles.max(axis=1) >= local - 1e-4),
            axis=1,
        )
    )
    if not len(candidates):
        return owner
    from trimesh.triangles import closest_point

    near = closest_point(triangles[candidates], np.broadcast_to(local, (len(candidates), 3)))
    face = candidates[np.argmin(np.linalg.norm(near - local, axis=1))]
    return built.object_index.names[groups[face]]
