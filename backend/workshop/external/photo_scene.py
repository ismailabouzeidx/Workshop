"""What a photo shows: Workshop's entities at their current poses, and the camera.

Geoms are exported from the editor's own compiled MuJoCo model, so robots appear
exactly as posed. glTF is +Y up; Blender's importer turns it back into Z-up.
"""

import math

import mujoco
import numpy as np
import trimesh

Z_UP_TO_GLTF = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
DEFAULT_RGBA = np.array([0.5, 0.5, 0.5, 1], np.float32)
HIDDEN_GROUPS = (3, 5)


def linear(rgb):
    rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def geom_rgba(model, geom):
    """MuJoCo's own rule: a non-default geom color wins over its material's."""
    rgba = model.geom_rgba[geom]
    material = model.geom_matid[geom]
    if material >= 0 and np.allclose(rgba, DEFAULT_RGBA):
        return model.mat_rgba[material].copy()
    return rgba.copy()


def primitive(model, geom):
    kind, size = model.geom_type[geom], model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return trimesh.creation.box(2 * size)
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(subdivisions=3, radius=size[0])
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        mesh = trimesh.creation.icosphere(subdivisions=3)
        mesh.apply_scale(size)
        return mesh
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return trimesh.creation.capsule(height=2 * size[1], radius=size[0], count=(24, 24))
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=32)
    if kind == mujoco.mjtGeom.mjGEOM_PLANE:
        # A finite slab under the plane's surface; MuJoCo's size 0 means infinite.
        half = [value if value > 0 else 50.0 for value in size[:2]]
        return trimesh.creation.box(
            (2 * half[0], 2 * half[1], 0.002),
            trimesh.transformations.translation_matrix((0, 0, -0.001)),
        )
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        return mesh_of(model, int(model.geom_dataid[geom]), texture_of(model, geom) is not None)
    return None  # Lines and height fields are not exported.


def texture_of(model, geom):
    """The geom material's 2D color texture as an RGB image, or None."""
    from PIL import Image

    material = model.geom_matid[geom]
    if material < 0:
        return None
    texture = model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB]
    if texture < 0 or model.tex_type[texture] != mujoco.mjtTexture.mjTEXTURE_2D:
        return None
    height, width, channels = (
        model.tex_height[texture],
        model.tex_width[texture],
        model.tex_nchannel[texture],
    )
    start = model.tex_adr[texture]
    pixels = model.tex_data[start : start + height * width * channels].reshape(
        height, width, channels
    )
    return Image.fromarray(np.ascontiguousarray(pixels[..., :3]))


def mesh_of(model, mesh, textured):
    """A MuJoCo mesh with its normals and, when textured, its UVs per corner."""
    faces = model.mesh_face[
        model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]
    ]
    normal_faces = model.mesh_facenormal[
        model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]
    ]
    vertices = model.mesh_vert[model.mesh_vertadr[mesh] :][: model.mesh_vertnum[mesh]]
    normals = model.mesh_normal[model.mesh_normaladr[mesh] :]
    columns = [vertices[faces].reshape(-1, 3), normals[normal_faces].reshape(-1, 3)]
    if textured and model.mesh_texcoordadr[mesh] >= 0:
        texture_faces = model.mesh_facetexcoord[
            model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]
        ]
        columns.append(
            model.mesh_texcoord[model.mesh_texcoordadr[mesh] :][texture_faces].reshape(-1, 2)
        )
    unique, inverse = np.unique(np.hstack(columns), axis=0, return_inverse=True)
    mesh = trimesh.Trimesh(
        unique[:, :3], inverse.reshape(-1, 3), vertex_normals=unique[:, 3:6], process=False
    )
    if unique.shape[1] == 8:
        # MuJoCo keeps image-top-left UVs; trimesh flips V again when writing glTF.
        mesh.metadata["uv"] = np.column_stack([unique[:, 6], 1 - unique[:, 7]])
    return mesh


def entities_glb(model, data, skip_bodies=()):
    """GLB of every visible geom outside `skip_bodies`, at its current world pose."""
    scene = trimesh.Scene(base_frame="world")
    shared, materials = {}, {}
    for geom in range(model.ngeom):
        if model.geom_group[geom] in HIDDEN_GROUPS or model.geom_bodyid[geom] in skip_bodies:
            continue
        rgba = geom_rgba(model, geom)
        if rgba[3] <= 0:
            continue
        image = texture_of(model, geom)
        key = (
            int(model.geom_type[geom]),
            int(model.geom_dataid[geom]),
            *model.geom_size[geom],
            image is not None,
        )
        if key not in shared:
            mesh = primitive(model, geom)
            if mesh is None:
                continue
            shared[key] = mesh
        texture = int(model.mat_texid[model.geom_matid[geom], 1]) if image is not None else -1
        material = materials.get((tuple(np.round(rgba, 4)), texture))
        if material is None:
            material = materials[(tuple(np.round(rgba, 4)), texture)] = (
                trimesh.visual.material.PBRMaterial(
                    baseColorFactor=[*linear(rgba[:3]), float(rgba[3])],
                    baseColorTexture=image,
                    metallicFactor=0.0,
                    roughnessFactor=0.6,
                )
            )
        mesh = shared[key].copy()
        uv = shared[key].metadata.get("uv") if image is not None else None
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
        pose = np.eye(4)
        pose[:3, :3] = data.geom_xmat[geom].reshape(3, 3)
        pose[:3, 3] = data.geom_xpos[geom]
        name = model.geom(geom).name or f"geom_{geom}"
        scene.add_geometry(mesh, geom_name=f"{name}_{geom}", transform=Z_UP_TO_GLTF @ pose)
    if not scene.geometry:
        return None
    return scene.export(file_type="glb")


def photo_camera(camera, fovy):
    """Position and orientation of MuJoCo's free camera, for Blender."""
    azimuth, elevation = math.radians(camera.azimuth), math.radians(camera.elevation)
    forward = np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
    )
    position = np.asarray(camera.lookat) - camera.distance * forward
    return {"position": position.tolist(), "forward": forward.tolist(), "fovy": float(fovy)}
