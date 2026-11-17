"""Primitive geometry shared by mjlab construction and the native viewport.

This module builds model descriptions only. It never advances physical state.
"""

import logging
import math

import mujoco
import numpy as np

from .scene import EntityDefinition

logger = logging.getLogger(__name__)
# The headlight every render model gets (render_model.apply_look), which baked_finish
# accounts for, and how much a robot's live shadow darkens a baked surface, at most.
HEADLIGHT_AMBIENT, HEADLIGHT_DIFFUSE = 0.22, 0.3
BAKED_SHADOW = 0.45
# MuJoCo's usual sliding, torsional and rolling friction, for entities without their own.
FRICTION = (0.8, 0.005, 0.0001)


def baked_finish(facing, sun, renderer="editor"):
    """Material color and emission that show a lightmap's texels as baked.

    The editor's calibration was made for MuJoCo's classic OpenGL renderer, which drew the
    editor before Filament: it adds emission and the headlight in one pass and each
    shadow-casting light in another, all multiplied by the texture. Splitting the texel's brightness
    between them keeps lit pixels at the baked value while a robot's shadow, which
    removes the sun pass, still darkens the surface (by up to BAKED_SHADOW).

    mujoco_warp ignores emission and light intensities: it multiplies the texture by
    half a sky/ground ambient term plus the sun's cosine, so the color divides that out.
    Warp colors may exceed 1, which MuJoCo accepts for materials.
    """
    from .terrain import SUN_AMBIENT, SUN_DIFFUSE

    normal = np.asarray(facing, float)
    normal /= max(np.linalg.norm(normal), 1e-9)
    light = -np.asarray(sun, float)
    light /= max(np.linalg.norm(light), 1e-9)
    cosine = max(0.0, float(normal @ light))
    if renderer == "warp":
        sky = 0.5 * (normal[2] + 1)
        ambient = np.array([0.4, 0.4, 0.45]) * sky + np.array([0.1, 0.1, 0.12]) * (1 - sky)
        return (*(1 / (0.5 * ambient + cosine)), 1.0), 0.0
    share = SUN_AMBIENT + SUN_DIFFUSE * cosine
    depth = min(BAKED_SHADOW, 0.9 * share)
    color = depth / share
    # The headlight's diffuse part depends on view; average it over typical angles.
    emission = (1 - depth) / color - (HEADLIGHT_AMBIENT + 0.5 * HEADLIGHT_DIFFUSE)
    return (color, color, color, 1.0), float(np.clip(emission, 0, 1))


def add_geometry(
    body,
    entity: EntityDefinition,
    name: str = "visual",
    *,
    spec=None,
    assets=None,
    lighting=("editor", (0.3, -0.3, -1.0)),
    ground_spacing=0.0,
    visual=True,
    textured=True,
) -> bool:
    """Add an entity's geometry; False when its stored appearance could not be shown.

    `lighting` is (renderer, sun direction), which baked surfaces are calibrated to;
    `ground_spacing` the finest heightfield cells the scene allows (heightfield_spacing).
    Without `visual`, a mesh entity brings only what collides (training, which draws
    nothing); without `textured`, its surfaces keep their shapes in its own color.
    """
    if entity.shape == "mesh":
        return add_mesh_geometry(
            spec,
            body,
            entity,
            name,
            assets,
            lighting,
            ground_spacing,
            visual=visual,
            textured=textured,
        )
    kinds = {
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
        "plane": mujoco.mjtGeom.mjGEOM_PLANE,
    }
    size = (
        [entity.size[0], 0, 0] if entity.shape == "sphere" else [value / 2 for value in entity.size]
    )
    if entity.shape == "plane":
        size[2] = 0.1
    color = [int(entity.color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    primitive = body.add_geom(
        name=name,
        type=kinds[entity.shape],
        size=size,
        rgba=[*color, 1],
        mass=entity.mass,
        friction=list(entity.friction or FRICTION),
    )
    # A primitive may wear a real model's look and still collide as the primitive;
    # physics-only compiles never load the look.
    if entity.mesh is not None and entity.mesh.surfaces and assets is not None and spec:
        if add_surfaces(spec, body, entity, f"{name}_look", assets, lighting, textured):
            primitive.group = 3  # Hidden, as collision shapes are.
    return True


# The geom fields Workshop sets (add_geometry), copied to each further copy of a group.
GEOM_FIELDS = (
    "type",
    "size",
    "pos",
    "quat",
    "rgba",
    "mass",
    "friction",
    "condim",
    "margin",
    "gap",
    "solref",
    "solimp",
    "priority",
    "group",
    "contype",
    "conaffinity",
    "meshname",
    "material",
    "hfieldname",
)


def add_group(spec, parent, entity: EntityDefinition, **options) -> bool:
    """A group's copies (scene.expanded), each a static body of its own under `parent`
    named by the copy's id. The first is built as any entity is, which adds the shared
    meshes, textures and materials once; the others take copies of its geoms, so a park's
    hundred trees cost one tree's assets. A group with nothing to collide with (ground
    cover) is left out of models nothing draws (no assets: training, checks). Takes
    add_geometry's options; False when the appearance could not be shown."""
    from .scene import expanded

    if options.get("assets") is None and not entity.mesh.colliders:
        return True
    first, *others = expanded([entity])
    template = parent.add_body(name=first.id, pos=first.position, quat=first.quaternion)
    shown = add_geometry(template, first, name=first.id, spec=spec, **options)
    for copy in others:
        body = parent.add_body(name=copy.id, pos=copy.position, quat=copy.quaternion)
        for geom in template.geoms:
            body.add_geom(
                name=copy.id + geom.name[len(first.id) :],
                **{field: getattr(geom, field) for field in GEOM_FIELDS},
            )
    return shown


def box_of(mesh):
    """Half-size and centre of a collider that is an axis-aligned box (exactly its eight
    corners), or None. MuJoCo's analytic box contacts are exact and steady where the
    convex contacts of a huge flat hull are not: a robot could stand on a 30 m path
    hull but fell over on the 120 m lawn hull under it."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if len(vertices) != 8:
        return None
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    size = high - low
    if np.any(size <= 1e-6):
        return None
    corners = np.array(
        [[(high, low)[(i >> axis) & 1][axis] for axis in range(3)] for i in range(8)]
    )
    apart = np.abs(vertices[:, None, :] - corners[None, :, :]).max(axis=2)
    tolerance = 1e-4 * max(float(size.max()), 1.0)
    if np.any(apart.min(axis=1) > tolerance) or np.any(apart.min(axis=0) > tolerance):
        return None
    return (size / 2).tolist(), ((low + high) / 2).tolist()


def add_mesh_geometry(
    spec,
    body,
    entity,
    name,
    assets=None,
    lighting=("editor", (0.3, -0.3, -1.0)),
    ground_spacing=0.0,
    visual=True,
    textured=True,
) -> bool:
    if spec is None:
        raise ValueError("Mesh geometry needs the shared world specification.")
    surfaces = entity.mesh.surfaces
    shown = bool(surfaces) and assets is not None
    if shown:
        shown = add_surfaces(spec, body, entity, name, assets, lighting, textured)
    color = [int(entity.color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    if entity.mesh.heightfield is not None:
        add_heightfield(spec, body, entity, name, color, ground_spacing)
    # A movable mesh spreads its mass over its convex parts by their volume.
    volumes = [volume(mesh) for mesh in entity.mesh.colliders]
    for index, mesh in enumerate((entity.mesh.visual, *entity.mesh.colliders)):
        if index == 0 and (shown or not visual):
            continue  # The textured surface replaces the welded proxy on screen.
        box = box_of(mesh) if index else None
        if box is not None:
            body.add_geom(
                name=f"{name}_collision_{index}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=box[0],
                pos=box[1],
                group=5,
                contype=1,
                conaffinity=1,
                rgba=[*color, 1],
                mass=entity.mass * volumes[index - 1] / sum(volumes) if entity.mass else 0,
                friction=list(entity.friction or FRICTION),
            )
            continue
        mesh_name = f"{entity.id}_mesh_{index}"
        spec.add_mesh(
            name=mesh_name,
            uservert=[x for v in mesh.vertices for x in v],
            userface=[x for f in mesh.faces for x in f],
        )
        body.add_geom(
            name=name if index == 0 else f"{name}_collision_{index}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            # MuJoCo ray sensors skip fully transparent geometry. Keep physical
            # hulls opaque in hidden group 5, separate from visible group 2.
            group=2 if index == 0 else 5,
            contype=0 if index == 0 else 1,
            conaffinity=0 if index == 0 else 1,
            rgba=[*color, 1],
            mass=entity.mass * volumes[index - 1] / sum(volumes) if index and entity.mass else 0,
            friction=list(entity.friction or FRICTION),
        )
    # Only a requested-but-unavailable appearance is incomplete; physics-only
    # compiles (training, validation) never request one.
    return not surfaces or assets is None or shown


# Depth of solid under a heightfield's lowest point, so nothing tunnels through a hollow.
HEIGHTFIELD_BASE = 1.0


# mujoco_warp tests a shape against every heightfield prism (two per cell) in its bounding
# box that reaches above the shape's lowest point, keeps the first 50 in row order and
# skips the rest, so a crate on finer cells kept the contacts of its uphill side only and
# slid away. A box D wide spans fewer than D / s + 2 cells of side s along each axis.
CELLS_ACROSS_SHAPE = 4


def heightfield_spacing(entities):
    """The finest heightfield spacing the scene's movable objects allow: a quarter of the
    diagonal of their widest collision shape, which no pose makes wider, so it meets at
    most 5 x 5 cells. A 0.6 m crate needs 26 cm cells, a 5 m log 1.3 m. Robots touch the
    ground with their feet."""
    widest = 0.0
    for entity in entities:
        if not entity.mass or entity.shape == "robot":
            continue
        if entity.shape == "sphere":
            widest = max(widest, 2 * entity.size[0])
        elif entity.shape == "mesh" and entity.mesh is not None and entity.mesh.colliders:
            for collider in entity.mesh.colliders:
                widest = max(widest, float(np.linalg.norm(np.ptp(collider.vertices, axis=0))))
        else:
            widest = max(widest, math.hypot(*entity.size))
    return widest / CELLS_ACROSS_SHAPE


def add_heightfield(spec, body, entity, name, color, spacing=0.0):
    """The entity's sculpted ground as a MuJoCo heightfield in the hidden collision group,
    seen by contacts and rays like the convex shapes; no finer than `spacing`."""
    from .meshes import coarser_heights

    field = entity.mesh.heightfield
    heights = coarser_heights(field, spacing)
    low, high = float(heights.min()), float(heights.max())
    spec.add_hfield(
        name=f"{entity.id}_ground",
        size=[*field.half_size, max(high - low, 1e-6), HEIGHTFIELD_BASE],
        nrow=heights.shape[0],
        ncol=heights.shape[1],
        # MuJoCo rescales the samples to run from 0 to 1 itself.
        userdata=((heights.ravel() - low) / max(high - low, 1e-6)).tolist(),
    )
    body.add_geom(
        name=f"{name}_ground",
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname=f"{entity.id}_ground",
        pos=[field.center[0], field.center[1], field.center[2] + low],
        group=5,
        contype=1,
        conaffinity=1,
        rgba=[*color, 1],
        friction=list(entity.friction or FRICTION),
    )


def add_surfaces(spec, body, entity, name, assets, lighting, textured=True) -> bool:
    """An entity's render surfaces; without `textured`, each keeps its shape and takes the
    entity's own color instead of its textures."""
    from .assets import MissingAsset

    try:
        # Read every file first: an entity is drawn either complete or as its proxy.
        files = [
            (
                surface,
                assets.read(surface.mesh),
                textured and surface.texture and (surface.texture, assets.read(surface.texture)),
                textured and surface.orm and (surface.orm, assets.read(surface.orm)),
            )
            for surface in entity.mesh.surfaces
        ]
        textures = [
            texture
            and add_texture(
                spec, *texture, srgb=surface.color_space == "srgb", alpha=surface.cutout
            )
            for surface, _, texture, _ in files
        ]
        orms = [orm and add_texture(spec, *orm) for _, _, _, orm in files]
    except (MissingAsset, ValueError) as error:
        logger.warning("Showing %s without its appearance: %s", entity.id, error)
        return False
    for index, ((surface, mesh, _, _), texture, orm) in enumerate(
        zip(files, textures, orms, strict=True)
    ):
        # MuJoCo parses OBJ normals and UVs itself; in-memory vertex arrays would
        # drop per-face normals in 3.8.1. One file and one mesh per content hash are
        # shared by every geom that draws it: a park's nineteen trees are five meshes'
        # worth of memory, not nineteen (a 3 M triangle park took 3.6 GB to compile).
        mesh_file = f"{surface.mesh.sha256}.obj"
        mesh_name = f"surface_{surface.mesh.sha256[:24]}"
        if mesh_file not in spec.assets:
            spec.assets = {**spec.assets, mesh_file: mesh}
            spec.add_mesh(
                name=mesh_name,
                file=mesh_file,
                # Render surfaces are split at UV seams, so they are not closed solids.
                inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
            )
        rgba, specular, shininess, emission = (
            surface.tint,
            surface.specular,
            surface.shininess,
            surface.emission,
        )
        if surface.texture and not texture:
            rgba = (*(int(entity.color[i : i + 2], 16) / 255 for i in (1, 3, 5)), rgba[3])
        kind = "surface"
        if surface.lighting == "baked" and texture:
            # The texture already holds the scene's light; see baked_finish.
            rgba, emission = baked_finish(surface.facing, lighting[1], lighting[0])
            specular = shininess = 0.0
            kind = "baked"
        pbr = (
            -1.0 if surface.metallic is None else surface.metallic,
            -1.0 if surface.roughness is None else surface.roughness,
        )
        finish = (*rgba, specular, shininess, emission, *pbr)
        material = f"{kind}_{texture or 'plain'}_{orm or 'flat'}_" + "".join(
            f"{v:.3f}" for v in finish
        )
        # MjSpec.material() misses elements added after spec.attach in MuJoCo 3.8.1.
        if not any(existing.name == material for existing in spec.materials):
            added = spec.add_material(
                name=material,
                rgba=list(rgba),
                specular=specular,
                shininess=shininess,
                emission=emission,
            )
            # Filament's metal-roughness finish; -1 lets it derive one from the above.
            added.metallic, added.roughness = pbr
            role = mujoco.mjtTextureRole
            if texture:
                added.textures[role.mjTEXROLE_RGBA if surface.cutout else role.mjTEXROLE_RGB] = (
                    texture
                )
            if orm:
                added.textures[role.mjTEXROLE_ORM] = orm
        # Leave the geom color at MuJoCo's default so both renderers use the material.
        body.add_geom(
            name=name if not index else f"{name}_surface_{index}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            material=material,
            group=1 if surface.overhead else 2,
            contype=0,
            conaffinity=0,
            mass=0,
        )
    return True


def add_texture(spec, ref, data: bytes, *, srgb=False, alpha=False) -> str:
    """An image file as a model texture: sRGB for photographed colors (Filament decodes
    them), linear for data such as occlusion-roughness-metal; with alpha for cutouts."""
    import io

    import numpy as np
    from PIL import Image

    name = f"texture_{ref.sha256[:16]}{'_srgb' if srgb else ''}{'_a' if alpha else ''}"
    if any(existing.name == name for existing in spec.textures):
        return name
    with Image.open(io.BytesIO(data)) as image:
        if image.format not in ("PNG", "JPEG") or image.size != (ref.width, ref.height):
            raise ValueError(f"Texture {ref.sha256[:12]} is not the recorded image.")
        pixels = np.asarray(image.convert("RGBA" if alpha else "RGB"))
    texture = spec.add_texture(
        name=name,
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=ref.width,
        height=ref.height,
        nchannel=4 if alpha else 3,
        # Classic OpenGL and mujoco_warp interpret linear data identically.
        colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB
        if srgb
        else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR,
    )
    texture.data = pixels.tobytes()
    return name


def volume(mesh) -> float:
    """A closed triangle mesh's volume, from the divergence theorem."""
    import numpy as np

    corners = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    return abs(
        float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum())
        / 6
    )


def entity_spec(entity: EntityDefinition, assets=None, placed=True, textured=True) -> mujoco.MjSpec:
    """The entity's own model. A robot's root body takes the entity's pose unless not
    `placed`, for physics that places it itself: mjlab bolts a fixed base under a mocap
    body at that pose, so a placed root would stand twice as far out. Without `textured`,
    a model's surfaces keep their shapes in its own color (add_geometry)."""
    if entity.shape == "robot":
        from .robots import robot_spec

        spec = robot_spec(entity.asset_id)
        # Home joint positions are saved in the scene definition. The XML's
        # angle-like home ctrl values are not valid hold torques for its motors.
        for key in list(spec.keys):
            spec.delete(key)
        # Attachment drops child options; the physics adapter applies these
        # explicitly to the complete world (implicitfast, elliptic cone, impratio=100).
        spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        spec.option.impratio = 1
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
        if placed:
            spec.bodies[1].pos = entity.position
            spec.bodies[1].quat = entity.quaternion
        return spec
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="body", pos=entity.position, quat=entity.quaternion)
    body.add_freejoint(name="root")
    add_geometry(body, entity, spec=spec, assets=assets, textured=textured)
    if tuple(entity.tilt) != (1, 0, 0, 0):
        tilt = np.asarray(entity.tilt, float) / np.linalg.norm(entity.tilt)
        matrix = np.zeros(9)
        mujoco.mju_quat2Mat(matrix, tilt)
        for geom in body.geoms:
            turned = np.zeros(4)
            mujoco.mju_mulQuat(turned, tilt, np.asarray(geom.quat, float))
            geom.quat = turned
            geom.pos = matrix.reshape(3, 3) @ np.asarray(geom.pos, float)
    return spec
