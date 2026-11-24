"""CPU render-model construction from the same specs used by physics."""

from dataclasses import dataclass, field

import mujoco
import numpy as np

from ..assets import MissingAsset
from ..geometry import HEADLIGHT_AMBIENT, HEADLIGHT_DIFFUSE, entity_spec
from ..scene import SceneDefinition, group_of
from ..terrain import add_world_geometry
from .picking import ObjectIndex, index_objects

# The studio's floor, a light concrete grey under the studio sun.
FLOOR = (0.44, 0.45, 0.47)
# Grid, outline and annotation lines drawn on top of the model's own geoms.
DECORATION_GEOMS = 512


def geom_capacity(model) -> int:
    """Scene slots for every geom a view can show; hidden groups use none."""
    visible = int(np.count_nonzero((model.geom_group != 3) & (model.geom_group != 5)))
    return max(1024, visible + DECORATION_GEOMS)


def sky_horizon(png: bytes):
    """The average color of a skybox cross's horizon band, for fog and haze."""
    import io

    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(png)) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
    face = pixels.shape[0] // 3
    # The middle row of faces holds the four horizontal views; take a band at eye level.
    band = pixels[face + int(0.45 * face) : face + int(0.55 * face)]
    return tuple(float(v) for v in band.reshape(-1, 3).mean(axis=0))


def apply_look(spec: mujoco.MjSpec, scene: SceneDefinition, assets=None) -> None:
    """The scene's lights, sky, exposure and air as Filament draws them (worlds.look), and a
    soft finish for geoms without a material of their own."""
    from ..worlds import look

    visual = spec.visual
    visual.global_.fovy = (
        scene.look.opening_view.fovy if scene.look and scene.look.opening_view else 45
    )
    visual.quality.shadowsize = 4096
    # mujoco_warp's robot cameras read the classic headlight; Filament has its own fill.
    visual.headlight.ambient = [HEADLIGHT_AMBIENT] * 3
    visual.headlight.diffuse = [HEADLIGHT_DIFFUSE] * 3
    visual.headlight.specular = [0.05, 0.05, 0.05]
    source = scene.source_environment
    sky = None
    if source is not None and source.sky is not None and assets is not None:
        try:
            sky = assets.read(source.sky)
        except MissingAsset:
            sky = None  # The studio dome stands in for a sky file that went missing.
    look.apply(spec, scene, assets)
    if sky is not None and scene.look is None:
        # A Blender-built environment's own sky, rendered as MuJoCo's cube cross.
        for texture in list(spec.textures):
            if texture.name in ("workshop_dome", "workshop_dome_light"):
                spec.delete(texture)
        for light in list(spec.lights):
            if light.name == "workshop_dome_light":
                spec.delete(light)
        look.add_sky(spec, "workshop_dome", sky, look.STUDIO_FILL, True)
    # Geoms without their own material get a soft, low-gloss finish instead of
    # MuJoCo's plastic default. Its rgba matches the default geom color, so the
    # renderer keeps using each geom's own color.
    spec.add_material(
        name="workshop_matte",
        rgba=[0.5, 0.5, 0.5, 1],
        specular=0.12,
        shininess=0.15,
        metallic=0.0,
        roughness=0.65,
    )
    # The bare ground is rough: a glossy plane mirrored the sky like water at grazing angles.
    spec.add_material(
        name="workshop_ground",
        rgba=[1, 1, 1, 1],
        specular=0.05,
        shininess=0.05,
        metallic=0.0,
        roughness=0.95,
    )
    for geom in spec.geoms:
        if not geom.material:
            plane = geom.type == mujoco.mjtGeom.mjGEOM_PLANE
            geom.material = "workshop_ground" if plane else "workshop_matte"


@dataclass(frozen=True)
class RenderModel:
    definition: SceneDefinition
    model: mujoco.MjModel
    roots: dict[str, int]
    joints: dict[str, dict[str, int]]
    geom_entities: dict[int, str]
    # Entities drawn without their stored appearance (missing or altered files).
    missing: tuple[str, ...] = ()
    # Materials whose textures hold baked lighting; they never cast live shadows.
    baked: frozenset[int] = frozenset()
    object_index: ObjectIndex | None = None
    ball_joints: dict[str, list[tuple[int, str, str, int]]] = field(default_factory=dict)


def painted(spec):
    """Materials from model files written before PBR (robots' among them) as the paint or
    plastic they are: left unset, Filament draws a white arm as polished chrome under a
    sky's image light. A file's shininess becomes smoothness."""
    for material in spec.materials:
        if material.metallic < 0:
            material.metallic = 0.0
            material.roughness = float(min(0.85, max(0.4, 1.0 - material.shininess)))


def compile_render_model(definition: SceneDefinition, assets=None, *, picking=False) -> RenderModel:
    spec = mujoco.MjSpec()
    for entity in definition.entities:
        if entity.mass:
            frame = spec.worldbody.add_frame()
            spec.attach(entity_spec(entity, assets), prefix=f"{entity.id}/", frame=frame)
    # Scene cameras, which the viewport draws as small frustums where they look; a
    # robot file's own cameras (such as a tracking view) are not part of the scene.
    for camera in list(spec.cameras):
        spec.delete(camera)
    for camera in definition.cameras:
        parent = (
            spec.body(f"{camera.entity_id}/{camera.body}") if camera.entity_id else spec.worldbody
        )
        if parent is not None:
            parent.add_camera(
                name=f"camera/{camera.id}",
                pos=camera.position,
                quat=camera.quaternion,
                fovy=camera.fovy,
            )
    missing = add_world_geometry(spec, definition, assets)
    if (
        definition.terrain.kind == "stairs"
        and not definition.source_environment
        and any(e.shape == "plane" for e in definition.entities)
    ):
        # mjlab's stair borders are buried boxes with their tops flush with the ground.
        # Draw the ground once and keep those boxes available for collision inspection.
        for geom in spec.body("terrain").geoms:
            if geom.type == mujoco.mjtGeom.mjGEOM_BOX and abs(geom.pos[2] + geom.size[2]) < 1e-8:
                geom.group = 3
    apply_look(spec, definition, assets)
    painted(spec)
    model = spec.compile()
    # MuJoCo scales the near clipping plane with the model's extent; imported
    # grounds reach tens of meters, which would clip the floor in front of a robot.
    model.vis.map.znear = min(model.vis.map.znear, 0.02 / max(model.stat.extent, 1e-6))
    # Camera glyphs about 3 cm across, whatever the scene's size.
    model.vis.scale.camera = 0.03 / max(model.stat.meansize, 1e-6)
    roots, joints, owners = {}, {}, {}
    for entity in definition.entities:
        if entity.mass:
            root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{entity.id}/root")
            if root >= 0:  # An arm's base is bolted where the scene puts it.
                roots[entity.id] = int(model.jnt_qposadr[root])
            joints[entity.id] = {
                joint.name: int(model.jnt_qposadr[model.joint(f"{entity.id}/{joint.name}").id])
                for joint in entity.initial_joints
            }
        elif not entity.copies:  # A group's copies are mapped by their bodies below.
            geom_id = model.geom(entity.id).id
            owners[geom_id] = entity.id
            if (
                entity.shape == "plane"
                and not definition.source_environment
                and (not definition.look or definition.look.show_ground_plane)
            ):
                model.geom_rgba[geom_id] = (*FLOOR, 1)
                # Drawn out to the haze, so the floor has no edge; physics planes are
                # endless anyway.
                model.geom_size[geom_id, :2] = 150
    static = {entity.id for entity in definition.entities if not entity.mass}
    for index, body_id in enumerate(model.geom_bodyid):
        name = model.body(int(body_id)).name
        if "/" in name:
            owners[index] = name.split("/", 1)[0]
        elif name == "terrain":
            owners[index] = "ground"
        elif group_of(name) in static:
            # Each static copy owns its own MuJoCo body and material surfaces.
            owners[index] = name
    baked = frozenset(i for i in range(model.nmat) if model.material(i).name.startswith("baked_"))
    objects = index_objects(definition, model) if picking else None
    balls = {}
    for joint in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_BALL):
        body = int(model.jnt_bodyid[joint])
        entity_id, _, child = model.body(body).name.partition("/")
        parent = model.body(int(model.body_parentid[body])).name.partition("/")[2]
        balls.setdefault(entity_id, []).append((int(model.jnt_qposadr[joint]), child, parent, body))
    return RenderModel(definition, model, roots, joints, owners, missing, baked, objects, balls)


def pose(built, data, snapshot):
    """Place every moving entity of a snapshot in the render model, as the viewport does."""
    for entity in snapshot.entities:
        if entity.id not in built.joints:
            continue
        address = built.roots.get(entity.id)
        if address is not None:  # A fixed base has no root to place.
            data.qpos[address : address + 7] = (*entity.position, *entity.quaternion)
            mujoco.mju_normalize4(data.qpos[address + 3 : address + 7])
        for joint in entity.joints:
            data.qpos[built.joints[entity.id][joint.name]] = joint.position
        if entity.id in built.ball_joints and entity.bodies:
            rotations = {body.name: body.quaternion for body in entity.bodies}
            for address, child, parent, body_id in built.ball_joints[entity.id]:
                # child_world = parent_world * body_rest_rotation * joint_rotation.
                if child in rotations and parent in rotations:
                    rest, inverse = np.empty(4), np.empty(4)
                    mujoco.mju_mulQuat(rest, rotations[parent], built.model.body_quat[body_id])
                    mujoco.mju_negQuat(inverse, rest)
                    mujoco.mju_mulQuat(data.qpos[address : address + 4], inverse, rotations[child])
    mujoco.mj_kinematics(built.model, data)
    # Kinematics alone leaves lights at the origin with no direction.
    mujoco.mj_comPos(built.model, data)
    mujoco.mj_camlight(built.model, data)
