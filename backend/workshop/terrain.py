"""Shared physical/render terrain geometry delegated to mjlab's generators."""

from .scene import SceneDefinition, TerrainDefinition

# The scene's sun when it brings none, and its light, in every view of the scene.
DEFAULT_SUN = (0.3, -0.3, -1.0)
# Texels robot cameras (mujoco_warp) draw, 128 MiB of float RGBA on the GPU.
WARP_TEXELS = 8 * 1024 * 1024
SUN_AMBIENT, SUN_DIFFUSE = 0.25, 0.8


def hurdle_course(definition: TerrainDefinition):
    """The hurdle patch for a terrain: bars from 3 cm up to its hurdle height."""
    from .hurdles import HurdlesTerrainCfg

    return HurdlesTerrainCfg(
        height_range=(min(0.03, definition.hurdle_height), definition.hurdle_height),
        size=(definition.size, definition.size),
    )


def last_hurdle(definition: TerrainDefinition):
    """How far the outermost bar's far face lies from the patch center."""
    from .hurdles import rings

    course = hurdle_course(definition)
    return (
        rings(course.size, course.platform_width, course.spacing, course.bar_width)[-1]
        + course.bar_width
    )


# Where a robot starts on a stairs or rough patch in a training grid: a flat strip this
# long before the patch's own terrain, as a single patch starts it on the ground before
# its edge. Every robot then starts at the foot of its own patch.
APPROACH = 1.2


def _ranges(definition: TerrainDefinition):
    """Each setting's [low, high] for patches: its range when the person gave one, else
    the terrain's own value. Hurdles in a row of levels rise from 3 cm, as they always
    have; otherwise nothing varies that was not asked for."""
    height = definition.hurdle_height
    hurdles = definition.hurdle_height_range or (
        (min(0.03, height), height) if definition.levels > 1 else (height, height)
    )
    return {
        "step_height": definition.step_height_range or (definition.step_height,) * 2,
        "step_width": definition.step_width_range or (definition.step_width,) * 2,
        "roughness": definition.roughness_range or (definition.roughness,) * 2,
        "hurdle_height": hurdles,
    }


def drawn(difficulty, rng, levels):
    """The difficulty a patch is built at: drawn within its row's band of `levels`, so a
    row of patches varies. mjlab gives each row one fixed difficulty (row / (levels - 1),
    0 for one row); before mjlab 1.6 it drew within the band itself."""
    row = round(difficulty * (levels - 1)) if levels > 1 else 0
    return (row + float(rng.uniform())) / levels


def _patch(definition: TerrainDefinition):
    """One patch of a training grid, its settings drawn within its row's band."""
    import dataclasses

    import numpy as np
    from mjlab.terrains import BoxOpenStairsTerrainCfg, HfRandomUniformTerrainCfg

    from .hurdles import HurdlesTerrainCfg

    ranges = _ranges(definition)
    size = (definition.size, definition.size)
    levels = definition.levels

    @dataclasses.dataclass(kw_only=True)
    class RangedHurdles(HurdlesTerrainCfg):
        def function(self, difficulty, spec, rng):
            return HurdlesTerrainCfg.function(self, drawn(difficulty, rng, levels), spec, rng)

    if definition.kind == "hurdles":
        return RangedHurdles(height_range=ranges["hurdle_height"], size=size)

    @dataclasses.dataclass(kw_only=True)
    class ApproachedStairs(BoxOpenStairsTerrainCfg):
        """mjlab's open stairs behind a flat approach strip along -x."""

        def function(self, difficulty, spec, rng):
            inner = dataclasses.replace(self, size=(self.size[0] - APPROACH, self.size[1]))
            difficulty = drawn(difficulty, rng, levels)
            output = BoxOpenStairsTerrainCfg.function(inner, difficulty, spec, rng)
            for item in output.geometries:
                if item.geom is not None:
                    item.geom.pos = np.asarray(item.geom.pos) + (APPROACH, 0.0, 0.0)
            output.origin = np.array([APPROACH / 2, self.size[1] / 2, 0.0])
            return output

    @dataclasses.dataclass(kw_only=True)
    class RangedRough(HfRandomUniformTerrainCfg):
        """mjlab's random-uniform heightfield with bumps drawn from a range; mjlab's own
        leaves difficulty unused. Robots start near its -x edge."""

        roughness_range: tuple[float, float] = (0.03, 0.03)

        def function(self, difficulty, spec, rng):
            low, high = self.roughness_range
            difficulty = drawn(difficulty, rng, levels)
            bumps = max(low + difficulty * (high - low), self.noise_step)
            inner = dataclasses.replace(self, noise_range=(-bumps, bumps))
            output = HfRandomUniformTerrainCfg.function(inner, difficulty, spec, rng)
            output.origin = np.array([0.6, self.size[1] / 2, float(output.origin[2])])
            return output

    if definition.kind == "stairs":
        return ApproachedStairs(
            step_height_range=ranges["step_height"],
            step_width_range=ranges["step_width"],
            platform_width=1.5,
            inverted=False,
            size=size,
        )
    return RangedRough(
        roughness_range=ranges["roughness"],
        noise_range=(-ranges["roughness"][1], ranges["roughness"][1]),
        noise_step=0.005,
        horizontal_scale=0.15,
        vertical_scale=0.005,
        size=size,
    )


def terrain_generator_cfg(definition: TerrainDefinition):
    """mjlab's generator for a terrain. One patch at the terrain's own settings, or for
    training a grid: a row of `levels` patches of rising difficulty (mjlab's
    terrain-level curriculum) across `patches` columns, each drawn from the terrain's
    ranges, with robots spread evenly over the columns."""
    from mjlab.terrains import BoxOpenStairsTerrainCfg, HfRandomUniformTerrainCfg
    from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

    if definition.kind == "flat":
        raise ValueError("Flat terrain uses the existing ground plane.")
    if definition.gridded:
        # One column per patch: in curriculum mode mjlab gives each sub-terrain a column
        # and spreads robots evenly over them; each patch draws within its row's band.
        patch = _patch(definition)
        return TerrainGeneratorCfg(
            seed=definition.seed,
            size=(definition.size, definition.size),
            sub_terrains={f"{definition.kind}_{i}": patch for i in range(definition.patches)},
            curriculum=True,
            difficulty_range=(0, 1),
            num_rows=definition.levels,
            num_cols=definition.patches,
        )
    if definition.kind == "stairs":
        terrain = BoxOpenStairsTerrainCfg(
            step_height_range=(definition.step_height, definition.step_height),
            step_width_range=(definition.step_width, definition.step_width),
            platform_width=1.5,
            inverted=False,
        )
    elif definition.kind == "rough":
        terrain = HfRandomUniformTerrainCfg(
            noise_range=(-definition.roughness, definition.roughness),
            noise_step=0.005,
            horizontal_scale=0.15,
            vertical_scale=0.005,
        )
    else:
        terrain = hurdle_course(definition)
    return TerrainGeneratorCfg(
        seed=definition.seed,
        size=(definition.size, definition.size),
        sub_terrains={definition.kind: terrain},
        curriculum=False,
        difficulty_range=(1, 1),
        num_rows=1,
        num_cols=1,
    )


# Space kept between generated-world variants laid side by side for training.
VARIANT_MARGIN = 4.0


def variant_generator_cfg(scenes, seed=42):
    """mjlab's generator for training across generated-world variants: each variant's
    static parts in a column of their own, centred in a square patch wide enough for
    the largest, with the patch's spawn origin at that variant's spawn point. Robots
    are spread evenly over the variants; the robot's own start height comes from the
    first scene."""
    import dataclasses

    import numpy as np
    from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeneratorCfg, TerrainOutput

    from .geometry import add_geometry, add_group, heightfield_spacing

    side = VARIANT_MARGIN + max(
        max(high[0] - low[0], high[1] - low[1])
        for low, high in (scene.source_environment.bounds for scene in scenes)
    )
    start_height = next(e for e in scenes[0].entities if e.shape == "robot").position[2]
    columns = len(scenes)

    @dataclasses.dataclass(kw_only=True)
    class WorldVariant(SubTerrainCfg):
        scene: object = None
        column: int = 0

        def function(self, difficulty, spec, rng):
            # The generator offsets only geoms it is handed, and a variant's parts are
            # rotated bodies of hulls; so the patch places itself, by the generator's own
            # layout (one row, centred on the world origin).
            corner = np.array([-side / 2, -columns * side / 2 + self.column * side])
            low, high = self.scene.source_environment.bounds
            offset = corner + side / 2 - (np.array(low[:2]) + np.array(high[:2])) / 2
            terrain = spec.body("terrain")
            spacing = heightfield_spacing(self.scene.entities)
            for entity in self.scene.entities:
                if entity.mass or entity.shape in ("robot", "plane"):
                    continue
                placed = entity.model_copy(
                    update={
                        "id": f"variant{self.column}_{entity.id}",
                        "position": (
                            entity.position[0] + offset[0],
                            entity.position[1] + offset[1],
                            entity.position[2],
                        ),
                    }
                )
                if placed.copies:
                    add_group(spec, terrain, placed, ground_spacing=spacing, visual=False)
                    continue
                body = terrain.add_body(name=placed.id, pos=placed.position, quat=placed.quaternion)
                add_geometry(
                    body, placed, name=placed.id, spec=spec, ground_spacing=spacing, visual=False
                )
            x, y, z = next(e for e in self.scene.entities if e.shape == "robot").position
            origin = (x + offset[0] - corner[0], y + offset[1] - corner[1], z - start_height)
            return TerrainOutput(origin=np.array(origin), geometries=[])

    return TerrainGeneratorCfg(
        seed=seed,
        size=(side, side),
        sub_terrains={
            f"variant_{i}": WorldVariant(scene=scene, column=i, size=(side, side))
            for i, scene in enumerate(scenes)
        },
        curriculum=True,
        difficulty_range=(0, 0),
        num_rows=1,
        num_cols=columns,
        color_scheme="none",
    )


def earthen(body, scene):
    """Generated rough ground and stairs in the color of the ground around them (its
    texture's mean once surfaced) rather than mjlab's mint and blue; hurdle bars keep theirs."""
    if scene.terrain.kind == "hurdles":
        return
    ground = next((e for e in scene.entities if e.shape == "plane"), None)
    color = ground.color if ground is not None else "#71736f"
    tone = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    for geom in body.geoms:
        geom.material = ""
        geom.rgba = [*tone, 1.0]


def warp_textured(scene) -> bool:
    """Whether robot cameras (mujoco_warp) can hold the scene's textures: it keeps every
    texture as float RGBA on the GPU, beside training. Past this budget they see each
    object in its own color on its own shape, so depth and segmentation still match what
    the editor draws."""
    from .projects import scene_textures

    return sum(t.width * t.height for t in scene_textures(scene).values()) <= WARP_TEXELS


def add_world_geometry(
    spec, scene: SceneDefinition, assets=None, renderer="editor", terrain=True, entities=True
) -> tuple[str, ...]:
    """Add world geometry; returns IDs of entities shown without their appearance.

    `renderer` is the one that will draw this model: the editor's (MuJoCo's Filament) or
    the robot cameras' mujoco_warp, which light baked surfaces differently. Training uses
    physical geometry for range sensors, including the ground outside a room. Without
    `terrain`, mjlab's terrain entity has already added the generated terrain; without
    `entities`, also the scene's own parts (training across world variants).
    """
    import mujoco

    from .geometry import add_geometry, add_group

    textured = renderer != "warp" or assets is None or warp_textured(scene)
    source = scene.source_environment
    # Imported scenes keep their authored sun, so shadows fall as designed.
    sun = source.sun_direction if source and source.sun_direction else DEFAULT_SUN
    baked = (
        textured
        and assets is not None
        and any(
            surface.lighting == "baked"
            for entity in scene.entities
            if entity.mesh
            for surface in entity.mesh.surfaces
        )
    )
    spec.worldbody.add_light(
        name="workshop_sun",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=(0, 0, 4),
        dir=sun,
        diffuse=(SUN_DIFFUSE,) * 3,
        ambient=(SUN_AMBIENT,) * 3,
        # mujoco_warp cannot exclude static geometry from its shadow rays; baked
        # scenes already hold their shadows, so robot cameras see them as baked.
        castshadow=not (baked and renderer == "warp"),
    )
    if scene.terrain.kind != "flat" and terrain:
        from mjlab.terrains.terrain_generator import TerrainGenerator

        TerrainGenerator(terrain_generator_cfg(scene.terrain)).compile(spec)
        terrain_body = spec.body("terrain")
        earthen(terrain_body, scene)
    elif scene.terrain.kind != "flat":
        terrain_body = spec.body("terrain")
    else:
        # Across world variants mjlab's terrain entity has already made the body.
        terrain_body = spec.body("terrain") or spec.worldbody.add_body(name="terrain")
    from .geometry import heightfield_spacing

    missing = []
    spacing = heightfield_spacing(scene.entities)
    for entity in scene.entities if entities else ():
        if not entity.mass:
            options = {
                "assets": assets,
                "lighting": (renderer, sun),
                "ground_spacing": spacing,
                "textured": textured,
            }
            if entity.copies:
                shown = add_group(spec, terrain_body, entity, **options)
            else:
                body = (
                    terrain_body
                    if entity.shape == "plane"
                    else terrain_body.add_body(
                        name=entity.id, pos=entity.position, quat=entity.quaternion
                    )
                )
                if entity.shape == "plane" and scene.look and not scene.look.show_ground_plane:
                    # A textured bare plane also has a decorative mesh stretching to the horizon.
                    entity = entity.model_copy(update={"mesh": None})
                shown = add_geometry(body, entity, name=entity.id, spec=spec, **options)
            if not shown or not (
                textured or entity.mesh is None or not any(s.texture for s in entity.mesh.surfaces)
            ):
                # Drawn on its own shape, but without its textures.
                missing.append(entity.id)
            if entity.shape == "plane" and scene.source_environment:
                # Imported worlds provide their own physical floor. Retain the
                # logical ground entity without adding an invisible flat fallback.
                geom = spec.geom(entity.id)
                geom.contype = geom.conaffinity = 0
                geom.group = 5
                geom.rgba = [0, 0, 0, 0]
            elif (
                entity.shape == "plane"
                and renderer != "training"
                and scene.look
                and not scene.look.show_ground_plane
            ):
                # Indoor floors enclose the workspace. Through the windows the panorama
                # supplies the distant ground, while the physical plane still supports objects.
                geom = spec.geom(entity.id)
                geom.group = 3
                geom.rgba = [0, 0, 0, 0]
    return tuple(missing)


def terrain_goal(definition):
    import mujoco
    from mjlab.terrains.terrain_generator import TerrainGenerator

    generator = TerrainGenerator(terrain_generator_cfg(definition))
    generator.compile(mujoco.MjSpec())
    return tuple(float(x) for x in generator.terrain_origins[0, 0])
