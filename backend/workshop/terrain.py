"""Shared physical/render terrain geometry delegated to mjlab's generators."""

from .scene import SceneDefinition, TerrainDefinition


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


def terrain_generator_cfg(definition: TerrainDefinition):
    """mjlab's generator for a terrain. With levels, a row of patches whose difficulty
    rises to the terrain's own settings, for mjlab's terrain-level curriculum."""
    from mjlab.terrains import BoxOpenStairsTerrainCfg, HfRandomUniformTerrainCfg
    from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

    if definition.levels > 1 and definition.kind != "hurdles":
        raise ValueError("Only hurdles terrain has difficulty levels so far.")
    if definition.kind == "hurdles":
        terrain = hurdle_course(definition)
    elif definition.kind == "stairs":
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
        raise ValueError("Flat terrain uses the existing ground plane.")
    return TerrainGeneratorCfg(
        seed=definition.seed,
        size=(definition.size, definition.size),
        sub_terrains={definition.kind: terrain},
        curriculum=definition.levels > 1,
        difficulty_range=(0, 1) if definition.levels > 1 else (1, 1),
        num_rows=definition.levels,
        num_cols=1,
    )


def add_world_geometry(
    spec, scene: SceneDefinition, assets=None, renderer="classic", terrain=True
) -> tuple[str, ...]:
    """Add world geometry; returns IDs of entities shown without their appearance.

    `renderer` is the one that will draw this model: the editor's classic OpenGL or
    the robot cameras' mujoco_warp, which light baked surfaces differently. Without
    `terrain`, mjlab's terrain entity has already added the generated terrain.
    """
    import mujoco

    from .geometry import add_geometry
    from .render_look import DEFAULT_SUN, SUN_AMBIENT, SUN_DIFFUSE

    source = scene.source_environment
    # Imported scenes keep their authored sun, so shadows fall as designed.
    sun = source.sun_direction if source and source.sun_direction else DEFAULT_SUN
    baked = assets is not None and any(
        surface.lighting == "baked"
        for entity in scene.entities
        if entity.mesh
        for surface in entity.mesh.surfaces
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
    elif scene.terrain.kind != "flat":
        terrain_body = spec.body("terrain")
    else:
        terrain_body = spec.worldbody.add_body(name="terrain")
    from .geometry import heightfield_spacing

    missing = []
    spacing = heightfield_spacing(scene.entities)
    for entity in scene.entities:
        if not entity.mass:
            body = (
                terrain_body
                if entity.shape == "plane"
                else terrain_body.add_body(
                    name=entity.id, pos=entity.position, quat=entity.quaternion
                )
            )
            if not add_geometry(
                body,
                entity,
                name=entity.id,
                spec=spec,
                assets=assets,
                lighting=(renderer, sun),
                ground_spacing=spacing,
            ):
                missing.append(entity.id)
            if entity.shape == "plane" and scene.source_environment:
                # Imported worlds provide their own physical floor. Retain the
                # logical ground entity without adding an invisible flat fallback.
                geom = spec.geom(entity.id)
                geom.contype = geom.conaffinity = 0
                geom.group = 5
                geom.rgba = [0, 0, 0, 0]
    return tuple(missing)


def terrain_goal(definition):
    import mujoco
    from mjlab.terrains.terrain_generator import TerrainGenerator

    generator = TerrainGenerator(terrain_generator_cfg(definition))
    generator.compile(mujoco.MjSpec())
    return tuple(float(x) for x in generator.terrain_origins[0, 0])
