"""The evaluation video: the recorded rollout drawn with the editor's own look.

The worker renders the frames it records for the native replay. It poses the same
scene the replay shows (policy_scene) in the editor's render model, with Workshop's
lighting, shadows and the project's textures, renders each frame offscreen with
MuJoCo, and streams the frames into an MP4 with mediapy. mjlab points mediapy at
the ffmpeg that imageio-ffmpeg bundles, so no system ffmpeg is needed. mjlab's own
VideoRecorder would keep every frame in memory and draw only the physics model.
"""

from pathlib import Path

NAME = "evaluation.mp4"
WIDTH, HEIGHT = 1280, 720


def caption(image, text):
    """`text` drawn in the top left corner of an RGB frame."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    picture = Image.fromarray(image)
    draw = ImageDraw.Draw(picture)
    font = ImageFont.load_default(size=24)
    draw.text(
        (26, 22), text, font=font, fill=(242, 242, 242), stroke_width=2, stroke_fill=(0, 0, 0)
    )
    return np.asarray(picture)


def contact_sheet(path, seconds, columns=4, rows=3, width=400):
    """The evaluation video as one JPEG for a model to judge the motion by: frames spread
    evenly over its `seconds`, tiled in a grid, each keeping its caption's time. None when
    there is no video. The ffmpeg that imageio-ffmpeg bundles does the sampling."""
    import subprocess

    import imageio_ffmpeg

    path = Path(path)
    if not path.is_file():
        return None
    rate = columns * rows / max(seconds, 0.001)
    done = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            f"fps={rate:.6f},scale={width}:-2,tile={columns}x{rows}",
            "-frames:v",
            "1",
            "-q:v",
            "4",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-",
        ],
        capture_output=True,
        timeout=60,
    )
    return done.stdout if done.returncode == 0 and done.stdout else None


def project_assets(directory):
    """The project's asset store for a job folder in <project>/.workshop/training."""
    from ..assets import AssetStore

    folder = Path(directory).resolve().parents[2] / "assets"
    return AssetStore(folder) if folder.is_dir() else None


def grid(view, center, spacing=0.5, reach=6.0):
    """Floor lines fixed to the world around `center`. The camera follows the robot,
    so without marks on a plain floor a walking robot looks as if it stood still."""
    import mujoco
    import numpy as np

    color = np.array((0.62, 0.65, 0.7, 1.0), dtype=np.float32)
    for axis in (0, 1):
        across = 1 - axis
        first = np.floor((center[axis] - reach) / spacing) * spacing
        for value in np.arange(first, center[axis] + reach, spacing):
            if view.ngeom >= view.maxgeom:
                return
            start, end = np.zeros(3), np.zeros(3)
            start[axis] = end[axis] = value
            start[across], end[across] = center[across] - reach, center[across] + reach
            start[2] = end[2] = 0.003
            geom = view.geoms[view.ngeom]
            mujoco.mjv_initGeom(
                geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), color
            )
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 1.5, start, end)
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR
            view.ngeom += 1


def pose(built, data, snapshot):
    """Place every moving entity of a snapshot in the render model, as the viewport does."""
    import mujoco

    for entity in snapshot.entities:
        address = built.roots.get(entity.id)
        if address is None:
            continue
        data.qpos[address : address + 7] = (*entity.position, *entity.quaternion)
        mujoco.mju_normalize4(data.qpos[address + 3 : address + 7])
        for joint in entity.joints:
            data.qpos[built.joints[entity.id][joint.name]] = joint.position
    mujoco.mj_kinematics(built.model, data)
    # Kinematics alone leaves lights at the origin with no direction.
    mujoco.mj_comPos(built.model, data)
    mujoco.mj_camlight(built.model, data)


def filmed(job, frames, label, *, evaluation=True, size=(WIDTH, HEIGHT), follow=0.15):
    """Each recorded frame drawn with the editor's look in the world the job evaluated
    (or, without `evaluation`, trained) in, the camera following the robot, and captioned
    with `label(frame)`. `follow` is how far the camera moves toward the robot per frame."""
    import mujoco
    import numpy as np

    from ..desktop.render_model import compile_render_model, geom_capacity
    from ..render_look import focus_shadows, scene_flags
    from .replay import policy_scene, policy_snapshot

    width, height = size
    scene = policy_scene(job, evaluation=evaluation)
    # Rough patches, stairs and generated worlds mark the ground themselves.
    flat = scene.terrain.kind == "flat" and scene.source_environment is None
    built = compile_render_model(scene, project_assets(job.directory))
    model = built.model
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    data = mujoco.MjData(model)
    gl = mujoco.GLContext(width, height)
    gl.make_current()
    try:
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        view = mujoco.MjvScene(model, maxgeom=geom_capacity(model))
        options, camera = mujoco.MjvOption(), mujoco.MjvCamera()
        camera.distance, camera.elevation, camera.azimuth = 2.2, -15.0, 130.0
        rect = mujoco.MjrRect(0, 0, width, height)
        pixels = np.empty((height, width, 3), dtype=np.uint8)
        focus = np.array(frames[0]["position"], dtype=float)
        # Height follows slowly so jumps stay visible.
        rate = np.array((follow, follow, follow / 5))
        for frame in frames:
            pose(built, data, policy_snapshot(job, scene, frame))
            focus += rate * (np.asarray(frame["position"]) - focus)
            camera.lookat[:] = focus
            mujoco.mjv_updateScene(
                model, data, options, None, camera, mujoco.mjtCatBit.mjCAT_ALL, view
            )
            if flat:
                grid(view, focus)
            scene_flags(view)
            focus_shadows(view, context, camera.lookat, camera.distance, built.baked)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, context)
            mujoco.mjr_render(rect, view, context)
            mujoco.mjr_readPixels(pixels, None, rect, context)
            yield caption(np.flipud(pixels), label(frame))
        context.free()
    finally:
        gl.free()


def render(job, frames, title, fps):
    """Write the job's evaluation video from its recorded frames."""
    import mediapy

    directory = Path(job.directory)
    partial = directory / "evaluation.partial.mp4"
    with mediapy.VideoWriter(partial, shape=(HEIGHT, WIDTH), fps=fps, codec="h264", crf=20) as out:
        for image in filmed(job, frames, lambda frame: f"{title} · {frame['time']:.1f} s"):
            out.add_image(image)
    partial.replace(directory / NAME)
    return directory / NAME


# A picture of training in progress, drawn from training environment 0's recent motion.
PROGRESS = "progress.jpg"
RECENT = "recent.json"
# How much of the robot's latest simulated time the picture covers.
RECENT_SECONDS = 12.0


def spread(items, count):
    """At most `count` items, evenly spaced from the first to the last."""
    items = list(items)
    if len(items) <= count:
        return items
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def progress_sheet(job, samples, columns=4, rows=3, width=400):
    """Frames of training environment 0's recent motion spread over the samples, drawn
    as the evaluation video is and tiled into one JPEG; each says its iteration and the
    environment's episode, which changes when it resets."""
    from io import BytesIO

    from PIL import Image

    picks = spread(samples, columns * rows)
    height = round(width * HEIGHT / WIDTH)
    sheet = Image.new("RGB", (columns * width, rows * height))
    images = filmed(
        job,
        picks,
        lambda frame: f"Iteration {frame['iteration']} · episode {frame['episode'] + 1}",
        evaluation=False,
        size=(WIDTH // 2, HEIGHT // 2),
        follow=1.0,
    )
    for index, image in enumerate(images):
        tile = Image.fromarray(image).resize((width, height), Image.Resampling.LANCZOS)
        sheet.paste(tile, ((index % columns) * width, (index // columns) * height))
    output = BytesIO()
    sheet.save(output, "JPEG", quality=85)
    return output.getvalue()


def main():
    """Render a running job's progress sheet from its recent motion: one headless
    process per picture, as the worker renders the evaluation video."""
    import argparse
    import json

    from .files import write_bytes
    from .models import TrainingJob

    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    job = TrainingJob.model_validate_json(parser.parse_args().manifest.read_text())
    directory = Path(job.directory)
    samples = json.loads((directory / RECENT).read_text())["samples"]
    write_bytes(directory / PROGRESS, progress_sheet(job, samples))


if __name__ == "__main__":
    main()
