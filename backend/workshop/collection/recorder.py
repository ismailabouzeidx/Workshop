"""Owner-thread acquisition and a bounded writer for immutable dataset episodes."""

import json
import queue
import shutil
import subprocess
import threading
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

from ..cameras import encode_camera
from ..training.files import write_json
from .models import (
    CollectionReport,
    DatasetSummary,
    ExportStatus,
    RecordingStatus,
)
from .setup import prepare_tools


class EpisodeWriter:
    """Only the writer touches open sample files. A hidden episode is never exportable."""

    def __init__(self, folder, header, scene):
        self.id = uuid4()
        self.folder = folder / f".{self.id}.partial"
        self.folder.mkdir(parents=True)
        self.header = header
        self.queue = queue.Queue(maxsize=32)
        self.failure = None
        self.frames = 0
        self.preview = None
        self.thread = threading.Thread(
            target=self._run, args=(scene,), name="workshop-dataset-writer", daemon=True
        )
        self.thread.start()

    def put(self, transition, image=None):
        if self.failure:
            raise RuntimeError(self.failure)
        try:
            self.queue.put((transition, image), timeout=1)
        except queue.Full as error:
            raise RuntimeError(
                "Dataset writer could not keep up. The take is incomplete."
            ) from error
        self.frames += image is not None

    def _run(self, scene):
        try:
            (self.folder / "scene.json").write_text(scene.model_dump_json())
            with (self.folder / "steps.jsonl").open("w") as steps:
                while (item := self.queue.get()) is not None:
                    transition, image = item
                    if image is not None:
                        encoded = encode_camera(image)
                        stem = f"{transition['step']:09d}"
                        for key, suffix in (
                            ("rgb_png", ".png"),
                            ("segmentation_png", ".mask.png"),
                            ("depth_npy", ".depth.npy"),
                        ):
                            data = encoded.pop(key)
                            if data is not None:
                                (self.folder / (stem + suffix)).write_bytes(data)
                        # The fixed instance legend lives once in the episode header.
                        encoded.pop("objects")
                        self.preview = str(self.folder / (stem + ".png"))
                        transition["camera"] = encoded
                        transition["image"] = stem
                    steps.write(json.dumps(transition, allow_nan=False) + "\n")
        except Exception as error:
            self.failure = str(error) or type(error).__name__

    def close(self, outcome, step, interruption=None):
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self.thread.join()
        if interruption or self.failure:
            write_json(
                self.folder / "interrupted.json",
                {
                    **self.header,
                    "end_step": step,
                    "reason": interruption or self.failure,
                },
            )
            if self.failure:
                raise RuntimeError(f"Dataset writer failed: {self.failure}")
            return
        if outcome == "discard":
            shutil.rmtree(self.folder)
            return
        write_json(
            self.folder / "episode.json",
            {
                **self.header,
                "id": str(self.id),
                "outcome": outcome,
                "end_step": step,
                "frames": self.frames,
            },
        )
        self.folder.rename(self.folder.parent / str(self.id))


class Recorder:
    def __init__(self, root):
        self.root = Path(root)
        self.writer = None
        self.request = None
        self.first_step = 0
        self.stride = 1
        self.message = ""
        self.export = None
        self._export_thread = None
        self._catalog = None
        self._catalog_stamp = None

    def _library(self):
        summaries = []
        for path in sorted(self.root.glob("*/dataset.json")):
            spec = json.loads(path.read_text())
            receipts = [
                json.loads(p.read_text()) for p in path.parent.glob("episodes/[!.]*/episode.json")
            ]
            latest = max(receipts, key=lambda e: e["started_at"], default=None)
            preview = (
                path.parent / "episodes" / latest["id"] / f"{latest['start_step']:09d}.png"
                if latest
                else None
            )
            summaries.append(
                DatasetSummary(
                    name=path.parent.name,
                    episodes=len(receipts),
                    frames=sum(e["frames"] for e in receipts),
                    fps=spec["fps"],
                    formats=spec["formats"],
                    preview_path=str(preview) if preview else None,
                )
            )
        return summaries

    def report(self):
        # Another project client may have finalized an episode since our last read.
        try:
            stamp = (self.root / ".updated").stat().st_mtime_ns
        except FileNotFoundError:
            stamp = None
        if self._catalog is None or stamp != self._catalog_stamp:
            self._catalog_stamp = stamp
            if self.export is None:
                receipts = self.root.glob("*/exports/[!.]*/workshop.json")
                last = max(receipts, key=lambda p: p.stat().st_mtime_ns, default=None)
                if last:
                    episodes = json.loads(last.read_text())["episodes"]
                    self.export = ExportStatus(
                        episodes=len(episodes),
                        frames=sum(e["frames"] for e in episodes),
                        dataset=last.parents[2].name,
                        format=last.parent.name.split("-", 1)[0],
                        status="ready",
                        path=str(last.parent.resolve()),
                    )
            self._catalog = self._library()
        recording = None
        if self.writer:
            recording = RecordingStatus(
                id=self.writer.id,
                frames=self.writer.frames,
                preview_path=self.writer.preview,
                **self.request.model_dump(
                    include={"dataset", "task", "camera_id", "robot_id", "fps"}
                ),
            )
        return CollectionReport(
            recording=recording, datasets=self._catalog, export=self.export, message=self.message
        )

    def start(self, request, snapshot, engine, step):
        if self.writer:
            raise ValueError("Finish the current recording before starting another.")
        if engine is None or (request.scene_version, request.episode) != (
            snapshot.scene.version,
            snapshot.episode,
        ):
            raise ValueError("Prepare the scene and use its current scene version and episode.")
        camera = next((c for c in snapshot.scene.cameras if c.id == request.camera_id), None)
        if not camera:
            raise ValueError("Select an existing scene camera.")
        robot = None
        channels = {}
        if request.robot_id:
            robot = next((e for e in snapshot.scene.entities if e.id == request.robot_id), None)
            if not robot or robot.controller not in ("home_hold", "source_position"):
                raise ValueError("Select a robot with joint position control for a demonstration.")
            channels = engine.recording_channels(robot.id)
        elif not camera.segmentation:
            raise ValueError("Vision collection needs a camera with instance segmentation enabled.")
        folder = self.root / request.dataset
        folder.mkdir(parents=True, exist_ok=True)
        spec = {
            "version": 1,
            "fps": request.fps,
            "camera_id": camera.id,
            "width": camera.width,
            "height": camera.height,
            "depth": camera.depth,
            "robot_type": robot.asset_id if robot else None,
            "controller": robot.controller if robot else None,
            **channels,
            "formats": (["lerobot"] if robot else []) + (["coco"] if camera.segmentation else []),
        }
        with FileLock(folder / ".schema.lock", timeout=3):
            path = folder / "dataset.json"
            if path.exists() and json.loads(path.read_text()) != spec:
                raise ValueError(
                    "This dataset uses different channels or FPS. Choose another name."
                )
            if not path.exists():
                write_json(path, spec)
                (self.root / ".updated").touch()
        self._catalog = None
        self.stride = round(1 / (request.fps * snapshot.timestep))
        self.first_step = step
        self.request = request
        self.writer = EpisodeWriter(
            folder / "episodes",
            {
                "task": request.task,
                "robot_id": request.robot_id,
                "scene_id": snapshot.scene.id,
                "scene_version": snapshot.scene.version,
                "episode": snapshot.episode,
                "seed": snapshot.scene.terrain.seed,
                "timestep": snapshot.timestep,
                "device": snapshot.device,
                "start_step": step,
                "executions": {},
                "camera": camera.model_dump(),
                "versions": {
                    package: version(package)
                    for package in ("mjlab", "mujoco-core", "mujoco-warp", "ruckig")
                },
                "started_at": datetime.now(UTC).isoformat(),
            },
            snapshot.scene,
        )
        self.message = "Recording on the simulation clock."
        try:
            if not robot:
                self.writer.put(
                    {"step": step, "time": step * snapshot.timestep}, self.image(engine)
                )
        except Exception:
            self.stop("discard", step)
            raise

    def execution(self, action):
        if not self.writer or action.request.entity_id != self.request.robot_id:
            return
        records = self.writer.header["executions"]
        key = str(action.id)
        if key not in records or records[key]["status"] != action.status:
            records[key] = action.model_dump(mode="json")

    def image(self, engine):
        sample = engine.read_camera(self.request.camera_id)
        if not sample["appearance_complete"]:
            self.writer.header["appearance_complete"] = False
            self.message = (
                "Recording with reduced sensor textures. Frames carry appearance_complete=false."
            )
        if sample["segmentation"] is None and self.writer.header["camera"]["segmentation"]:
            raise ValueError("The camera did not return its instance mask.")
        if "objects" not in self.writer.header:
            self.writer.header["objects"] = sample["objects"]
        return sample

    def sample_due(self, step):
        return (step - self.first_step) % self.stride == 0

    def stop(self, outcome, step):
        writer = self.writer
        if not writer.frames and outcome != "discard":
            raise ValueError("Advance the simulation before saving, or discard the empty episode.")
        self.writer = None
        self._catalog = None
        self.request = None
        try:
            writer.close(outcome, step)
        except Exception as error:
            self.message = f"Could not save the episode. {error}"
            raise
        if outcome != "discard":
            (self.root / ".updated").touch()
        self.message = (
            "Episode discarded."
            if outcome == "discard"
            else f"Saved {writer.frames} frames · {outcome}."
        )

    def interrupt(self, reason, step):
        if self.writer:
            try:
                self.writer.close("discard", step, interruption=reason)
            except Exception as error:
                reason = f"{reason} ({error})"
            self.writer = self.request = None
            self._catalog = None
            self.message = f"Recording interrupted. {reason}"

    def start_export(self, request):
        if self._export_thread and self._export_thread.is_alive():
            raise ValueError("A dataset export is already running.")
        folder = self.root / request.dataset
        path = folder / "dataset.json"
        if not path.is_file() or request.format not in json.loads(path.read_text())["formats"]:
            raise ValueError("Choose a saved dataset that supports this format.")
        episodes = sorted(
            (json.loads(p.read_text()) for p in folder.glob("episodes/[!.]*/episode.json")),
            key=lambda e: e["started_at"],
        )
        if not episodes:
            raise ValueError("Save an episode before exporting.")
        destination = folder / "exports" / f"{request.format}-{uuid4().hex[:10]}"
        destination.parent.mkdir(exist_ok=True)
        job = ExportStatus(
            dataset=request.dataset,
            format=request.format,
            status="exporting",
            episodes=len(episodes),
            frames=sum(e["frames"] for e in episodes),
        )
        self.export = job

        def run():
            temporary = destination.with_name("." + destination.name + ".partial")
            try:
                # Run as a standalone script so the SDK uses its own compatible NumPy and Torch.
                result = subprocess.run(
                    [
                        str(prepare_tools()),
                        "-I",
                        str(Path(__file__).with_name("export.py")),
                        str(folder),
                        request.format,
                        str(temporary),
                    ],
                    input=json.dumps([e["id"] for e in episodes]),
                    capture_output=True,
                    text=True,
                )
                if result.returncode:
                    raise RuntimeError((result.stderr.strip() or "Exporter exited early.")[-1200:])
                temporary.rename(destination)
                self.export = job.model_copy(
                    update={"status": "ready", "path": str(destination.resolve())}
                )
            except Exception as error:
                self.export = job.model_copy(update={"status": "failed", "error": str(error)})
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)

        self._export_thread = threading.Thread(target=run, name="workshop-dataset-export")
        self._export_thread.daemon = False
        self._export_thread.start()
