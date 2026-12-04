"""Offline export worker. Only the dataset runtime imports LeRobot and the COCO API."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def samples(episode, meta, fps):
    """Reject incomplete acquisition before publishing an export."""
    stride = round(1 / (meta["timestep"] * fps))
    expected_step = meta["start_step"]
    frames = rows_read = 0
    with (episode / "steps.jsonl").open() as rows:
        for line in rows:
            row = json.loads(line)
            if meta["robot_id"] and row["step"] != meta["start_step"] + rows_read:
                raise ValueError(f"Missing control tick in episode {episode.name}.")
            rows_read += 1
            if "image" in row:
                if row["step"] != expected_step:
                    raise ValueError(f"Missing camera sample in episode {episode.name}.")
                frames += 1
                expected_step += stride
                yield row
    if frames != meta["frames"] or (
        meta["robot_id"] and rows_read != meta["end_step"] - meta["start_step"]
    ):
        raise ValueError(f"Incomplete episode {episode.name}.")


def coco(episodes, output, spec):
    from pycocotools import mask

    images, annotations, classes = [], [], {}
    (output / "images").mkdir(parents=True)
    (output / "semantic").mkdir()
    for episode, meta in episodes:
        objects = {item["value"]: item for item in meta["objects"]}
        for row in samples(episode, meta, spec["fps"]):
            number = len(images) + 1
            stem = row["image"]
            name = f"{number:09d}.png"
            shutil.copyfile(episode / f"{stem}.png", output / "images" / name)
            with Image.open(episode / f"{stem}.mask.png") as picture:
                pixels = np.asarray(picture)
            height, width = pixels.shape
            images.append(
                {
                    "id": number,
                    "file_name": f"images/{name}",
                    "height": height,
                    "width": width,
                    "episode_id": meta["id"],
                    "simulation_step": row["step"],
                    "camera": row["camera"],
                }
            )
            labels = np.zeros(int(pixels.max()) + 1, dtype=np.uint16)
            for value in np.unique(pixels):
                if value == 0:
                    continue
                obj = objects[int(value)]
                category = classes.setdefault(obj["label"], len(classes) + 1)
                labels[value] = category
                encoded = mask.encode(np.asfortranarray(pixels == value, dtype=np.uint8))
                area, box = int(mask.area(encoded)), mask.toBbox(encoded).tolist()
                encoded["counts"] = encoded["counts"].decode("ascii")
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": number,
                        "category_id": category,
                        "bbox": box,
                        "area": area,
                        "iscrowd": 0,
                        "segmentation": encoded,
                        "object_id": obj["id"],
                    }
                )
            Image.fromarray(labels[pixels]).save(output / "semantic" / name)
            images[-1]["semantic_file_name"] = f"semantic/{name}"
    with (output / "annotations.json").open("w") as file:
        json.dump(
            {
                "images": images,
                "annotations": annotations,
                "categories": [{"id": value, "name": name} for name, value in classes.items()],
            },
            file,
        )


def lerobot(episodes, output, name, spec):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    joints = spec["joints"]
    vector = {"dtype": "float32", "shape": (len(joints),), "names": joints}
    camera = f"observation.images.{spec['camera_id']}"
    # The camera as video, as LeRobot records its own datasets: an MP4 under videos/ that
    # players and the dataset viewer open, far smaller than PNGs inside the parquet. Its
    # yuv420p frames need even sides, so any other camera keeps lossless images.
    video = spec["width"] % 2 == 0 and spec["height"] % 2 == 0
    dataset = LeRobotDataset.create(
        f"workshop/{name}",
        fps=spec["fps"],
        robot_type=spec["robot_type"],
        root=output,
        use_videos=video,
        features={
            "observation.state": vector,
            "observation.velocity": vector,
            "action": vector,
            camera: {
                "dtype": "video" if video else "image",
                "shape": (spec["height"], spec["width"], 3),
                "names": ["height", "width", "channels"],
            },
        },
    )
    try:
        for episode, meta in episodes:
            for row in samples(episode, meta, spec["fps"]):
                with Image.open(episode / (row["image"] + ".png")) as picture:
                    dataset.add_frame(
                        {
                            "task": meta["task"],
                            "observation.state": np.asarray(row["position"], dtype=np.float32),
                            "observation.velocity": np.asarray(row["velocity"], dtype=np.float32),
                            "action": np.asarray(row["action"], dtype=np.float32),
                            camera: np.asarray(picture.convert("RGB")),
                        }
                    )
            dataset.save_episode()
    finally:
        dataset.finalize()
        # LeRobot stages every frame as a PNG under images/ while it writes an episode and
        # leaves the emptied folders behind, which read as a missing camera.
        staging = Path(output) / "images"
        if staging.is_dir() and not any(path.is_file() for path in staging.rglob("*")):
            shutil.rmtree(staging)


def main(folder, format_name, output, ids):
    spec = json.loads((folder / "dataset.json").read_text())
    episodes = []
    for episode_id in ids:
        episode = folder / "episodes" / episode_id
        episodes.append((episode, json.loads((episode / "episode.json").read_text())))
    if format_name == "lerobot":
        lerobot(episodes, output, folder.name, spec)
    elif format_name == "coco":
        coco(episodes, output, spec)
    else:
        raise ValueError("Unknown export format.")
    episode, meta = episodes[0]
    with Image.open(episode / f"{meta['start_step']:09d}.png") as first_frame:
        first_frame.thumbnail((144, 96))
        first_frame.save(output / "preview.png")
    # Index into the immutable original acquisition, including the full-rate control trace.
    with (output / "workshop.json").open("w") as file:
        json.dump(
            {
                "dataset": folder.name,
                "schema": spec,
                "episodes": [
                    {k: v for k, v in meta.items() if k != "objects"} for _, meta in episodes
                ],
            },
            file,
            indent=2,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), json.load(sys.stdin))
