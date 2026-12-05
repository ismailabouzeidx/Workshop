# Collect training data in Workshop

Type the request in Workshop’s main prompt and press **Send**. For example, “Please record a Go2 moving its front right leg on a blue mat for VLA training” or “Collect labeled images of boxes falling onto a warehouse floor.” The agent can stage the setting, choose a camera, perform the supported action and export the resulting dataset. The chat shows the first captured frame, episode and frame counts, and an **Open dataset** link. The **Record a demonstration** starter puts an editable example in the same composer.

![A recording request in Workshop’s main chat composer](images/workshop-recording-composer.png)

### Manual recording

Open **Data collection** in the project toolbar for direct control or to inspect an agent's take.

1. Name the dataset. For a robot demonstration, enter the task instruction. Select a saved scene camera, or use **Add overhead camera** for a world-fixed camera looking down at the origin.
2. Select **Vision only** for labeled images. Select a position-controlled robot for joint demonstrations. Set the camera sample rate and click **Record episode**.
3. Play, step, or run the robot's usual movement tools. Switch the preview between RGB and colored instance masks. The frame counter follows the simulation. A vision episode can also consist of the single starting view.
4. Select the observed outcome and click **Save episode**, or **Discard take** to retry. Finish the take before changing or resetting the scene. Reuse the dataset name to append another episode with compatible channels.
5. Open **Datasets**, select the dataset and format, then click **Export dataset**. **Open export folder** opens the finished result. Each export includes the saved episodes available when it started and has its own directory.

![A Go2 demonstration being recorded in the native Data collection panel](images/workshop-data-collection.png)

## Agent and MCP controls

The built-in agent discovers the `datasets` group. The same tools are available through the existing [MCP server](agents.md#drive-workshop-from-another-agent-mcp). For example, ask the agent to “record the pick-and-place from the bench camera, mark the outcome, and export the demonstration for LeRobot.”

| Tool | Arguments and result |
| --- | --- |
| `start_recording` | Pass `dataset`, `camera_id`, the current `scene_version` and `episode` from `observe`, and optionally `fps` and `robot_id`. Supply `task` for a robot demonstration. Returns `recording.id`. |
| `stop_recording` | Pass that ID as `recording_id` and an optional `outcome` of `completed`, `success`, `failure`, or `discard`. |
| `dataset_status` | Call with `{}` for active acquisition, saved counts, supported formats, and latest export status or error. |
| `export_dataset` | Pass the dataset name and `format` of `lerobot` or `coco`. Poll `dataset_status` for `export.path`. |

A session has one recorder. Start from either the editor or an agent and finish from either using the recording ID. An agent can call `add_camera`, `simulate`, `move_joints` or the arm planning tools as appropriate. With stdio, open the intended project. To drive the world currently visible in the editor, connect to its hosted MCP endpoint.

For a single frame with boxes, add or select a camera with **segmentation enabled**,
pause the scene, and call `capture_camera` with its camera ID. The capture works on
CPU or CUDA. Each visible object's `bbox` is `[x, y, width, height]` in image pixels
from the top-left. Open **Cameras → Bounding boxes** for the annotated sensor frame.
The MCP result also includes the preview path and coordinates.

## Training formats

**LeRobotDataset v3.0** includes RGB video in `observation.images.<camera_id>`, measured joint positions in `observation.state`, velocities in `observation.velocity`, absolute joint position references in `action`, and each episode’s task instruction. As in LeRobot’s own datasets, the camera is an MP4 under `videos/` (AV1, a keyframe every two frames for random access; about a tenth of the size of the PNGs, near-identical at 37 dB on a recorded take), beside the Parquet data, task and episode indices, statistics, and timestamps relative to the first sample. A camera with an odd width or height, which video cannot encode, is stored as lossless images inside the Parquet instead. Joint channel names and order are in `meta/info.json`. Training code can open the directory directly; LeRobot decodes the frames. [LeRobot dataset format](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("workshop/my-dataset", root=export_directory)
frame = dataset[0]
```

**COCO instances** includes RGB PNGs and `annotations.json` with visible bounding boxes in pixel `[x, y, width, height]`, areas, compressed RLE instance masks, class names, and stable Workshop object IDs. The `semantic/` PNGs contain dataset-wide class IDs with background 0. Each COCO image names its semantic mask and records its calibration, scene episode, and step. Multiple objects sharing a label keep separate instances. A camera must have segmentation enabled for this export. [COCO mask API](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/mask.py)

## Timing and storage

Projects store acquisition and exports under `.workshop/datasets/<name>/`. Each saved episode includes its scene definition, identity, terrain seed, software versions, task, outcome, and camera calibration. `steps.jsonl` links samples to their RGB, optional metric depth, and optional 16-bit instance maps. A frame's `appearance_complete` flag identifies reduced sensor textures in large scenes. Each export's `workshop.json` maps its episodes back to this evidence.

Demonstrations record each control tick. State and camera samples are read at step *t*, after the executor writes the references for the upcoming integration. The trace contains the position and velocity references, each physics substep’s MuJoCo actuator controls, then the measured joint state and contact count at *t + 1*. LeRobot rows sample this trace at the chosen rate. Pausing generates no additional rows. A selected robot needs joint position control, and each dataset uses one camera and a fixed channel layout. The VLA action space is an absolute joint-position command in the robot’s native joint coordinates.

A bounded queue feeds the writer. Saved episodes and exported directories become visible by atomic rename. Interrupted takes stay outside the training export. No data is uploaded.

## Export tools

Recording uses the regular Workshop physics runtime. The first export from chat, MCP or the editor prepares its dependencies in the background using `uv` on PATH. It needs internet access on a fresh installation. To prepare the tools ahead of time, use **Datasets → Set up export tools** or run the following from a checkout.

```bash
PYTHONPATH=backend .venv/bin/python -m workshop.collection.setup
```

The installer uses Python 3.13 and a CPU-only export environment under `$WORKSHOP_DATA/dataset-tools` (default `artifacts/dataset-tools` in a checkout). It installs LeRobot 0.7.0 with its dataset extra (Apache-2.0) and pycocotools 2.0.11 (FreeBSD license). LeRobot’s NumPy constraint differs from the simulator pin, so the exporter runs in a separate process. To use an existing compatible environment, set `WORKSHOP_DATASET_PYTHON` to its Python executable before launching Workshop.
