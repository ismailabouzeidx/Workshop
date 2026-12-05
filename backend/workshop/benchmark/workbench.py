"""Benchmark Workbench: what a trial needs beyond the existing benchmark (eval/workbench).

A case's starting scene is built through the same tool dispatch an MCP client uses (`ToolHost`),
its reference image is attached as the editor attaches one, and the scene it started from is
saved beside the run record so a check can tell what changed. After the run, every trial gets
the same rendered views (failures included), and dataset exports are opened with the upstream
readers. The scripted reference and the negative control of a case are plans in the case
library, played through the built-in loop by `PlanModel`, so they use the same runtime, tools,
approval gate and records as a model.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

PLAN_MODEL = "workshop-plan"
# Views rendered after every trial, the same for every configuration: from high above, a
# three-quarter view of the robot, and a person's eye from a corner.
VIEWS = ("overview", "close", "corner")
# Values a plan step can name with "$": the scene identity, and the recording a step started.
IDENTITY = ("scene_version", "episode", "scene_id", "recording_id", "job_id")


def _identity(found: dict, data) -> None:
    """Remember the latest scene identity a tool result reported."""
    if not isinstance(data, dict):
        return
    for key in IDENTITY:
        if key in data and isinstance(data[key], (int, str)):
            found[key] = data[key]
    # list_environments: the newest environment job is the one a case imported.
    jobs = data.get("jobs")
    if isinstance(jobs, list) and jobs and isinstance(jobs[-1], dict) and jobs[-1].get("id"):
        found["job_id"] = jobs[-1]["id"]
    # A training job reports itself with its own `id` beside its run and progress.
    if "id" in data and "agent_run_id" in data and "iteration" in data:
        found["job_id"] = data["id"]
    recording = data.get("recording")
    if isinstance(recording, dict) and recording.get("id"):
        found["recording_id"] = recording["id"]
    scene = data.get("scene")
    if isinstance(scene, dict):
        found.setdefault("scene_version", scene.get("version"))
        if "version" in scene:
            found["scene_version"] = scene["version"]
        if "id" in scene:
            found["scene_id"] = scene["id"]


def _fill(args: dict, found: dict) -> dict:
    """`$scene_version`, `$episode` and `$scene_id` in a plan step take the latest values."""
    return {
        key: found.get(value[1:], value)
        if isinstance(value, str) and value[1:] in IDENTITY and value.startswith("$")
        else value
        for key, value in args.items()
    }


class PlanModel(BaseChatModel):
    """A stand-in for the language model that plays a fixed plan: its tool calls in order, each
    filled with the scene identity the previous results reported, then its answer."""

    plan: list = []
    answer: str = "Done."

    @property
    def _llm_type(self) -> str:
        return PLAN_MODEL

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        found: dict = {}
        done = 0
        for message in messages:
            if isinstance(message, AIMessage):
                done += len(message.tool_calls)
            if isinstance(message, ToolMessage):
                try:
                    _identity(found, json.loads(message.content))
                except (TypeError, ValueError):
                    pass
        if done < len(self.plan):
            step = self.plan[done]
            message = AIMessage(
                content="",
                id=str(uuid4()),
                tool_calls=[
                    {
                        "name": step["tool"],
                        "args": _fill(step.get("args", {}), found),
                        "id": f"plan-{uuid4().hex[:12]}",
                    }
                ],
            )
        else:
            message = AIMessage(content=self.answer, id=str(uuid4()))
        return ChatResult(generations=[ChatGeneration(message=message)])


def _payload(result):
    if result.is_error:
        raise RuntimeError(result.content[0].text if result.content else "Tool call failed.")
    if result.structured_content is not None:
        return result.structured_content
    try:
        return json.loads(result.content[0].text)
    except (IndexError, ValueError):
        return {}


async def _with_host(runtime, work):
    from ..agents.mcp_server import ToolHost

    host = ToolHost(runtime)
    await asyncio.to_thread(host.begin)
    try:
        return await work(host)
    finally:
        await asyncio.to_thread(host.end)


def apply_fixture(runtime, calls) -> None:
    """Build a case's starting scene: each call through the MCP tool dispatch, with the scene
    identity filled in from the scene at that moment."""
    if not calls:
        return

    async def work(host):
        for call in calls:
            snapshot = runtime.environment.observe()
            found = {
                "scene_version": snapshot.scene.version,
                "episode": snapshot.episode,
                "scene_id": snapshot.scene.id,
            }
            await_result = await host.call(call.tool, _fill(dict(call.args), found))
            _payload(await_result)

    asyncio.run(_with_host(runtime, work))


def import_scene(runtime, path: Path, timeout: float = 1800):
    """Import a .blend or .glb as a person does from the editor's Environments tab, and wait
    for the job to finish; the agent then validates and loads it with its own tools."""
    import time

    job = runtime.environments.import_file(path)
    deadline = time.monotonic() + timeout
    while (job := runtime.environments.get(job.id)).status not in ("ready", "failed", "cancelled"):
        if time.monotonic() > deadline:
            raise TimeoutError(f"The import of {path.name} did not finish in {timeout:.0f} s.")
        time.sleep(1)
    if job.status != "ready":
        raise RuntimeError(f"The import of {path.name} ended {job.status}: {job.message}")
    return job


# Command-line agents run headless on the user's own plan, connected the editor's way.
CLIENTS = ("codex", "claude-code")
REFERENCE_NOTE = (
    "\nThe user attached a scene reference. Before staging, call look with "
    "include_reference=true and views=[]. Compare the finished scene with critique.\n"
)


def run_client(key, model, project, runtime, prompt, reference, timeout, artifacts):
    """Serve the project over Workshop's loopback MCP server and let Codex or Claude Code work on
    `prompt` headless, as the editor launches one (desktop/mcp_hosting.py): Workshop's notes and
    the MCP registration in the agent's folder, the prompt and reference on the hosted run.
    Returns the path of the hosted run's record."""
    import time

    from ..agents import mcp_clients
    from ..agents.mcp_server import LoopbackServer

    server = LoopbackServer(runtime)
    # The person at the editor answers each question the same way throughout the run; the host
    # clears the answerer after every call, so it is set again before each one.
    relay, call = runtime.relay_question, server.host.call

    async def answered(name, arguments, context=None):
        runtime.relay_question = relay
        return await call(name, arguments, context)

    server.host.call = answered
    started = time.time()
    server.start()
    try:
        server.host.prompt = prompt
        server.host.reference = reference
        folder = project.file.parent / ".workshop" / "agent"
        notes = mcp_clients.project_notes(
            key,
            project.file.parent.name,
            project.file.parent,
            runtime.environment.observe(),
            runtime.environments.available(),
        )
        mcp_clients.write_context(folder, server.url, notes + (REFERENCE_NOTE if reference else ""))
        argv = mcp_clients.command(key, folder, server.url, prompt)
        if key == "codex":
            # Headless: `codex exec` in the same folder with the same server for the run.
            argv = [argv[0], "exec", "--json", "--skip-git-repo-check", "-m", model, *argv[1:]]
        else:
            argv = [
                argv[0],
                "-p",
                *argv[1:],
                "--model",
                model,
                "--strict-mcp-config",
                "--output-format",
                "json",
            ]
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        try:
            # Standard input closed: `codex exec` otherwise waits to read more prompt from it.
            result = subprocess.run(
                argv,
                cwd=folder,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                stdin=subprocess.DEVNULL,
            )
            output, code = result.stdout, result.returncode
        except subprocess.TimeoutExpired as error:
            output, code = (error.stdout or b"").decode(errors="replace"), "timeout"
        if artifacts is not None:
            artifacts.mkdir(parents=True, exist_ok=True)
            (artifacts / "client.out").write_text(output or "", encoding="utf-8")
            # The client's own final answer: the hosted run's record holds the tool calls only.
            (artifacts / "answer.txt").write_text(client_answer(key, output), encoding="utf-8")
            (artifacts / "client.json").write_text(
                json.dumps({"client": key, "model": model, "exit": code}, indent=1),
                encoding="utf-8",
            )
    finally:
        server.stop()
    records = sorted(
        (p for p in runtime.records.glob("*.json") if p.stat().st_mtime >= started),
        key=lambda p: p.stat().st_mtime,
    )
    if not records:
        raise RuntimeError(f"{key} ended without a run record (exit {code}).")
    return records[-1]


def client_answer(key: str, output: str) -> str:
    """The final message a client printed: Codex's last agent message in its JSON events, or
    Claude Code's `result`."""
    if key == "claude-code":
        try:
            return json.loads(output).get("result") or ""
        except (TypeError, ValueError):
            return ""
    answer = ""
    for line in (output or "").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        item = event.get("item") or {}
        if item.get("type") == "agent_message" and item.get("text"):
            answer = item["text"]
    return answer


def attach_reference(project, path: Path):
    """The reference image as the editor attaches one: resized to JPEG and stored in the
    project's assets."""
    from ..assets import reference_jpeg
    from ..scene import SceneReference

    stored = project.assets().add(reference_jpeg(path), "image/jpeg")
    return SceneReference(**stored.model_dump(), filename=path.name)


def save_scene(snapshot, folder: Path) -> None:
    """The scene the run starts from, for checks that compare the end with the start."""
    folder.mkdir(parents=True, exist_ok=True)
    scene = snapshot.scene
    live = {state.id: state for state in snapshot.entities}
    entities = [
        {
            "id": entity.id,
            "shape": entity.shape,
            "label": entity.label,
            "position": list(live[entity.id].position if entity.id in live else entity.position),
            "quaternion": list(
                live[entity.id].quaternion if entity.id in live else entity.quaternion
            ),
        }
        for entity in scene.entities
    ]
    cameras = [camera.model_dump(mode="json") for camera in scene.cameras]
    (folder / "scene_before.json").write_text(
        json.dumps({"entities": entities, "cameras": cameras}, indent=1), encoding="utf-8"
    )


def render_views(runtime, folder: Path, views=VIEWS) -> list[str]:
    """Render the trial's final scene from the same views for every configuration, with
    Workshop's own renderer through the `look` tool, and save them. Returns the file names."""
    from mcp.types import ImageContent

    folder.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    async def work(host):
        result = await host.call("look", {"views": list(views), "size": [1280, 720]})
        if result.is_error:
            (folder / "views-error.txt").write_text(result.content[0].text, encoding="utf-8")
            return
        images = [block for block in result.content if isinstance(block, ImageContent)]
        for index, image in enumerate(images):
            name = views[index] if index < len(views) else f"view-{index}"
            extension = "png" if image.mime_type == "image/png" else "jpg"
            path = folder / f"{name}.{extension}"
            path.write_bytes(base64.b64decode(image.data))
            saved.append(path.name)

    asyncio.run(_with_host(runtime, work))
    return saved


# Run in the export tools' own Python (Python 3.13, LeRobot's NumPy pin), isolated.
LEROBOT_READER = """
import json, sys
from lerobot.datasets.lerobot_dataset import LeRobotDataset
dataset = LeRobotDataset("workshop/benchmark", root=sys.argv[1])
first = dataset[0]
times = [float(dataset[i]["timestamp"]) for i in range(len(dataset))]
print(json.dumps({
    "frames": len(dataset),
    "episodes": dataset.num_episodes,
    "fps": dataset.fps,
    "keys": sorted(first.keys()),
    "monotonic": all(b > a for a, b in zip(times, times[1:])),
}))
"""
COCO_READER = """
import json, sys
from pycocotools.coco import COCO
from pycocotools import mask
coco = COCO(sys.argv[1])
annotations = coco.loadAnns(coco.getAnnIds())
for annotation in annotations[:50]:
    mask.decode(annotation["segmentation"])
print(json.dumps({
    "frames": len(coco.getImgIds()),
    "annotations": len(annotations),
    "categories": sorted(c["name"] for c in coco.loadCats(coco.getCatIds())),
}))
"""


def _read(python: Path, script: str, target: Path) -> dict:
    result = subprocess.run(
        [str(python), "-I", "-c", script, str(target)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode:
        return {"error": (result.stderr or result.stdout)[-1500:]}
    return json.loads(result.stdout.strip().splitlines()[-1])


def read_exports(project_dir: Path, folder: Path) -> dict:
    """Open every dataset export of the trial's project with the upstream readers (LeRobot
    0.7.0, pycocotools 2.0.11) and save what they found in `readers.json`."""
    from ..collection.setup import tools_python

    found: dict = {}
    root = project_dir / ".workshop" / "datasets"
    exports = sorted(p for p in root.glob("*/exports/*") if p.is_dir()) if root.is_dir() else []
    python = tools_python()
    for export in exports:
        if (export / "meta" / "info.json").is_file() and "lerobot" not in found:
            found["lerobot"] = {
                "path": str(export.relative_to(project_dir)),
                **(
                    _read(python, LEROBOT_READER, export)
                    if python.is_file()
                    else {"error": "The export tools are not installed."}
                ),
            }
        annotations = next(export.rglob("annotations.json"), None)
        if annotations is not None and "coco" not in found:
            found["coco"] = {
                "path": str(export.relative_to(project_dir)),
                **(
                    _read(python, COCO_READER, annotations)
                    if python.is_file()
                    else {"error": "The export tools are not installed."}
                ),
            }
    for value in found.values():
        if "frames" in value:
            value["detail"] = ", ".join(
                f"{k} {v}" for k, v in value.items() if k in ("episodes", "fps", "annotations")
            )
    if found:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "readers.json").write_text(json.dumps(found, indent=1), encoding="utf-8")
    return found
