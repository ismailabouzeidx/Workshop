"""Exercise catalog selection, room physics and an actual PPO update through stdio MCP.

PYTHONPATH=backend python scripts/verify_menagerie_training.py OUTPUT [DESCRIPTION ...]
A populated Workshop download cache is required. Installs, rooms and training
checkpoints live in disposable directories. OUTPUT receives one JSON receipt and
one server log per robot. Any failed robot makes the command exit nonzero.
"""

import argparse
import asyncio
import json
import math
import os
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from workshop import robot_library
from workshop.projects import create_project, save_project
from workshop.scene import EntityDefinition, drop_scene


def room_project(root):
    project = create_project(root, "Indoor test", "empty")
    entities = [drop_scene().entities[0]]
    for name, position, size in (
        ("north", (0, 4, 1.4), (8, 0.15, 2.8)),
        ("south", (0, -4, 1.4), (8, 0.15, 2.8)),
        ("east", (4, 0, 1.4), (0.15, 8, 2.8)),
        ("west", (-4, 0, 1.4), (0.15, 8, 2.8)),
    ):
        entities.append(
            EntityDefinition(
                id=name, name=name, shape="box", size=size, position=position, color="#777777"
            )
        )
    save_project(project, project.document.scene.model_copy(update={"entities": tuple(entities)}))
    return project.file.parent


async def call(client, name, **arguments):
    result = await client.call_tool(name, arguments, read_timeout_seconds=650)
    if result.is_error:
        raise ValueError(f"{name} failed: {result.content[0].text}")
    return json.loads(result.content[0].text)


async def train(client, receipt):
    request = dict(iterations=10, num_envs=32, rollout_steps=8)
    receipt["stage"] = "validate"
    receipt["task"] = (await call(client, "validate_training", **request))["task"]["task"]
    receipt["stage"] = "preflight"
    preflight = await call(client, "preflight_training", **request)
    receipt["preflight"] = {
        k: preflight[k] for k in ("passed", "problems", "actions", "observations")
    }
    if not preflight["passed"]:
        raise ValueError(preflight["problems"])
    receipt["stage"] = "ppo"
    job = await call(client, "start_training", **request)
    state = job
    try:
        async with asyncio.timeout(480):
            while True:
                state = await call(client, "training_status", job_id=job["id"])
                metrics = state.get("metrics") or {}
                if state["status"] == "failed":
                    raise ValueError(state["message"])
                if state["iteration"] > 0 and {"Loss/surrogate", "Loss/value"} <= metrics.keys():
                    if not all(math.isfinite(value) for value in metrics.values()):
                        raise ValueError("Non-finite training metrics")
                    if metrics.get("Episode_Termination/unstable_physics", 0) > 0:
                        raise ValueError("The training rollout reset on unstable physics")
                    receipt.update(iteration=state["iteration"], metrics=metrics)
                    return
                if state["status"] in ("succeeded", "cancelled"):
                    raise ValueError("Training ended before publishing optimizer losses")
                await asyncio.sleep(1)
    finally:
        if state["status"] not in ("failed", "succeeded", "cancelled"):
            await call(client, "cancel_training", job_id=job["id"])


async def verify(key, cache, output, device, receipt):
    short = key.removesuffix("_mj_description")
    with tempfile.TemporaryDirectory(prefix="workshop-menagerie-") as temp:
        root = Path(temp)
        library = root / "robots"
        downloads = library / "downloads"
        downloads.mkdir(parents=True)
        (downloads / cache.name).symlink_to(cache, target_is_directory=True)
        with patch.dict(os.environ, WORKSHOP_ROBOT_CACHE=str(library)):
            row = next(r for r in robot_library.catalog_robots() if r["description_id"] == key)
            identifier = row["asset_id"]
            if identifier is None:
                record = await asyncio.to_thread(robot_library.download, key, threading.Event())
                identifier = record.asset_id
            receipt.update(asset=identifier, stage="spawn")
            server = StdioServerParameters(
                command=sys.executable,
                args=[
                    "-m",
                    "workshop.agents.mcp_server",
                    "--project",
                    str(room_project(root)),
                    "--device",
                    device,
                ],
                env=dict(os.environ, TMPDIR=str(root)),
            )
            with (output / f"{short}.log").open("w") as log:
                async with (
                    stdio_client(server, errlog=log) as (read, write),
                    ClientSession(read, write) as client,
                ):
                    await client.initialize()
                    scene = (await call(client, "observe"))["scene"]
                    await call(
                        client, "spawn_robot", asset_id=identifier, scene_version=scene["version"]
                    )
                    scene = (await call(client, "observe"))["scene"]
                    entity = next(e for e in scene["entities"] if e.get("asset_id") == identifier)
                    await call(client, "select_robot", entity_id=entity["id"])
                    receipt["spawn"] = entity["id"]
                    await train(client, receipt)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "descriptions", nargs="*", help="Full catalog IDs or short names such as cf2"
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    revision = robot_library.revision()
    catalog = robot_library.descriptions()
    keys = [
        key if key in catalog else key + "_mj_description" for key in args.descriptions
    ] or sorted(catalog)
    if unknown := set(keys) - catalog.keys():
        parser.error(f"Unknown descriptions: {sorted(unknown)}")
    cache = robot_library.library_root() / "downloads" / ("mujoco_menagerie-" + revision)
    if not cache.is_dir():
        parser.error(
            "Install a Menagerie robot in Workshop first to populate the pinned download cache."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    passed = 0
    for key in keys:
        receipt = dict(robot=key, revision=revision, device=args.device, stage="install")
        try:
            await verify(key, cache, args.output, args.device, receipt)
        except Exception as exc:
            while isinstance(exc, BaseExceptionGroup):
                exc = exc.exceptions[0]
            receipt["error"] = str(exc) or type(exc).__name__
        else:
            receipt["stage"] = "passed"
            passed += 1
        name = key.removesuffix("_mj_description")
        (args.output / f"{name}.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(name, receipt["stage"], receipt.get("error", receipt.get("iteration")), flush=True)
    print(f"{passed}/{len(keys)} robots passed", flush=True)
    return int(passed != len(keys))


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
