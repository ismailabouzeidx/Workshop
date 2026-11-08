"""Workshop's tool contracts as an MCP server, for outside agents such as Claude Code.

Every contract is listed as a tool except the two that only make sense inside the
built-in language loop: discover_tools, whose grouping a complete tool list replaces,
and ask_user, since the connected agent has its own user. Each call runs through the
same LanguageTools dispatch as the built-in agent: the same validation, the same typed
commands into the one simulation session, and the same run record of stages. Pictures a
tool produces (Cycles photos, editor previews, camera captures) come back as image
content beside the JSON result. `python -m workshop.agents.mcp_server --project DIR`
serves a project over stdio and saves its scene on exit.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from ..contracts import Command
from .language import READ_ONLY, LanguageTools
from .models import LanguageRequest
from .runtime import AgentRuntime, describe_error
from .tools import ALL_TOOL_CONTRACTS, TOOL_GROUPS

SERVER_NAME = "workshop"
# MCP lists every tool at once, so grouping is not needed, and questions go to the
# connected agent's own user.
HIDDEN = frozenset({"discover_tools", "ask_user"})
KNOWN = frozenset(c.name for c in ALL_TOOL_CONTRACTS) - HIDDEN
# The tool group each contract is dispatched under; core tools have none.
GROUP_OF = {c.name: group for group, contracts in TOOL_GROUPS.items() for c in contracts}
# Hints for the connected agent: calls that rebuild or discard something, and calls that
# reach past the machine (catalogs, downloads, a hosted critic).
DESTRUCTIVE = frozenset(
    {
        "create_environment",
        "load_environment",
        "remove_object",
        "remove_camera",
        "cancel_action",
        "cancel_training",
        "cancel_environment",
    }
)
OPEN_WORLD = frozenset(
    {
        "browse_assets",
        "search_assets",
        "fetch_asset",
        "search_robots",
        "download_robot",
        "critique_environment",
    }
)
INSTRUCTIONS = (
    "Workshop simulates robots (MuJoCo through mjlab) and builds scenes with Blender. These "
    "tools are its own agent's contracts, run through the same validation and the same "
    "simulation session as its built-in agent, one call at a time. Call observe first: "
    "results carry scene_version, episode and entity IDs, and world edits need the current "
    "scene_version and reset every object to its saved pose. Units are meters, Z-up, "
    "quaternions wxyz, joints in radians. The host binds the selected robot: spawn_robot "
    "selects the new one and select_robot rebinds. An error result changed nothing: read "
    "its reason, correct the arguments and retry. Photos, previews and captures arrive as "
    "images beside the JSON result. Training needs a trainable robot on a CUDA device and "
    "scene generation needs Blender; unsupported tools say so when called."
)
READY_SECONDS = 600


def tool_definitions():
    """Every exposed contract as an MCP tool, with its schema, rules and hints."""
    import mcp.types as types

    tools = []
    for contract in ALL_TOOL_CONTRACTS:
        if contract.name in HIDDEN:
            continue
        description = contract.description
        if contract.rules:
            description += " Rules: " + " ".join(contract.rules)
        tools.append(
            types.Tool(
                name=contract.name,
                title=contract.title,
                description=description,
                input_schema=contract.input_schema(),
                annotations=types.ToolAnnotations(
                    title=contract.title,
                    read_only_hint=contract.name in READ_ONLY,
                    destructive_hint=contract.name in DESTRUCTIVE,
                    open_world_hint=contract.name in OPEN_WORLD,
                ),
            )
        )
    return tools


class ToolHost:
    """One hosted run of the agent runtime, driven by a connected agent's tool calls."""

    def __init__(self, runtime, *, client: str = "MCP client", on_close=None):
        # An AgentRuntime, or a zero-argument callable that builds one once serving has
        # started (so a project's physics loads after stdout is the protocol's).
        self._source = runtime
        self.runtime: AgentRuntime | None = runtime if isinstance(runtime, AgentRuntime) else None
        self.client = client
        self.on_close = on_close
        self.tools: LanguageTools | None = None
        self._serial = asyncio.Lock()

    def begin(self) -> None:
        if self.runtime is None:
            self.runtime = self._source()
        snapshot = self._ready()
        robot = next((e.id for e in snapshot.scene.entities if e.shape == "robot"), "world")
        request = LanguageRequest(
            scene_id=snapshot.scene.id,
            scene_version=snapshot.scene.version,
            episode=snapshot.episode,
            entity_id=robot,
            prompt=f"Tools driven over MCP by {self.client}.",
        )
        self.runtime.host(request, client=self.client)
        self.tools = LanguageTools(self.runtime)
        self.tools.discovered = True

    def _ready(self):
        """The world prepared and paused, as a run requires."""
        environment = self.runtime.environment
        snapshot = environment.observe()
        if not snapshot.ready and snapshot.preparation is None:
            environment.submit(Command.PREPARE).result(timeout=READY_SECONDS)
        deadline = time.monotonic() + READY_SECONDS
        while True:
            snapshot = environment.observe()
            if snapshot.error:
                raise RuntimeError(snapshot.error)
            if snapshot.ready:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("The world did not become ready in time.")
            time.sleep(0.1)
        if snapshot.status != "paused":
            snapshot = environment.submit(Command.PAUSE).result(timeout=10)
        return snapshot

    def end(self) -> None:
        if self.runtime is not None and self.tools is not None:
            self.runtime.release("completed", f"{self.client} disconnected.")
        if self.on_close is not None:
            self.on_close()

    async def call(self, name: str, arguments):
        import mcp.types as types

        def failure(text):
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=text)], is_error=True
            )

        if self.tools is None:
            return failure("The session is not open.")
        if name == "ask_user":
            return failure("ask_user is not offered over MCP: ask your own user, then act.")
        if name == "discover_tools":
            return failure("discover_tools is not needed over MCP: every tool is listed.")
        if name not in KNOWN:
            return failure(f"There is no tool named {name}.")
        # Calls run one at a time, as the built-in agent's do; the group selection
        # below is shared state, so lookups wait their turn too.
        async with self._serial:
            self.tools.group = GROUP_OF.get(name, "core")
            try:
                result = await self.tools.invoke(name, arguments or {})
            except Exception as error:  # Recorded on the run's stage; nothing ran.
                return failure(describe_error(error))
            pictures = self._pictures()
        text = json.dumps(result, default=str)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text), *pictures],
            structured_content=result if isinstance(result, dict) else None,
        )

    def _pictures(self):
        """Images a call queued for an image-capable model, as MCP content."""
        import mcp.types as types

        pending, self.tools.pending_message = self.tools.pending_message, None
        if pending is None:
            return []
        message, _ = pending
        blocks = message.content if isinstance(message.content, list) else []
        content = []
        for block in blocks:
            if block.get("type") == "text":
                content.append(types.TextContent(type="text", text=block["text"]))
            elif block.get("type") == "image_url":
                header, _, data = block["image_url"]["url"].partition(",")
                mime = header.removeprefix("data:").split(";")[0] or "image/jpeg"
                content.append(types.ImageContent(type="image", data=data, mime_type=mime))
        return content


def build_server(runtime, *, name: str = SERVER_NAME, client: str = "MCP client", on_close=None):
    """An MCP server over `runtime` (an AgentRuntime or a callable building one)."""
    import mcp.types as types
    from mcp.server.lowlevel import Server

    host = ToolHost(runtime, client=client, on_close=on_close)

    @asynccontextmanager
    async def lifespan(server):
        await asyncio.to_thread(host.begin)
        try:
            yield host
        finally:
            await asyncio.to_thread(host.end)

    async def list_tools(context, params):
        return types.ListToolsResult(tools=tool_definitions())

    async def call_tool(context, params):
        return await host.call(params.name, params.arguments)

    return Server(
        name,
        instructions=INSTRUCTIONS,
        lifespan=lifespan,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


async def serve(runtime, *, wire=None, **options):
    """Serve over stdio. `wire` is the binary stream the protocol writes to; without it
    the transport claims the process's stdout itself."""
    import io

    import anyio
    from mcp.server.stdio import stdio_server

    server = build_server(runtime, **options)
    stdout = (
        anyio.wrap_file(io.TextIOWrapper(wire, encoding="utf-8", write_through=True))
        if wire is not None
        else None
    )
    async with stdio_server(stdout=stdout) as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def claim_stdout():
    """The protocol owns the original stdout. Everything else this process prints,
    before, during and after serving (warp kernel loads, MuJoCo warnings at exit), goes
    to stderr instead, so no stray line ever reaches the client's parser."""
    wire = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return wire


def open_or_create(path: Path):
    """The project at `path` (a .workshop file or its folder), created when missing."""
    from ..projects import PROJECT_FILENAME, create_project, open_project

    path = path.expanduser()
    if path.exists():
        return open_project(path)
    if path.suffix == ".workshop":
        raise ValueError(f"{path} does not exist; name the project's folder to create it.")
    if (path / PROJECT_FILENAME).exists():
        return open_project(path)
    return create_project(path.parent.resolve(), path.name)


def project_runtime(project, device: str):
    """A project's session, services and runtime, wired as the editor wires them."""
    from ..external.service import EnvironmentService
    from ..session import SimulationSession
    from ..training.service import TrainingService
    from .environment import SessionEnvironment
    from .provider import ModelConnection

    session = SimulationSession(
        device=device, scene=project.document.scene, assets=project.assets()
    )
    root = project.file.parent / ".workshop" / "training"
    environments = EnvironmentService(root.parent / "environments", assets=session.assets)
    training = TrainingService(root, environments=environments)
    runtime = AgentRuntime(
        SessionEnvironment(session), training=training, environments=environments
    )
    try:
        from ..desktop.model_preferences import ModelPreferences

        runtime.connection = ModelPreferences().load()
    except Exception:  # No credential store or Qt settings headless: .env still works.
        runtime.connection = ModelConnection.from_environment()
    return session, runtime


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m workshop.agents.mcp_server",
        description="Serve a Workshop project's tools to an MCP client over stdio.",
    )
    parser.add_argument(
        "--project",
        required=True,
        type=Path,
        help="a .workshop project file or its folder; a missing folder is created",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("WORKSHOP_DEVICE", "cuda:0"),
        help="physics device, such as cuda:0 or cpu (default: WORKSHOP_DEVICE or cuda:0)",
    )
    args = parser.parse_args(argv)
    wire = claim_stdout()
    project = open_or_create(args.project)
    state = {}

    def build():
        session, runtime = project_runtime(project, args.device)
        state["session"], state["runtime"] = session, runtime
        return runtime

    def close():
        from ..projects import save_project

        session, runtime = state.get("session"), state.get("runtime")
        try:
            if session is not None:
                save_project(project, session.snapshot().scene)
        except Exception as error:
            print(f"Could not save the project: {error}", file=sys.stderr)
        if runtime is not None:
            runtime.close()
        if session is not None:
            session.close()

    asyncio.run(serve(build, wire=wire, on_close=close))
    return 0


if __name__ == "__main__":
    sys.exit(main())
