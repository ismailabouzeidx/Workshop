"""Workshop's tool contracts as an MCP server, for outside agents such as Claude Code.

Every contract is listed as a tool except the two that only make sense inside the
built-in language loop: discover_tools, whose grouping a complete tool list replaces,
and ask_user, since the connected agent has its own user. One tool is MCP's own: tell_user
shows the person, in the Agent panel, the request the agent works on and its progress, as
the built-in agent's reply does. Each call runs through the
same LanguageTools dispatch as the built-in agent: the same validation, the same typed
commands into the one simulation session, and the same run record of stages. Pictures a
tool produces (the world's looks, camera captures, training frames) come back as image
content beside the JSON result. `python -m workshop.agents.mcp_server --project DIR`
serves a project over stdio and saves its scene on exit; the running editor serves the
scene the user is watching over loopback HTTP instead (`LoopbackServer`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import socket
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..contracts import Command
from .language import READ_ONLY, LanguageTools
from .mcp_clients import agent_guide
from .models import LanguageRequest
from .runtime import AgentRuntime, describe_error
from .tools import ALL_TOOL_CONTRACTS, TOOL_GROUPS

SERVER_NAME = "workshop"
# MCP lists every tool at once, so grouping is not needed, and questions go to the
# connected agent's own user.
HIDDEN = frozenset({"discover_tools", "ask_user"})
KNOWN = frozenset(c.name for c in ALL_TOOL_CONTRACTS) - HIDDEN
# The tool group each contract is dispatched under; core tools have none. A tool in more
# than one group (add_object is in world and objects) runs under the first that lists it.
GROUP_OF = {
    c.name: next(group for group, listed in TOOL_GROUPS.items() if c in listed)
    for contracts in TOOL_GROUPS.values()
    for c in contracts
}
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
        "stage_interior",
        "search_robots",
        "download_robot",
    }
)
INSTRUCTIONS = (
    "Workshop simulates robots (MuJoCo through mjlab) and builds worlds in the simulation "
    "from real catalog models, structures, surfaces, lights and skies. The person watches "
    "the scene and your calls in Workshop's Agent panel: call tell_user with their request, "
    "verbatim, when you take one on, then with a sentence as each stage of the work begins "
    "and with the outcome at the end. These "
    "tools are its own agent's contracts, run through the same validation and the same "
    "simulation session as its built-in agent, one call at a time. Call observe first: "
    "results carry scene_version, episode and entity IDs, and world edits need the current "
    "scene_version and reset every object to its saved pose. Units are meters, Z-up, "
    "quaternions wxyz, joints in radians. The host binds the selected robot: spawn_robot "
    "selects the new one and select_robot rebinds. An error result changed nothing: read "
    "its reason, correct the arguments and retry. Training pictures and camera captures "
    "arrive as images beside the JSON result, as do the world's looks. PPO supports CUDA, "
    "Apple Metal with CPU physics, and small CPU-only checks. Use a trainable robot. For furnished "
    "scenes, lay out an activity and its approach first. stage_interior builds editable rooms. "
    "Use furnish for editable reference "
    "groups or place_model with a local frame, rest_on and a support level. Review the "
    "doorway and working-height views with look and the measurements from check_world. "
    "Use a reference's proportions and working order. Stage the task first, then its "
    "surroundings. Draw missing equipment with build_fixture, keeping "
    "handled objects separate. Inspect catalog_choices for props relabeled as something else. "
    "Use fixture repeat for stock or samples and replace_existing to correct a substitution. "
    "Use look with focus IDs for matched plan and oblique views. "
    "For an arm check_world accepts arm_reach with object-local pick and drop points. "
    "With a reference, look(include_reference=true, views=[]) returns it before building."
)
READY_SECONDS = 600
# A connected client holds the scene while it calls; after this long without a call it
# hands the scene back, and its next call opens a new run. A 2026-07-28 client has no
# session, so its calls are the only sign of it; a quiet handshake client lets go too.
IDLE_SECONDS = 120
# A call still working says so this often. Clients abort a call that is silent too long
# (Claude Code after 300 s), which cut short Blender builds, training waits and the calls
# queued behind them.
PROGRESS_SECONDS = 30
# Offered only over MCP: the built-in agent's own reply is its account of the work, while a
# connected agent's replies stay in its own chat, which the Agent panel cannot see.
TELL_USER = "tell_user"


class TellUser(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    request: str = Field(
        default="",
        max_length=4000,
        description="The person's request you are taking on, verbatim, once when you start "
        "on it. A different request opens a new turn in the panel.",
    )
    message: str = Field(
        default="",
        max_length=8000,
        description="A sentence or two of Markdown on what you are doing now, found or "
        "finished, e.g. 'Searching the catalog for the kitchen furniture.'",
    )
    new_turn: bool = False
    end_turn: bool = False

    @model_validator(mode="after")
    def something_to_show(self):
        if not (self.request.strip() or self.message.strip() or self.end_turn):
            raise ValueError("tell_user needs request, message or both.")
        return self


def tell_user_definition():
    import mcp.types as types

    title = "Show the person what you are doing"
    return types.Tool(
        name=TELL_USER,
        title=title,
        description="Workshop's Agent panel, where the person watches the scene, lists your "
        "calls; this puts the request you work on and your progress beside them. Call it with "
        "request (their words, verbatim) when you take a request on, then with a one- or "
        "two-sentence message as each stage of the work begins (finding assets, building, "
        "checking, training) and with the outcome when you finish. It changes nothing in "
        "the scene and does not replace your replies in your own chat.",
        input_schema=TellUser.model_json_schema(),
        annotations=types.ToolAnnotations(title=title, read_only_hint=True),
        # Claude Code defers most of a server's tools behind its tool search; this one is
        # listed in full from the start, so its model knows to call it before anything else.
        _meta={"anthropic/alwaysLoad": True},
    )


def tool_definitions():
    """Every exposed contract as an MCP tool, with its schema, rules and hints, and
    tell_user."""
    import mcp.types as types

    tools = [tell_user_definition()]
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


def client_label(params) -> str | None:
    """A readable name for the connected agent from its initialize request: its title, or
    its name with hyphens and underscores as spaces ("claude-code" reads Claude Code)."""
    info = getattr(params, "client_info", None)
    if info is None:
        return None
    if info.title:
        return info.title
    words = [w for w in re.split(r"[-_\s]+", info.name) if w]
    return " ".join(w.capitalize() if w.islower() else w for w in words) or None


def client_key(params):
    """What tells one session-less (2026-07-28) client from another: its declared identity."""
    info = getattr(params, "client_info", None)
    return (info.name, info.version) if info is not None else ("client",)


def ask_client(context, loop, request):
    """A tool's question to the person, as an MCP form elicitation to the connected
    client, which shows it to its own user; called from the tool's worker thread. Returns
    the chosen option, or None when the user declines. A client that cannot ask its user
    gets a refusal at once rather than a question nobody can see."""
    import mcp.types as types

    supported = types.ClientCapabilities(elicitation=types.ElicitationCapability())
    session = context.session
    if not (session.can_send_request and session.check_client_capability(supported)):
        raise ValueError(
            "This tool needs the person's own answer, and this MCP client cannot ask its "
            "user (it declares no elicitation, or has no channel back). Ask in Workshop's "
            "editor instead."
        )
    options = [option for option in request.options if option != "Cancel"]
    answer = {"type": "string", "title": request.question}
    if options:
        answer["enum"] = options
    schema = {"type": "object", "properties": {"answer": answer}, "required": ["answer"]}
    result = asyncio.run_coroutine_threadsafe(
        session.elicit_form(request.question, schema, related_request_id=context.request_id),
        loop,
    ).result()
    if result.action != "accept" or not result.content:
        return None
    return str(result.content.get("answer") or "") or None


class ToolHost:
    """One hosted run of the agent runtime, driven by a connected agent's tool calls.

    Over stdio one client is one process, so the server's lifespan opens the run (`begin`)
    and ends it (`end`). Over HTTP the server outlives its clients, so a client's handshake
    or first call opens the run instead (`attach`) and the client holds it while it calls:
    one client at a time, until its session ends or it goes quiet (`watch`).
    """

    def __init__(
        self,
        runtime,
        *,
        client: str = "MCP client",
        on_close=None,
        on_call=None,
        on_turn=None,
        training_hours=None,
    ):
        # An AgentRuntime, or a zero-argument callable that builds one once serving has
        # started (so a project's physics loads after stdout is the protocol's).
        self._source = runtime
        self.runtime: AgentRuntime | None = runtime if isinstance(runtime, AgentRuntime) else None
        self.client = client
        self.on_close = on_close
        # Run after every call, in a worker thread (the stdio server saves its project).
        self.on_call = on_call
        self.on_turn = on_turn
        # The GPU time the hosted run's training attempts may take; the request's default
        # when the editor's preference is not known.
        self.training_hours = training_hours
        # The message the user sent from the editor to the agent it opened; the next run
        # shows it as the request, in place of a note that a client is connected.
        self.prompt: str | None = None
        self.reference = None
        self.tools: LanguageTools | None = None
        self._serial = asyncio.Lock()
        # Per-client hosting: who holds the run (a session's connection, or a session-less
        # client's identity), how its opening went for calls that arrive meanwhile, and
        # when it last called.
        self._holder = None
        self._opened: asyncio.Event | None = None
        self._open_error: str | None = None
        self._last_call = 0.0

    @property
    def attached(self) -> bool:
        """Whether a client holds the run (per-client hosting)."""
        return self._holder is not None

    def begin(self) -> None:
        if self.runtime is None:
            self.runtime = self._source()
        if self.runtime.working:
            raise ValueError("Workshop is already working on a request.")
        snapshot = self._ready()
        robot = next((e.id for e in snapshot.scene.entities if e.shape == "robot"), "world")
        request = LanguageRequest(
            scene_id=snapshot.scene.id,
            scene_version=snapshot.scene.version,
            episode=snapshot.episode,
            entity_id=robot,
            prompt=self.prompt or f"{self.client} connected over MCP.",
            reference=self.reference,
            **({"training_hours": self.training_hours} if self.training_hours else {}),
        )
        self.runtime.host(request, client=self.client, prompt_known=self.prompt is not None)
        self.prompt = None
        self.reference = None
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

    def end(self, how: str = "disconnected") -> None:
        self._close_run(how)
        if self.on_close is not None:
            self.on_close()

    def next_turn(self, prompt: str) -> None:
        """The person asked the connected agent for something new: close this request's
        run and open the next with their words, so each request is its own turn."""
        self._close_run("moved on to the next request")
        self.prompt = prompt
        self.begin()

    def _close_run(self, how: str) -> None:
        if self.runtime is not None and self.tools is not None:
            self.tools = None
            record = self.runtime.snapshot()
            stages = record.stages if record is not None else ()
            called = list(dict.fromkeys(s.title for s in stages))
            ended = self.runtime.release(
                "completed",
                f"{self.client} {how}"
                + (
                    f" after {len(stages)} tool call{'s' if len(stages) != 1 else ''}: "
                    f"{', '.join(called[:8])}."
                    if called
                    else " without calling a tool."
                ),
            )
            if ended is not None and not ended.active and self.on_turn is not None:
                self.on_turn(ended)

    async def attach(self, context) -> str | None:
        """Open the run for the client behind `context`, once, and let it hold the run while
        it calls. A handshake client holds it through its session, whose end releases it; a
        2026-07-28 client has no session, so its declared identity holds it until it goes
        quiet. Returns why the client cannot drive the run, or None."""
        # The lowlevel request context has no public accessor for its Connection in SDK
        # 2.3.0; the connection's exit stack is where the SDK expects handlers to push
        # per-connection cleanup, and only a session's connection outlives one request.
        connection = context.session._connection
        session = connection.session_id is not None
        holder = connection if session else client_key(connection.client_params)
        self._last_call = time.monotonic()
        if self._holder == holder:
            await self._opened.wait()
            return self._open_error
        if self._holder is not None and (self.tools is not None or not self._opened.is_set()):
            return (
                f"{self.client} is connected to this project already; Workshop hosts one "
                "agent at a time. Call again once it has disconnected or gone quiet."
            )
        self._holder, self._opened, self._open_error = holder, asyncio.Event(), None
        self.client = client_label(connection.client_params) or self.client
        try:
            await asyncio.to_thread(self.begin)
        except Exception as error:  # A busy or unready world: the next call tries again.
            self._open_error, self._holder = describe_error(error), None
        finally:
            self._opened.set()
        if self._open_error is None and session:
            connection.exit_stack.push_async_callback(self.detach, connection)
        return self._open_error

    async def detach(self, connection) -> None:
        """A handshake client's session ended: its DELETE, the transport's idle timeout or
        the server's shutdown."""
        if self._holder is not connection:
            return
        self._holder = None
        await asyncio.to_thread(self.end)

    async def watch(self) -> None:
        """Hand the scene back once the holder has made no call for IDLE_SECONDS; a call in
        progress, however long, is not quiet. The holder's next call opens a new run."""
        while True:
            await asyncio.sleep(1)
            if (
                self._holder is not None
                and self._opened.is_set()
                and not self._serial.locked()
                and time.monotonic() - self._last_call >= IDLE_SECONDS
            ):
                self._holder = None
                await asyncio.to_thread(self.end, "went idle")

    def close(self) -> None:
        """End the run whatever became of its holder; the server is stopping."""
        self._holder = None
        self.end()

    async def call(self, name: str, arguments, context=None):
        """Run one tool call. With the call's request `context` (over stdio, where no
        editor shows the Agent panel) a question the tool asks goes to the connected
        agent's own user through MCP elicitation."""
        import mcp.types as types

        def failure(text):
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=text)], is_error=True
            )

        if name == TELL_USER:
            try:
                told = await self.tell(arguments or {})
            except Exception as error:
                return failure(describe_error(error))
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=json.dumps(told))],
                structured_content=told,
            )
        if name == "ask_user":
            return failure("ask_user is not offered over MCP: ask your own user, then act.")
        if name == "discover_tools":
            return failure("discover_tools is not needed over MCP: every tool is listed.")
        if name not in KNOWN:
            return failure(f"There is no tool named {name}.")
        # Calls run one at a time, as the built-in agent's do; the group selection
        # below is shared state, so lookups wait their turn too.
        async with self._serial:
            if self.tools is None:
                try:
                    await asyncio.to_thread(self.begin)
                except Exception as error:
                    return failure(describe_error(error))
            self.tools.group = GROUP_OF.get(name, "core")
            if context is not None:
                loop = asyncio.get_running_loop()
                self.runtime.relay_question = lambda request: ask_client(context, loop, request)
            try:
                result = await self.tools.invoke(name, arguments or {})
            except Exception as error:  # Recorded on the run's stage; nothing ran.
                return failure(describe_error(error))
            finally:
                self.runtime.relay_question = None
            pictures = self._pictures()
            if self.on_call is not None:
                await asyncio.to_thread(self.on_call)
        self._last_call = time.monotonic()
        text = json.dumps(result, default=str)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text), *pictures],
            structured_content=result if isinstance(result, dict) else None,
        )

    async def tell(self, arguments) -> dict:
        """Show the person what the connected agent says (tell_user): the request it works
        on, in their words, and a note on its work. A different request, once this run has
        done something, closes it and opens the next; a note never waits for a call."""
        told = TellUser.model_validate(arguments)
        words = told.request.strip()
        if self.tools is None or told.end_turn or (words and self._moved_on(words, told.new_turn)):
            async with self._serial:
                if self.tools is None:
                    self.prompt = words or None
                    await asyncio.to_thread(self.begin)
                if words and self._moved_on(words, told.new_turn):
                    await asyncio.to_thread(self.next_turn, words)
                self.runtime.relay(request=words, message=told.message.strip(), final=told.end_turn)
                if told.end_turn:
                    await asyncio.to_thread(self._close_run, "finished the request")
        else:
            self.runtime.relay(request=words, message=told.message.strip())
        self._last_call = time.monotonic()
        return {"shown": True}

    def _moved_on(self, words: str, new_turn: bool = False) -> bool:
        record = self.runtime.snapshot()
        return (
            record.prompt_known
            and (new_turn or words != record.request.prompt)
            and bool(record.stages or record.model_response)
        )

    def _pictures(self):
        """Images a call queued for an image-capable model, as MCP content."""
        import mcp.types as types

        message, self.tools.pending_message = self.tools.pending_message, None
        if message is None:
            return []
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


async def keep_alive(context, name: str) -> None:
    """Report progress on the call behind `context` until it is cancelled; a client that
    asked for no progress is not told."""
    started = time.monotonic()
    while True:
        await asyncio.sleep(PROGRESS_SECONDS)
        seconds = time.monotonic() - started
        try:
            await context.session.report_progress(
                seconds, message=f"{name} is still working after {seconds:.0f} s."
            )
        except Exception:  # The client is gone; the call's own end deals with that.
            return


def build_server(
    runtime,
    *,
    name: str = SERVER_NAME,
    client: str = "MCP client",
    on_close=None,
    on_call=None,
    host: ToolHost | None = None,
    per_client: bool = False,
):
    """An MCP server over `runtime` (an AgentRuntime or a callable building one).

    By default the server's lifespan is the hosted run, as over stdio where one client is
    one process. With `per_client` the server outlives its clients (the editor's HTTP
    server): a client's handshake or first call opens the run, and it holds the run while
    it calls (`ToolHost.attach`, `watch`).
    """
    import mcp.types as types
    from mcp.server.lowlevel import Server

    host = host or ToolHost(runtime, client=client, on_close=on_close, on_call=on_call)

    @asynccontextmanager
    async def lifespan(server):
        if per_client:
            watchdog = asyncio.create_task(host.watch())
            try:
                yield host
            finally:
                watchdog.cancel()
                # Sessions end before the lifespan does; this covers a holder that has none.
                await asyncio.to_thread(host.close)
            return
        await asyncio.to_thread(host.begin)
        try:
            yield host
        finally:
            await asyncio.to_thread(host.end)

    async def list_tools(context, params):
        return types.ListToolsResult(tools=tool_definitions())

    async def call_tool(context, params):
        alive = asyncio.create_task(keep_alive(context, params.name))
        try:
            if per_client and (reason := await host.attach(context)) is not None:
                return types.CallToolResult(
                    content=[types.TextContent(type="text", text=reason)], is_error=True
                )
            # The editor's own server asks in its Agent panel, where the person is watching.
            return await host.call(
                params.name, params.arguments, context=None if per_client else context
            )
        finally:
            alive.cancel()

    server = Server(
        name,
        # How the server works, then the built-in agent's own method, so a connected agent
        # knows as much as the loop does about scenes, training and robots.
        instructions=agent_guide(),
        lifespan=lifespan,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )
    if per_client:

        async def initialized(context, params):
            # The handshake is done: the run opens now, so the editor shows the client
            # as connected before its first call. (A 2026-07-28 client has no handshake
            # and is seen at its first call.)
            await host.attach(context)

        server.add_notification_handler(
            "notifications/initialized", types.NotificationParams, initialized
        )
    return server


class LoopbackServer:
    """The MCP server on a loopback HTTP port in a background thread, for the running editor.

    Only this computer can reach it: the socket binds 127.0.0.1, and the SDK's transport
    security answers any other Host with 421 and any other Origin with 403, so a web page
    cannot drive the scene through DNS rebinding. The remembered port is tried first, so a
    client registered once keeps working across launches; when it is busy (another editor,
    say) a free one is taken. One client at a time holds the hosted run, from its handshake
    or first call until it disconnects or goes quiet (`ToolHost.attach`).
    """

    def __init__(self, runtime, *, port: int = 0, name: str = SERVER_NAME, training_hours=None):
        self.runtime = runtime
        self.preferred = port
        self.name = name
        self.port = 0
        self.host = ToolHost(runtime, training_hours=training_hours)
        self._socket: socket.socket | None = None
        self._server = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    @property
    def address(self):
        """The bound (host, port), for checks that nothing else was bound."""
        return self._socket.getsockname() if self._socket is not None else None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def client(self) -> str | None:
        """The connected agent's name while one holds the run."""
        return self.host.client if self.host.attached else None

    def start(self, timeout: float = 10.0) -> int:
        """Listen and return the port. Raises OSError when no loopback port can be bound."""
        import uvicorn
        from mcp.server.transport_security import TransportSecuritySettings

        if self.running:
            return self.port
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", self.preferred))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        names = [f"127.0.0.1:{self.port}", f"localhost:{self.port}"]
        server = build_server(self.runtime, name=self.name, host=self.host, per_client=True)
        app = server.streamable_http_app(
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=names,
                allowed_origins=[f"http://{name}" for name in names],
            ),
        )
        self._server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=self.port,
                log_config=None,
                log_level="warning",
                access_log=False,
                lifespan="on",
                timeout_graceful_shutdown=1,
            )
        )
        self._socket = sock
        self._thread = threading.Thread(
            target=self._server.run, kwargs={"sockets": [sock]}, name="workshop-mcp", daemon=True
        )
        self._thread.start()
        deadline = time.monotonic() + timeout
        while not self._server.started:
            if not self._thread.is_alive():
                self._reset()
                raise RuntimeError("The MCP server stopped while starting.")
            if time.monotonic() > deadline:
                self.stop()
                raise TimeoutError("The MCP server did not start in time.")
            time.sleep(0.01)
        return self.port

    def stop(self, timeout: float = 5.0) -> None:
        """Close the port and end every client's session, and with it the hosted run."""
        if self._server is None:
            return
        self._server.should_exit = True
        self._thread.join(timeout)
        if self._thread.is_alive():
            self._server.force_exit = True
            self._thread.join(timeout)
        self.host.close()
        self._reset()

    def _reset(self) -> None:
        if self._socket is not None:
            self._socket.close()
        self._socket = self._server = self._thread = None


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


def saving(project, session):
    """A call hook that saves `project` whenever a call changed its scene, so a server
    killed midway (its machine out of memory) loses that call, not every edit since it
    started. `session()` gives the project's simulation session once one is built."""
    from ..projects import save_project

    saved = {"scene": (project.document.scene.id, project.document.scene.version)}

    def after_call():
        current = session()
        if current is None:
            return
        scene = current.snapshot().scene
        if (scene.id, scene.version) == saved["scene"]:
            return
        try:
            save_project(project, scene)
            saved["scene"] = (scene.id, scene.version)
        except Exception as error:
            print(f"Could not save the project: {error}", file=sys.stderr)

    return after_call


def keep_turn(project, record) -> None:
    """Write a headless MCP turn to the same project history the desktop opens."""
    if record is None or record.active or record.profile != "language":
        return
    try:
        from ..desktop.conversation import Conversation

        conversation = Conversation(project.file.parent / ".workshop" / "conversation.json")
        if not conversation.error:
            conversation.complete(record)
        if conversation.error:
            print(conversation.error, file=sys.stderr)
    except (ImportError, OSError, ValueError) as error:
        print(f"Could not save the MCP conversation: {error}", file=sys.stderr)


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


def project_runtime(
    project, device: str, *, connection=None, engine_factory=None, model_factory=None
):
    """A project's session, services and runtime, wired as the editor wires them.

    Headless clients such as the benchmark runner pass `connection` to skip the desktop's
    stored preferences; tests inject an engine and a model.
    """
    from ..external.service import EnvironmentService
    from ..session import SimulationSession
    from ..training.service import TrainingService
    from .environment import SessionEnvironment
    from .provider import ModelConnection

    session = SimulationSession(
        device,
        engine_factory,
        scene=project.document.scene,
        assets=project.assets(),
    )
    root = project.file.parent / ".workshop" / "training"
    environments = EnvironmentService(root.parent / "environments", assets=session.assets)
    training = TrainingService(root, environments=environments)
    runtime = AgentRuntime(
        SessionEnvironment(session),
        model_factory=model_factory,
        training=training,
        environments=environments,
    )
    runtime.records = root.parent / "runs"
    if connection is not None:
        runtime.connection = connection
        return session, runtime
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
    parser.add_argument(
        "--reference", type=Path, help="optional scene reference photo or sketch for this session"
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

    keep = saving(project, lambda: state.get("session"))
    host = ToolHost(
        build, on_close=close, on_call=keep, on_turn=lambda record: keep_turn(project, record)
    )
    if args.reference:
        from ..assets import reference_jpeg
        from ..scene import SceneReference

        ref = project.assets().add(reference_jpeg(args.reference), "image/jpeg")
        host.reference = SceneReference(**ref.model_dump(), filename=args.reference.name)
    asyncio.run(serve(build, wire=wire, host=host))
    return 0


if __name__ == "__main__":
    sys.exit(main())
