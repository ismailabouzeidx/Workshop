"""The editor's switch for letting an outside agent drive the open project over MCP."""

import shlex
import tempfile
from pathlib import Path

from ..agents import mcp_clients


class McpHosting:
    """Serve the Agent panel's runtime on a loopback HTTP port while the switch is on, and
    open the user's own Claude Code or Codex on it.

    The switch and the port are remembered in the model preferences: the editor listens
    again at its next launch, on the same port when that is free, so a client registered
    once with the shown command keeps working.
    """

    def __init__(self, runtime, preferences, conversation, *, context_root=None, starter=None):
        self.runtime = runtime
        self.preferences = preferences
        self.conversation = conversation
        self._launched_folder = None
        # Where a launched agent starts and reads its notes: the project's .workshop/agent.
        self.context_root = Path(context_root) if context_root is not None else None
        # Opens the terminal; QProcess.startDetached unless a test looks instead.
        self.starter = starter
        self.server = None
        self.error = ""

    @property
    def enabled(self):
        return self.server is not None and self.server.running

    @property
    def url(self):
        return self.server.url if self.enabled else ""

    @property
    def command(self):
        """The line that registers this editor with Claude Code."""
        return self.register_line("claude-code")

    def register_line(self, key):
        """The line that registers this editor with the agent `key` for good."""
        return mcp_clients.CLIENTS[key].register_line(self.url) if self.enabled else ""

    @property
    def client(self):
        """The connected agent's name while one holds the run."""
        return self.server.client if self.enabled else None

    def start(self):
        """Listen on the remembered loopback port, or a free one, and remember the choice."""
        if self.enabled:
            return
        from ..agents.mcp_server import LoopbackServer

        server = LoopbackServer(
            self.runtime,
            port=self.preferences.mcp_port(),
            training_hours=self.preferences.training_hours(),
        )
        try:
            server.start()
        except (OSError, RuntimeError, TimeoutError) as error:
            self.error = f"The MCP server could not start: {error}"
            raise
        self.server = server
        self.error = ""
        self.preferences.save_mcp_port(server.port)
        self.preferences.save_mcp_hosting(True)

    def stop(self, *, remember=True):
        """Stop listening; a connected agent is disconnected and its run ends."""
        if self.server is not None:
            self.server.stop()
            self.server = None
        if remember:
            self.preferences.save_mcp_hosting(False)

    def restore(self):
        """Listen again if the switch was left on; a failure is reported in `error`."""
        if self.preferences.mcp_hosting() and not self.enabled:
            try:
                self.start()
            except (OSError, RuntimeError, TimeoutError):
                pass

    def refresh_conversation(self):
        """Keep an already-open terminal in sync when either client finishes a turn."""
        if self._launched_folder is not None:
            mcp_clients.write_conversation(self._launched_folder, self.conversation.context())

    def launch(self, key, prompt="", *, reference=None):
        """Open Claude Code or Codex in a terminal beside the scene: this project is served
        to it for that run, and its notes (the project, the scene now, the method) wait in
        the folder it starts in. Returns the agent's own command line."""
        from PySide6.QtCore import QProcess

        self.start()
        self.server.host.prompt = prompt[:4000] or None
        folder = (
            self.context_root
            or self._launched_folder
            or Path(tempfile.mkdtemp(prefix="workshop-agent-"))
        )
        project = self.context_root.parent.parent if self.context_root else folder
        name = project.name if self.context_root else "Untitled scene"
        snapshot = self.runtime.environment.observe()
        if self.runtime.environments is not None:
            blender = self.runtime.environments.available()
        else:
            blender = (False, "this project has no environment service")
        notes = mcp_clients.project_notes(key, name, project, snapshot, blender)
        if reference:
            notes += (
                "\nThe user attached a scene reference. Before staging, call look with "
                "include_reference=true and views=[]. Compare the finished scene with critique.\n"
            )
        mcp_clients.write_context(folder, self.url, notes, conversation=self.conversation.context())
        argv = mcp_clients.command(key, folder, self.url, prompt)
        line = mcp_clients.terminal_command(argv, folder)
        start = self.starter or QProcess.startDetached
        self.server.host.reference = reference
        try:
            started = start(line[0], line[1:], str(folder))
        except Exception:
            self.server.host.reference = None
            raise
        if not (started[0] if isinstance(started, tuple) else started):
            self.server.host.reference = None
            raise RuntimeError(f"Could not open a terminal: {shlex.join(line)}")
        self._launched_folder = folder
        return argv
