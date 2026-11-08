"""The editor's switch for letting an outside agent drive the open project over MCP."""

from ..agents.mcp_server import LoopbackServer

COMMAND = "claude mcp add --transport http workshop {url}"


class McpHosting:
    """Serve the Agent panel's runtime on a loopback HTTP port while the switch is on.

    The switch and the port are remembered in the model preferences: the editor listens
    again at its next launch, on the same port when that is free, so a client registered
    once with the shown command keeps working.
    """

    def __init__(self, runtime, preferences):
        self.runtime = runtime
        self.preferences = preferences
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
        return COMMAND.format(url=self.url) if self.enabled else ""

    @property
    def client(self):
        """The connected agent's name while one holds the run."""
        return self.server.client if self.enabled else None

    def start(self):
        """Listen on the remembered loopback port, or a free one, and remember the choice."""
        if self.enabled:
            return
        server = LoopbackServer(self.runtime, port=self.preferences.mcp_port())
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
