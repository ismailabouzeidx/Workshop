"""Outside agents that drive Workshop over MCP from this computer: Claude Code and Codex.

Both are the user's own command-line agents, signed in to the user's own plan; Workshop never
sees their credentials. It finds the executable, writes what an agent needs to know (the method
the built-in agent works by, this project and the scene now) into a folder the agent starts in,
and opens the agent in a terminal there with Workshop's MCP server registered for that run.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import sys
from dataclasses import dataclass
from pathlib import Path

SERVER = "workshop"


@dataclass(frozen=True)
class Client:
    key: str
    label: str
    executable: str
    install: str
    # The instructions file the agent reads from the folder it starts in.
    context_file: str

    def register_line(self, url: str) -> str:
        """The command that registers Workshop with the agent for good; a launch from the
        editor registers it for that run instead."""
        if self.key == "codex":
            return f"codex mcp add {SERVER} --url {url}"
        return f"claude mcp add --transport http {SERVER} {url}"


CLIENTS = {
    "claude-code": Client(
        "claude-code",
        "Claude Code",
        "claude",
        "npm install -g @anthropic-ai/claude-code",
        "CLAUDE.md",
    ),
    "codex": Client("codex", "Codex", "codex", "npm install -g @openai/codex", "AGENTS.md"),
}
# Terminal emulators, with the arguments that set the folder and introduce the command.
TERMINALS = (
    ("gnome-terminal", lambda folder: [f"--working-directory={folder}", "--"]),
    ("konsole", lambda folder: ["--workdir", str(folder), "-e"]),
    ("xfce4-terminal", lambda folder: [f"--working-directory={folder}", "-x"]),
    ("kitty", lambda folder: ["--directory", str(folder)]),
    ("alacritty", lambda folder: ["--working-directory", str(folder), "-e"]),
    ("foot", lambda folder: ["-D", str(folder)]),
    ("x-terminal-emulator", lambda folder: ["-e"]),
    ("xterm", lambda folder: ["-e"]),
)
GUIDE_NOTES = (
    "The notes below are the method Workshop's own agent follows, in its words. Where they "
    "mention discover_tools or tool groups, every tool is already listed for you; where they "
    "say ask_user, ask your own user; what they would have you reply, say in your own chat "
    "and in brief through tell_user; a rejected call comes back as an error result that "
    "changed nothing. Lookups (observe, browse_assets, search_assets, fetch_asset, list_* and "
    "the like) may run side by side; everything else runs one call at a time. You see every "
    "look, capture and training frame yourself, so judge them as the notes ask of an "
    "image-capable model."
)


def which(name: str) -> str | None:
    return shutil.which(name)


def find(key: str) -> str | None:
    """The agent's executable on this computer, or None when it is not installed."""
    return which(CLIENTS[key].executable)


def agent_guide() -> str:
    """What an agent driving these tools should know: how the server works, then the method
    the built-in agent is given, in its own words."""
    from .language import DOMAIN_GUIDE
    from .mcp_server import INSTRUCTIONS

    return INSTRUCTIONS + "\n\n" + GUIDE_NOTES + "\n\n" + "".join(DOMAIN_GUIDE)


def project_notes(key: str, name: str, folder, snapshot, blender) -> str:
    """The context file an agent reads where it starts: this project, the scene now, what the
    computer can do, and how the terminal relates to the editor, then the shared method."""
    label = CLIENTS[key].label
    robots = [e for e in snapshot.scene.entities if e.shape == "robot"]
    objects = [e for e in snapshot.scene.entities if e.shape != "robot"]
    available, reason = blender
    lines = [
        f"# {name}",
        "",
        f'This folder is where {label} runs for the Workshop project "{name}" ({folder}). The '
        "editor is open beside this terminal: the user watches the scene, every tool call shows "
        "in its Agent panel, with the request and progress you share through tell_user, and the "
        "user's own prompt waits while you hold the scene. After two quiet minutes the scene "
        "is handed back; your next call opens a new run.",
        "",
        f"Work through the `{SERVER}` MCP tools only; nothing here is a code project to edit. "
        "Call observe first: the scene below may have changed since this was written.",
        "Read recent-conversation.json when a follow-up refers to earlier chat. Workshop "
        "refreshes it after each finished turn in this project, including turns from the editor. "
        "For exact wording in a saved project, consult the prompt and response in the matching "
        "turn of ../conversation.json. Check the live scene for current measurements.",
        "",
        f"Scene when this was written: version {snapshot.scene.version}, episode "
        f"{snapshot.episode}, physics on {snapshot.device}.",
        "- Robots: " + (", ".join(f"{e.id} ({e.asset_id})" for e in robots) if robots else "none"),
        f"- Other objects: {len(objects)}"
        + (": " + ", ".join(e.id for e in objects[:12]) if objects else "")
        + (", …" if len(objects) > 12 else ""),
        "- Cameras: "
        + (", ".join(c.id for c in snapshot.scene.cameras) if snapshot.scene.cameras else "none"),
        "- Scene generation in Blender: "
        + ("available." if available else f"not available: {reason}"),
        "- Training: needs a CUDA device; this session's physics runs on "
        + f"{snapshot.device}."
        + ("" if snapshot.device.startswith("cuda") else " Training tools will say so."),
        "",
        "## How Workshop's agent works",
        "",
        agent_guide(),
    ]
    return "\n".join(lines)


def write_conversation(folder: Path, conversation) -> None:
    # The terminal can read this between any two editor turns.
    target = folder / "recent-conversation.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(list(conversation), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(target)


def write_context(folder: Path, url: str, notes: str, *, conversation=()) -> Path:
    """The agent's folder: its instructions under both names, so either agent finds them, and
    the MCP registration Claude Code loads for the run."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for client in CLIENTS.values():
        (folder / client.context_file).write_text(notes, encoding="utf-8")
    write_conversation(folder, conversation)
    (folder / "mcp.json").write_text(
        json.dumps({"mcpServers": {SERVER: {"type": "http", "url": url}}}, indent=2) + "\n",
        encoding="utf-8",
    )
    hooks = {
        "UserPromptSubmit": {"request": "${prompt}", "new_turn": True},
        "Stop": {"message": "${last_assistant_message}", "end_turn": True},
        "StopFailure": {"message": "${last_assistant_message}", "end_turn": True},
    }
    (folder / "claude-hooks.json").write_text(
        json.dumps(
            {
                "hooks": {
                    event: [
                        {
                            "hooks": [
                                {
                                    "type": "mcp_tool",
                                    "server": SERVER,
                                    "tool": "tell_user",
                                    "input": arguments,
                                }
                            ]
                        }
                    ]
                    for event, arguments in hooks.items()
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return folder


def command(key: str, folder: Path, url: str, prompt: str = "") -> list[str]:
    """The agent's own command line: its folder, Workshop's server for this run, and the
    user's first message when there is one."""
    client = CLIENTS[key]
    folder = Path(folder)
    executable = find(key)
    if executable is None:
        raise ValueError(
            f"{client.label} is not installed: {client.executable} is not on PATH. "
            f"Install it ({client.install}) or choose another provider."
        )
    if key == "codex":
        argv = [executable, "--cd", str(folder), "-c", f'mcp_servers.{SERVER}.url="{url}"']
        return [*argv, prompt] if prompt else argv
    # The prompt goes first: --mcp-config takes every argument that follows it. Workshop's
    # tools are allowed up front, as the built-in agent calls them, so a run the user sent
    # from the editor does not stop for approval at every call.
    argv = [executable, prompt] if prompt else [executable]
    allowed = ["--allowedTools", f"mcp__{SERVER}"]
    return [
        *argv,
        *allowed,
        "--settings",
        str(folder / "claude-hooks.json"),
        "--mcp-config",
        str(folder / "mcp.json"),
    ]


def terminal_command(argv: list[str], folder: Path, *, platform=None, environ=None) -> list[str]:
    """`argv` wrapped in a terminal window that opens in `folder`, for this platform."""
    platform = platform or sys.platform
    environ = os.environ if environ is None else environ
    folder = Path(folder)
    if platform == "darwin":
        script = folder / "open-agent.command"
        script.write_text(f"#!/bin/sh\ncd {shlex.quote(str(folder))}\nexec {shlex.join(argv)}\n")
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        return ["open", "-a", "Terminal", str(script)]
    if platform.startswith("win"):
        return ["cmd", "/c", "start", "", "/D", str(folder), *argv]
    forms = dict(TERMINALS)
    preferred = environ.get("TERMINAL", "").strip()
    for name in ([preferred] if preferred else []) + [name for name, _ in TERMINALS]:
        path = which(name)
        if path:
            form = forms.get(name) or forms.get(Path(name).name) or (lambda folder: ["-e"])
            return [path, *form(folder), *argv]
    raise ValueError(
        f"No terminal emulator was found. Open one in {folder} and run: {shlex.join(argv)}"
    )
