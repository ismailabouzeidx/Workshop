# The MCP condition: a decision to make before building it

The brief asks to run each OpenRouter model "with and without Workshop MCP", keeping "the agent
loop, prompt, tool schemas, starting project, image access, and budgets identical": in the
direct condition the typed tools are called in-process, in the MCP condition the same tools are
exposed over MCP.

Workshop's MCP server does not expose the tools exactly as the built-in loop sees them, so
"identical" can be built in more than one way, and each way measures something different.

## How the two differ today

| | Built-in loop (direct) | MCP server |
|---|---|---|
| Tool list | `discover_tools` first, then one group at a time | All 63 tools listed at once; `discover_tools` and `ask_user` refused |
| Instructions | `SYSTEM_PROMPT` in `agents/language.py` | `agent_guide()`: the loop's domain guide plus MCP notes |
| Questions and approvals | `ask_user`, answered in the Agent panel | Asked of the client's own user (elicitation), or the editor's panel |
| Results | Python objects; images as message blocks | JSON text; images as MCP image content |
| Run record | The agent's run: model calls, tokens, cost, stages | A hosted run: stages only; the client keeps its own model usage |

## Options

**A. Transport only.** The same loop, prompt and tool discovery. Each tool call is sent through
an in-memory MCP client and server pair (JSON-RPC, MCP schemas, MCP image content) to the same
dispatch. This measures only the protocol's own effect (serialization, image encoding); results
should match the direct condition closely. A small change in `LanguageTools.invoke`.

**B. What an MCP client sees.** The same loop and model, but given what any MCP client gets:
every tool listed up front, MCP schemas, MCP results and the server's instructions. This
measures whether exposing Workshop over MCP (a longer tool list and no curated groups) changes
success, steps or cost. It breaks "identical prompt": the instructions differ, as they do for
any real MCP client.

**C. A generic MCP client.** A separate standard agent loop connected over MCP, for example
`langchain-mcp-adapters` (library-first), with the same model and budget. This is closest to how
an outside agent uses Workshop, but the loop differs, so it compares loop and transport together.
Codex and Claude Code already cover this kind of client, with their own loops.

## Recommendation

**B**, run alongside the direct condition. It answers the question that matters to users, "does
a model do as well through MCP as through Workshop's own loop?", and isolates the exposure: same
model, same loop machinery, only the MCP view of the tools differs. **A** can be added cheaply as
a protocol sanity check. **C** adds little beyond the Codex and Claude Code runs.

Either way the MCP run needs its model usage recorded by the loop itself, since the hosted run
records stages only.
