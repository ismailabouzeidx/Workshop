"""A blind critic for composed worlds, judging the same Filament frames the person sees.

The run's own model is asked in a fresh context without tools, so the world's author does
not grade its own work from memory (as main's critique_environment did with Cycles photos).
A connected agent that is itself the run's model (Claude Code over MCP) has no separate
critic to ask; it is told to judge the frames it was shown by the same criteria.
"""

import json
import re
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

ACCEPT_SCORE = 8
PROMPT = """You are a demanding art director judging a 3D environment built for a robot
simulation. You see frames rendered in real time with its own lights and sky: the robot's eye
(looking where it will walk), a close three-quarter view of the robot, a person's eye from a
corner, and an overview from above. Judge only what the frames show against the user's
request. An image labeled User reference is the input, and the remaining images show the
simulation. Compare the working order, relative sizes, orientation, support, clearances and
empty space to the input. Name specific mismatches visible from corresponding viewpoints.
When the request asks for simple
blocks, boxes or primitives, judge their layout, scale, completeness and light instead, and
do not ask for textures or real models it did not want. Score 1-10: 9-10 looks like a photo
of a real, complete, lived-in place; 7-8 believable with small fixes; 5-6 recognizable but
sparse, flat, bare or wrongly scaled; 4 or less broken (floating, missing walls or floor,
objects through each other, empty). Look for: everything the request names; realistic
materials and textures; the activity the room supports. Could someone actually enter, sit,
see their companion, reach the book, work a tool and put it away? Flag oversize props,
outward-facing seats, blocked approaches, display poses and filler.
Look for a focal point in each zone, furniture in usable groups, planting in layers,
open routes, workable clearances and real scale (a Go2 robot is 0.4 m tall);
lighting and shadows that read as the requested time and place, neither washed out nor
murky; nothing floating, sunk, intersecting or outside; an open path ahead of the robot.
Answer with JSON only: {"score": n, "verdict": "accept" or "revise", "missing": [what the
request asked for that is absent], "problems": [what looks wrong, naming objects and where],
"fixes": [up to 8 concrete changes, each saying what to add, move, remove, relight or
retexture and where], "summary": "one or two sentences"}. Accept only at 8 or more."""
CRITERIA = (
    "everything the request names; realistic materials and textures rather than flat colors; "
    "walk the approach and try the activity. Check reach, seated sightlines, support, "
    "orientation, scale and room to work. Name any prop that does not belong. Check zones "
    "built around focal points, furniture in usable groups, planting in layers, open "
    "approaches; real "
    "scale (a Go2 robot is 0.4 m tall); lighting and shadows that read as the requested time "
    "and place, neither washed out nor murky; nothing floating, sunk, intersecting or "
    "outside; an open path ahead of the robot. Score 1-10 and accept at 8 or more; otherwise "
    "list concrete fixes and revise."
)


class Verdict(BaseModel):
    model_config = ConfigDict(extra="ignore")
    score: int = Field(ge=1, le=10)
    verdict: str
    missing: list[str] = []
    problems: list[str] = []
    fixes: list[str] = []
    summary: str = ""


def critique(runtime, request_text, frames, layout_lines=(), catalog_choices=()):
    """The critic's verdict on `frames` [(view, jpeg)] against `request_text`, or a note to
    judge them oneself when Workshop has no model of its own to ask."""
    import base64

    from langchain_core.messages import HumanMessage, SystemMessage

    if runtime.hosted and runtime._model_factory is None:
        try:
            if runtime._connection.hosts_agent:
                raise ValueError(f"{runtime._connection.label} is the agent itself")
            runtime._connection.validate()
        except (ValueError, AttributeError) as error:
            return {
                "verdict": None,
                "note": (
                    f"Workshop has no critic to ask ({error}), so nothing was scored. The "
                    "frames follow as images: judge them yourself as the critic would: " + CRITERIA
                ),
            }
    text = (
        f"The user asked for: {request_text}\n\n"
        + (
            "Measured layout problems: " + "; ".join(layout_lines) + ".\n\n"
            if layout_lines
            else "No floating, sunk, overlapping or fallen objects were measured.\n\n"
        )
        + (
            "Review these catalog substitutions against the visible shape, material and use. "
            "A new label alone cannot make a prop fit its role. "
            + json.dumps(catalog_choices)
            + "\n\n"
            if catalog_choices
            else ""
        )
        + "Frames follow: "
        + ", ".join(view for view, _ in frames)
        + "."
    )
    blocks = [{"type": "text", "text": text}]
    for name, data in frames:
        url = "data:image/jpeg;base64," + base64.b64encode(data).decode()
        blocks.append({"type": "text", "text": name})
        blocks.append({"type": "image_url", "image_url": {"url": url}})
    model = runtime._model_factory() if runtime._model_factory else runtime._connection.build()
    messages = [SystemMessage(PROMPT), HumanMessage(content=blocks)]
    # A reasoning model sometimes answers with nothing or with prose; it gets asked again.
    for attempt in range(3):
        started = datetime.now(UTC)
        reply = model.invoke(messages)
        runtime.charge(reply, started=started, role="critic", retry=attempt > 0)
        content = reply.text if isinstance(reply.text, str) else str(reply.content)
        found = re.search(r"\{.*\}", content, re.DOTALL)
        try:
            verdict = Verdict.model_validate(json.loads(found.group(0) if found else content))
            break
        except (ValueError, TypeError) as error:
            if attempt == 2:
                raise ValueError(
                    f"The critic's reply was not the expected JSON ({error}) three times; "
                    "ask again later."
                ) from None
    accepted = verdict.score >= ACCEPT_SCORE
    return {**verdict.model_dump(mode="json"), "verdict": "accept" if accepted else "revise"}
