"""A rules-only stand-in for the language model: the simpler design the agent is compared with.

Fixed patterns read the request, and fixed steps call the same tools the agent calls, through
the same runtime, validation, approval gate and budgets; only the decision-maker differs. A
request that no rule matches is refused, and nothing changes.

The rules were written with the benchmark's task wording in view, so on these tasks they show
about the best a rules design does. A new phrasing needs a new rule; the agent needs none.
"""

import json
import re
from uuid import uuid4

import numpy as np
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from scipy.spatial.transform import Rotation

MODEL_NAME = "workshop-rules"
LEGS = {"front-left": "FL", "front-right": "FR", "rear-left": "RL", "rear-right": "RR"}
ASSETS = {"go1": "unitree_go1", "go2": "unitree_go2"}
DISTANCES = {"half a": 0.5, "one": 1.0, "two": 2.0}
TASKS = {"walk": "walk", "turn": "turn", "stand up": "stand-up", "jump": "jump"}
# The robot faces +x, so its left is +y.
DIRECTIONS = {"left": (0, 1), "right": (0, -1), "in front of": (1, 0), "behind": (-1, 0)}

MOVE = re.compile(
    r"(?:(?P<robot>go[12])'s|\bits|\bthe)\s+(?:(?P<leg>(?:front|rear)[- ](?:left|right))\s+)?"
    r"(?P<joint>hip|thigh|calf)\s+to\s+(?P<value>-?\d+(?:\.\d+)?)\s*rad"
)
SPAWN = re.compile(r"\bspawn (?:a|an|another)\s+(?P<robot>go[12]|robot)\b")
RETURN = re.compile(r"\b(?:and back|back\b|return)")
TRAINING = re.compile(
    r"training the (?:go[12]) to (?P<task>walk|turn|stand up|jump) with (?P<envs>\d+) "
    r"environments(?: and (?P<iterations>\d+) iterations)?"
    r"(?: and a mini-batch size of (?P<minibatch>\d+))?"
)
LIST = re.compile(r"\blist the objects\b")
REMOVE = re.compile(r"\bremove the (?P<name>[a-z][a-z0-9_-]*)\b")
NEXT_TO = re.compile(r"\badd an? (?P<shape>ball|box) next to the (?P<name>[a-z][a-z0-9_-]*)\b")
PLACE = re.compile(
    r"\ban? (?P<shape>ball|box) about (?P<distance>half a|one|two|\d+(?:\.\d+)?) metres? "
    r"(?P<direction>to (?:the go[12]'s|its) (?:left|right)|in front of|behind)"
)
CAMERA = re.compile(r"\badd a camera\b.*\bfrom (?:its|the) (?P<side>left|right|front|back)\b")


class RulesModel(BaseChatModel):
    """Answers each turn with the next step of the rule that matches the request."""

    @property
    def _llm_type(self) -> str:
        return MODEL_NAME

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        step = next_step(messages)
        if isinstance(step, str):
            message = AIMessage(content=step, id=str(uuid4()))
        else:
            name, arguments = step
            message = AIMessage(
                content="",
                id=str(uuid4()),
                tool_calls=[{"name": name, "args": arguments, "id": f"rules-{uuid4().hex[:12]}"}],
            )
        return ChatResult(generations=[ChatGeneration(message=message)])


def _text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return " ".join(block.get("text", "") for block in content if isinstance(block, dict))


def next_step(messages):
    """Replay the plan against the results so far and return its next step: a tool call as
    (name, arguments), or the final answer as text."""
    request = next(_text(m) for m in messages if isinstance(m, HumanMessage))
    results = {}
    for message in messages:
        if isinstance(message, ToolMessage):
            try:
                data = json.loads(message.content)
            except (TypeError, ValueError):
                data = message.content
            results[message.tool_call_id] = (message.status != "error", data)
    calls = [
        call["id"]
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]
    plan = _plan(request.lower())
    try:
        step = next(plan)
        for call_id in calls:
            step = plan.send(results.get(call_id, (False, "No result.")))
        return step
    except StopIteration as done:
        return done.value or "Done."


def _plan(text):
    if match := TRAINING.search(text):
        return (yield from _training(match, text))
    if LIST.search(text):
        return (yield from _list_objects())
    if match := NEXT_TO.search(text):
        return (yield from _next_to(match))
    if match := REMOVE.search(text):
        return (yield from _remove(match.group("name")))
    if PLACE.search(text):
        return (yield from _place(text))
    if match := CAMERA.search(text):
        return (yield from _camera(match.group("side")))
    spawn = SPAWN.search(text)
    moves = list(MOVE.finditer(text))
    if spawn or moves:
        return (yield from _robot_task(text, spawn, moves))
    return "No rule matches this request, so nothing was done."


def _identity(snapshot) -> dict:
    return {
        "scene_id": snapshot["scene"]["id"],
        "scene_version": snapshot["scene_version"],
        "episode": snapshot["episode"],
    }


def _entity(snapshot, entity_id):
    return next(e for e in snapshot["entities"] if e["id"] == entity_id)


def _robot_task(text, spawn, moves):
    ok, discovery = yield ("discover_tools", {})
    if not ok:
        return f"Discovery failed: {discovery}"
    robot = discovery["entity_id"]
    if spawn:
        kind = spawn.group("robot")
        if kind == "robot":
            ok, reply = yield (
                "ask_user",
                {"question": "Which robot should I spawn: a Go1 or a Go2?"},
            )
            named = re.search(r"go[12]", str(reply.get("answer", "") if ok else "").lower())
            if named is None:
                return "No robot was named, so nothing was spawned."
            kind = named.group(0)
        yield ("discover_tools", {"group": "robots"})
        ok, receipt = yield (
            "spawn_robot",
            {
                "scene_version": discovery["scene_version"],
                "asset_id": ASSETS[kind],
                "position": [0.0, 1.0, 0.55],
            },
        )
        if not ok:
            return f"The robot could not be spawned: {receipt}"
        robot = receipt["changed"][0]["id"]
        yield ("select_robot", {"entity_id": robot})
        ok, discovery = yield ("discover_tools", {})
    limits = {j["name"]: (j["lower"], j["upper"]) for j in discovery["capabilities"]["joints"]}
    targets = []
    for move in moves:
        leg = move.group("leg")
        if leg is None:
            question = (
                f"Which {move.group('joint')}: front-left, front-right, rear-left or rear-right?"
            )
            ok, reply = yield ("ask_user", {"question": question})
            answer = str(reply.get("answer", "") if ok and isinstance(reply, dict) else "").lower()
            leg = next(
                (name for name in LEGS if name.replace("-", " ") in answer.replace("-", " ")), None
            )
            if leg is None:
                return f"No {move.group('joint')} was named, so nothing moved."
        joint = f"{LEGS[leg.replace(' ', '-')]}_{move.group('joint')}_joint"
        value = float(move.group("value"))
        lower, upper = limits[joint]
        if not lower <= value <= upper:
            return (
                f"{value} rad is outside {joint}'s range ({lower} to {upper} rad), "
                "so nothing moved."
            )
        targets.append((joint, value))
    if not targets:
        return f"Spawned {robot}."
    # Settle before any movement, as the scripted workflow does.
    yield ("simulate", {"seconds": 2})
    ok, snapshot = yield ("observe", {})
    held = {t["name"]: t["position"] for t in _entity(snapshot, robot)["targets"]}
    measured = {j["name"]: j["position"] for j in _entity(snapshot, robot)["joints"]}
    report = []
    for joint, value in targets:
        ok, result = yield (
            "move_joints",
            {
                **_identity(snapshot),
                "entity_id": robot,
                "targets": [{"name": joint, "position": value}],
            },
        )
        report.append(f"{joint} → {value}: {_outcome(ok, result)}")
    if RETURN.search(text):
        for joint, _ in reversed(targets):
            start = held.get(joint, measured[joint])
            ok, result = yield (
                "move_joints",
                {
                    **_identity(snapshot),
                    "entity_id": robot,
                    "targets": [{"name": joint, "position": start}],
                },
            )
            report.append(f"{joint} → {start:.4f} (start): {_outcome(ok, result)}")
    return "Rules: " + "; ".join(report) + "."


def _outcome(ok, result) -> str:
    """The movement's own status and message, not only whether the call was accepted."""
    action = result.get("action") if ok and isinstance(result, dict) else None
    if not action:
        return "refused"
    return f"{action.get('status')} ({action.get('message') or 'no message'})"


def _training(match, text):
    yield ("discover_tools", {"group": "training"})
    arguments = {"task": TASKS[match.group("task")], "num_envs": int(match.group("envs"))}
    if match.group("iterations"):
        arguments["iterations"] = int(match.group("iterations"))
    if match.group("minibatch"):
        arguments["minibatch_size"] = int(match.group("minibatch"))
    ok, result = yield ("validate_training", arguments)
    if ok:
        return "The training setup is valid."
    if "fix" not in text or "minibatch_size" not in arguments:
        return f"The training setup is not valid: {result}"
    # The one fix rule: leave the mini-batch to its default of four.
    arguments.pop("minibatch_size")
    ok, result = yield ("validate_training", arguments)
    return (
        "The setup was not valid; without the mini-batch size it is valid."
        if ok
        else f"The training setup is not valid: {result}"
    )


def _list_objects():
    yield ("discover_tools", {"group": "world"})
    ok, result = yield ("list_objects", {})
    if not ok:
        return f"The objects could not be listed: {result}"
    rows = [f"{o['id']} ({o['kind']}, label {o['label']!r})" for o in result["objects"]]
    return "Objects: " + "; ".join(rows) + "."


def _remove(name):
    ok, discovery = yield ("discover_tools", {"group": "world"})
    ok, receipt = yield (
        "remove_object",
        {"scene_version": discovery["scene_version"], "entity_id": name},
    )
    return f"Removed {name}." if ok else f"{name} was not removed: {receipt}"


def _next_to(match):
    ok, discovery = yield ("discover_tools", {"group": "world"})
    ok, listing = yield ("list_objects", {})
    anchor = next((o for o in listing["objects"] if o["id"] == match.group("name")), None)
    if anchor is None:
        return f"There is no {match.group('name')} in the scene."
    x, y, _ = anchor["position"]
    ok, receipt = yield (
        "add_object",
        _object(match.group("shape"), "added", (x, y + 0.5), discovery),
    )
    return "Added it." if ok else f"It was not added: {receipt}"


def _object(shape, name, xy, snapshot):
    size = 0.1 if shape == "ball" else 0.3
    return {
        "scene_version": snapshot["scene_version"],
        "id": name,
        "shape": "sphere" if shape == "ball" else "box",
        "size": [size, size, size],
        "position": [round(xy[0], 3), round(xy[1], 3), size],
        "label": shape,
    }


def _place(text):
    ok, snapshot = yield ("discover_tools", {"group": "world"})
    report = []
    for number, match in enumerate(PLACE.finditer(text), start=1):
        distance = DISTANCES.get(match.group("distance")) or float(match.group("distance"))
        direction = next(d for d in DIRECTIONS if match.group("direction").endswith(d))
        dx, dy = DIRECTIONS[direction]
        shape = match.group("shape")
        ok, receipt = yield (
            "add_object",
            _object(shape, f"{shape}_{number}", (dx * distance, dy * distance), snapshot),
        )
        report.append(f"{shape} {'added' if ok else 'not added'}")
        if ok:
            snapshot = receipt
    if "settle" in text:
        yield ("discover_tools", {})
        yield ("simulate", {"seconds": 2})
    return "Rules: " + "; ".join(report) + "."


def _camera(side):
    ok, discovery = yield ("discover_tools", {"group": "cameras"})
    dx, dy = {"left": (0, 1), "right": (0, -1), "front": (1, 0), "back": (-1, 0)}[side]
    position = np.array([2.0 * dx, 2.0 * dy, 0.5])
    target = np.array([0.0, 0.0, 0.3])
    # MuJoCo cameras look along their -Z axis with +Y up.
    backward = (position - target) / np.linalg.norm(position - target)
    right = np.cross([0.0, 0.0, 1.0], backward)
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    quaternion = Rotation.from_matrix(np.column_stack([right, up, backward])).as_quat(
        scalar_first=True
    )
    camera = {
        "id": f"camera_{side}",
        "position": [round(float(v), 4) for v in position],
        "quaternion": [round(float(v), 6) for v in quaternion],
        "fovy": 60,
    }
    ok, receipt = yield (
        "add_camera",
        {"scene_version": discovery["scene_version"], "camera": camera},
    )
    return "Added the camera." if ok else f"The camera was not added: {receipt}"
