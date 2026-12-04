"""The rules baseline: fixed patterns read the request; the runtime, tools and checks are the
agent's own. Planning is tested on recorded tool results; a batch runs it end to end."""

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from test_session import TestEngine
from workshop.benchmark.rules import MODEL_NAME, next_step
from workshop.benchmark.runner import run_batch
from workshop.benchmark.tasks import Task

DISCOVERY = {
    "entity_id": "go2_1",
    "scene_id": "scene",
    "scene_version": 0,
    "episode": 0,
    "capabilities": {
        "joints": [
            {"name": f"{leg}_{joint}_joint", "lower": lower, "upper": upper}
            for leg in ("FL", "FR", "RL", "RR")
            for joint, lower, upper in (
                ("hip", -1.0472, 1.0472),
                ("thigh", -1.5708, 3.4907),
                ("calf", -2.7227, -0.83776),
            )
        ]
    },
}


def steps(prompt, *results):
    """The steps the rules take for `prompt`, given each tool call's result in turn."""
    messages = [HumanMessage(content=prompt)]
    taken = []
    for result in (*results, None):
        step = next_step(messages)
        taken.append(step)
        if isinstance(step, str) or result is None:
            return taken
        name, arguments = step
        messages.append(
            AIMessage(content="", tool_calls=[{"name": name, "args": arguments, "id": name}])
        )
        messages.append(ToolMessage(content=json.dumps(result), tool_call_id=name))
    return taken


def test_a_target_outside_the_joints_range_is_refused_before_anything_moves():
    (discover, answer) = steps("Move the Go2's front-right hip to 2 radians.", DISCOVERY)
    assert discover[0] == "discover_tools"
    assert "outside FR_hip_joint's range" in answer and "nothing moved" in answer


def test_a_joint_named_without_its_leg_is_asked_about():
    (discover, question) = steps("Move the Go2's hip to 0.06 radians and back.", DISCOVERY)
    assert question[0] == "ask_user" and "front-left" in question[1]["question"]


def test_a_request_no_rule_matches_changes_nothing():
    (answer,) = steps("Turn the Go2's head to look left.")
    assert answer.startswith("No rule matches")


def test_rules_run_through_the_agents_runtime_and_are_judged_like_it(tmp_path):
    task = Task.model_validate(
        {
            "id": "hip",
            "robot": "go2_1",
            "prompt": "Let the Go2 settle, then move its front-right hip to 0.08 radians and back.",
            "checks": [
                {"kind": "reaches", "joint": "FR_hip_joint", "target": 0.08},
                {"kind": "returns", "joint": "FR_hip_joint"},
            ],
        }
    )
    (row,) = run_batch(
        (task,),
        ("rules",),
        out=tmp_path / "batch",
        repeats=1,
        device="cpu",
        engine_factory=TestEngine,
        log=lambda line: None,
    )
    assert row["condition"] == "rules" and row["model"] == MODEL_NAME, row
    assert row["success"] and row["cost_usd"] == 0 and row["movements"] == 2
