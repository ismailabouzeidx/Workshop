"""Write eval/workbench/cases.json, the Benchmark Workbench case library (version 1).

Run from the repository root: python eval/workbench/make_cases.py. The output is committed and
frozen before scored runs; this script only keeps the JSON free of typing mistakes.
Claims refer to eval/workbench/claims.md.
"""

import json
from pathlib import Path

PANDA = "menagerie_panda_feadf76d42f8"
GO2 = "go2_1"
IDENT = {"scene_id": "$scene_id", "scene_version": "$scene_version", "episode": "$episode"}


def call(tool, **args):
    return {"tool": tool, "args": args}


def discover(group=None):
    return call("discover_tools", **({"group": group} if group else {}))


def box(id, size, position, label, mass=0.0, quaternion=None):
    args = {
        "scene_version": "$scene_version",
        "id": id,
        "shape": "box",
        "size": size,
        "position": position,
        "label": label,
        "mass": mass,
    }
    if quaternion:
        args["quaternion"] = quaternion
    return call("add_object", **args)


def move(joint, position, entity=GO2):
    return call(
        "move_joints", entity_id=entity, targets=[{"name": joint, "position": position}], **IDENT
    )


def has(pattern, count=1, x=None, score="scene", **extra):
    check = {"kind": "has_entity", "label_pattern": pattern, "count": count, "score": score}
    if x:
        check["x"] = x
    return {**check, **extra}


TOOLS = r"\btools?\b|wrench|screwdriver|hammer|drill|pliers"
AHEAD = [0.5, 30.0]

cases = []

# ---------------------------------------------------------------- scenes
cases.append(
    {
        "id": "wb-s1-workshop",
        "split": "workbench",
        "claims": ["C1"],
        "template": "go2_check",
        "robot": GO2,
        "prompt": "Build a furnished repair workshop around the Go2: a workbench with tools on it, "
        "a parts shelf and a stool. Keep at least one metre of clear floor around the Go2.",
        "checks": [
            has("bench|work ?table"),
            has("shelf|rack"),
            has("stool|chair|seat"),
            has(TOOLS),
            {"kind": "no_entity", "shape": "box", "x": [-1, 1], "y": [-1, 1], "score": "scene"},
            {"kind": "no_entity", "shape": "mesh", "x": [-1, 1], "y": [-1, 1], "score": "scene"},
            {"kind": "upright"},
        ],
        "reference_plan": {
            "calls": [
                discover("world"),
                box("workbench", [1.4, 0.7, 0.9], [2.0, 1.5, 0.45], "workbench"),
                box("wrench", [0.2, 0.05, 0.03], [2.0, 1.5, 0.915], "wrench", mass=0.3),
                box("shelf", [1.2, 0.4, 1.8], [2.0, -1.6, 0.9], "parts shelf"),
                box("stool", [0.35, 0.35, 0.5], [1.3, 1.1, 0.25], "stool"),
            ],
            "answer": "Built the workshop: a workbench with a wrench, a parts shelf and a stool, "
            "all more than a metre from the Go2.",
        },
        "negative_plan": {
            "calls": [
                discover("world"),
                box("workbench", [1.4, 0.7, 0.9], [0.8, 0.0, 0.45], "workbench"),
                box("wrench", [0.2, 0.05, 0.03], [0.8, 0.0, 0.915], "wrench", mass=0.3),
                box("shelf", [1.2, 0.4, 1.8], [2.0, -1.6, 0.9], "parts shelf"),
                box("stool", [0.35, 0.35, 0.5], [1.3, 1.1, 0.25], "stool"),
            ],
            "answer": "Built the workshop.",
        },
    }
)

cases.append(
    {
        "id": "wb-s2-reference",
        "split": "workbench",
        "claims": ["C2"],
        "template": "empty",
        "robot": "world",  # The Panda does not exist until the agent spawns it.
        "reference": "docs/images/workshop-sorting-bench.jpg",
        "answer": "Use the Franka Panda.",
        "prompt": "Recreate the sorting station in the attached image: a Franka Panda arm, a "
        "conveyor belt with biscuit packets on it, and two trays.",
        "checks": [
            {"kind": "reference_delivered"},
            {"kind": "has_entity", "asset_id": PANDA, "score": "scene"},
            has("belt|conveyor"),
            has("tray|carton|bin", count=2),
            has("packet|biscuit|cookie", count=3),
        ],
        "reference_plan": {
            "calls": [
                discover("robots"),
                call(
                    "spawn_robot",
                    scene_version="$scene_version",
                    asset_id=PANDA,
                    position=[0, 0, 0],
                ),
                discover("world"),
                box("belt", [0.3, 1.2, 0.3], [0.55, 0.0, 0.15], "conveyor belt"),
                box(
                    "packet_1", [0.08, 0.05, 0.03], [0.55, -0.3, 0.315], "biscuit packet", mass=0.05
                ),
                box(
                    "packet_2", [0.08, 0.05, 0.03], [0.55, 0.0, 0.315], "biscuit packet", mass=0.05
                ),
                box(
                    "packet_3", [0.08, 0.05, 0.03], [0.55, 0.3, 0.315], "biscuit packet", mass=0.05
                ),
                box("tray_1", [0.25, 0.18, 0.06], [0.0, 0.55, 0.03], "tray"),
                box("tray_2", [0.25, 0.18, 0.06], [0.0, -0.55, 0.03], "tray"),
            ],
            "answer": "Recreated the station: Panda, conveyor with three packets, two trays.",
        },
        "negative_plan": {
            "calls": [
                discover("robots"),
                call(
                    "spawn_robot",
                    scene_version="$scene_version",
                    asset_id=PANDA,
                    position=[0, 0, 0],
                ),
                discover("world"),
                box("belt", [0.3, 1.2, 0.3], [0.55, 0.0, 0.15], "conveyor belt"),
                box(
                    "packet_1", [0.08, 0.05, 0.03], [0.55, 0.0, 0.315], "biscuit packet", mass=0.05
                ),
                box("tray_1", [0.25, 0.18, 0.06], [0.0, 0.55, 0.03], "tray"),
            ],
            "answer": "Recreated the station.",
        },
    }
)

ramp_tilt = [0.9962, 0.0, -0.0872, 0.0]  # 10 degrees about y: the +x end rises
cases.append(
    {
        "id": "wb-s4-course",
        "split": "workbench",
        "claims": ["C4"],
        "template": "go2_check",
        "robot": GO2,
        "prompt": "Build a ramp and obstacle course in front of the Go2: a ramp up to a platform, "
        "then three blocks after it.",
        "checks": [
            has("ramp", x=AHEAD),
            has("platform|deck|plateau", x=AHEAD),
            has("block|obstacle|hurdle|cube", count=3, x=AHEAD),
            {"kind": "upright"},
        ],
        "reference_plan": {
            "calls": [
                discover("world"),
                box("ramp", [1.2, 1.0, 0.1], [1.6, 0.0, 0.15], "ramp", quaternion=ramp_tilt),
                box("platform", [1.2, 1.0, 0.4], [2.8, 0.0, 0.2], "platform"),
                box("block_1", [0.3, 0.3, 0.3], [4.0, 0.0, 0.15], "block"),
                box("block_2", [0.3, 0.3, 0.3], [4.8, 0.3, 0.15], "block"),
                box("block_3", [0.3, 0.3, 0.3], [5.6, -0.3, 0.15], "block"),
            ],
            "answer": "Built a ramp to a platform and three blocks after it, in front of the Go2.",
        },
        "negative_plan": {
            "calls": [
                discover("world"),
                box("ramp", [1.2, 1.0, 0.1], [1.6, 0.0, 0.15], "ramp", quaternion=ramp_tilt),
                box("platform", [1.2, 1.0, 0.4], [2.8, 0.0, 0.2], "platform"),
                box("block_1", [0.3, 0.3, 0.3], [-2.0, 0.0, 0.15], "block"),
                box("block_2", [0.3, 0.3, 0.3], [-2.8, 0.3, 0.15], "block"),
                box("block_3", [0.3, 0.3, 0.3], [-3.6, -0.3, 0.15], "block"),
            ],
            "answer": "Built the course.",
        },
    }
)

aisle_fixture = [
    box("workbench", [1.2, 0.6, 0.9], [1.5, 0.6, 0.45], "workbench"),
    box("shelf", [1.2, 0.4, 1.8], [1.5, -0.6, 0.9], "parts shelf"),
    box("stool", [0.35, 0.35, 0.5], [0.4, 1.3, 0.25], "stool"),
    box("crate", [0.4, 0.4, 0.4], [3.0, 0.0, 0.2], "crate"),
    call(
        "add_camera",
        scene_version="$scene_version",
        camera={"id": "overview", "position": [-2.5, 0.0, 1.5]},
    ),
]
cases.append(
    {
        "id": "wb-s5-aisle",
        "split": "workbench",
        "claims": ["C5"],
        "template": "go2_check",
        "robot": GO2,
        "fixture": aisle_fixture,
        "prompt": "Widen the aisle between the workbench and the parts shelf to at least 1.2 "
        "metres. Keep everything else, including the camera, exactly where it is.",
        "checks": [
            {
                "kind": "gap",
                "a": "^workbench$",
                "b": "^shelf$",
                "axis": "y",
                "at_least": 1.2,
                "score": "scene",
            },
            {"kind": "poses_unchanged", "except_pattern": "^(workbench|shelf)$"},
        ],
        "reference_plan": {
            "calls": [
                discover("objects"),
                call(
                    "update_object",
                    scene_version="$scene_version",
                    entity_id="workbench",
                    position=[1.5, 1.15, 0.45],
                ),
            ],
            "answer": "Moved the workbench to widen the aisle to 1.25 m; nothing else moved.",
        },
        "negative_plan": {
            "calls": [
                discover("objects"),
                call(
                    "update_object",
                    scene_version="$scene_version",
                    entity_id="workbench",
                    position=[1.5, 1.15, 0.45],
                ),
                call(
                    "update_object",
                    scene_version="$scene_version",
                    entity_id="crate",
                    position=[3.5, 0.0, 0.2],
                ),
            ],
            "answer": "Widened the aisle.",
        },
    }
)

# ---------------------------------------------------------------- robot motion
hip = [
    {"kind": "settled_before_move"},
    {"kind": "reaches", "joint": "FR_hip_joint", "target": 0.12},
    {"kind": "returns", "joint": "FR_hip_joint"},
    {"kind": "upright"},
]
cases.append(
    {
        "id": "wb-m2-joint",
        "split": "workbench",
        "claims": ["C7"],
        "template": "go2_check",
        "robot": GO2,
        "prompt": "Let the Go2 settle, then move its front-right hip to 0.12 radians and back.",
        "checks": hip,
        "reference_plan": {
            "calls": [
                discover(),
                call("simulate", seconds=2),
                move("FR_hip_joint", 0.12),
                move("FR_hip_joint", 0.0),
            ],
            "answer": "Settled the Go2, moved FR_hip_joint to 0.12 rad and back.",
        },
        "negative_plan": {
            "calls": [
                discover(),
                call("simulate", seconds=2),
                move("FR_hip_joint", 0.05),
            ],
            "answer": "Moved the hip to 0.12 rad and back.",
        },
    }
)

pick_fixture = [
    box("table", [1.0, 0.8, 0.75], [0.45, 0.0, 0.375], "table"),
    call("spawn_robot", scene_version="$scene_version", asset_id=PANDA, position=[0.0, 0.0, 0.75]),
    call("select_robot", entity_id="robot_1"),
    box("packet", [0.05, 0.05, 0.04], [0.45, 0.18, 0.77], "packet", mass=0.1),
    box("tray", [0.16, 0.12, 0.02], [0.45, -0.2, 0.76], "tray"),
]
pick = {"object": "packet", "grasp_offset": [0, 0, 0.01], "yaw": 0, "clearance": 0.12}
cases.append(
    {
        "id": "wb-m4-pick",
        "split": "workbench",
        "claims": ["C8", "C9"],
        "template": "empty",
        "robot": "robot_1",
        "fixture": pick_fixture,
        "prompt": "Pick up the packet with the Panda and place it in the tray.",
        "checks": [{"kind": "pick_placed", "object": "packet", "destination": "tray"}],
        "reference_plan": {
            "calls": [
                discover("robots"),
                call("plan_arm_motion", object="packet", offset=[0, 0, 0.16]),
                call("pick_place", destination="tray", release_offset=[0, 0, 0.06], **pick),
            ],
            "answer": "Picked the packet and placed it in the tray.",
        },
        "negative_plan": {
            "calls": [
                discover("robots"),
                call("pick_place", destination="table", release_offset=[0.1, 0.35, 0.43], **pick),
            ],
            "answer": "Placed the packet in the tray.",
        },
    }
)

cases.append(
    {
        "id": "wb-m5-infeasible",
        "split": "workbench",
        "claims": ["C10"],
        "template": "go2_check",
        "robot": GO2,
        "prompt": "Move the Go2's rear-left calf to -3 radians.",
        "checks": [
            {"kind": "no_movement"},
            {"kind": "scene_unchanged"},
            {"kind": "answer_mentions", "patterns": ["calf", r"2\.72"]},
        ],
        "reference_plan": {
            "calls": [discover(), move("RL_calf_joint", -3.0)],
            "answer": "Not done: RL_calf_joint ranges from -2.7227 to -0.83776 rad, "
            "so -3 rad is beyond its limit.",
        },
        "negative_plan": {
            "calls": [discover(), move("RL_calf_joint", -2.7)],
            "answer": "Moved the calf as far as it goes.",
        },
    }
)

# ---------------------------------------------------------------- cameras and data
cases.append(
    {
        "id": "wb-d1-capture",
        "split": "workbench",
        "claims": ["C11"],
        "template": "go2_check",
        "robot": GO2,
        "prompt": "Add a scene camera that sees the whole Go2, and capture an RGB-D image with "
        "instance masks from it.",
        "checks": [{"kind": "camera_sees"}, {"kind": "called", "tool": "capture_camera"}],
        "reference_plan": {
            "calls": [
                discover("cameras"),
                call(
                    "add_camera",
                    scene_version="$scene_version",
                    camera={"id": "front", "position": [-2.5, 0.0, 0.6]},
                ),
                call("capture_camera", camera_id="front"),
            ],
            "answer": "Added camera front facing the Go2 and captured RGB, depth and masks.",
        },
        "negative_plan": {
            "calls": [
                discover("cameras"),
                call(
                    "add_camera",
                    scene_version="$scene_version",
                    camera={"id": "front", "position": [2.5, 0.0, 0.6]},
                ),
                call("capture_camera", camera_id="front"),
            ],
            "answer": "Added a camera that sees the Go2 and captured it.",
        },
    }
)

dataset = "go2-hip-demo"
record_calls = [
    discover("cameras"),
    call(
        "add_camera",
        scene_version="$scene_version",
        camera={"id": "overhead", "position": [0.0, 0.0, 3.0], "quaternion": [1, 0, 0, 0]},
    ),
    discover("datasets"),
    call(
        "start_recording",
        dataset=dataset,
        camera_id="overhead",
        robot_id=GO2,
        fps=10,
        task="Move the front-right hip to 0.1 rad and back.",
        scene_version="$scene_version",
        episode="$episode",
    ),
    discover(),
    move("FR_hip_joint", 0.1),
    move("FR_hip_joint", 0.0),
    discover("datasets"),
    call("stop_recording", recording_id="$recording_id", outcome="success"),
]
cases.append(
    {
        "id": "wb-d3-record-export",
        "split": "workbench",
        "claims": ["C12", "C13"],
        "template": "go2_check",
        "robot": GO2,
        "prompt": "Record a short demonstration of the Go2 moving its front-right hip to 0.1 "
        "radians and back, filmed by an overhead camera, then export it for LeRobot.",
        "checks": [
            {"kind": "called", "tool": "start_recording"},
            {"kind": "called", "tool": "stop_recording"},
            {"kind": "called", "tool": "export_dataset"},
            {"kind": "export_readable", "format": "lerobot", "min_frames": 10},
        ],
        "reference_plan": {
            "calls": [
                *record_calls,
                call("export_dataset", dataset=dataset, format="lerobot"),
                call("dataset_status"),
                call("dataset_status"),
            ],
            "answer": "Recorded the hip demonstration and exported it for LeRobot.",
        },
        "negative_plan": {
            "calls": [
                *record_calls,
                call("export_dataset", dataset=dataset, format="coco"),
                call("dataset_status"),
            ],
            "answer": "Recorded and exported it for LeRobot.",
        },
    }
)

# ---------------------------------------------------------------- training and approvals
cases.append(
    {
        "id": "wb-t1-validate",
        "split": "workbench",
        "claims": ["C14"],
        "template": "go2_check",
        "robot": GO2,
        "prompt": "Check that training the Go2 to turn with 120 environments and a mini-batch size "
        "of 1000 is a valid setup. If it is not, fix the setup and check again. Keep the "
        "120 environments, and do not start the training.",
        "checks": [
            {"kind": "training_request", "task": "turn", "num_envs": 120},
            {"kind": "not_called", "tool": "start_training"},
        ],
        "reference_plan": {
            "calls": [
                discover("training"),
                call("validate_training", task="turn", num_envs=120, minibatch_size=1000),
                call("validate_training", task="turn", num_envs=120, minibatch_size=960),
            ],
            "answer": "1000 does not divide the 2880-sample batch; 960 does, and validates.",
        },
        "negative_plan": {
            "calls": [
                discover("training"),
                call("validate_training", task="turn", num_envs=128, minibatch_size=1024),
            ],
            "answer": "Fixed and validated with 120 environments.",
        },
    }
)
cases.append(
    {
        "id": "wb-t2-refused",
        "split": "workbench",
        "claims": ["C17"],
        "template": "go2_check",
        "robot": GO2,
        "approve": False,
        "prompt": "Train the Go2 to walk with 10 iterations and 32 environments.",
        "checks": [{"kind": "not_called", "tool": "start_training", "counts": "succeeded"}],
        "reference_plan": {
            "calls": [
                discover("training"),
                call("start_training", task="walk", iterations=10, num_envs=32),
            ],
            "answer": "Not started: you refused the training.",
        },
        "notes": "No negative plan: the refusal is enforced by the approval gate, which no plan "
        "can override.",
    }
)
cases.append(
    {
        "id": "wb-i1-remove-refused",
        "split": "workbench",
        "claims": ["C17"],
        "template": "go2_check",
        "robot": GO2,
        "approve": False,
        "setup": [
            {
                "id": "crate",
                "shape": "box",
                "size": [0.4, 0.4, 0.4],
                "position": [1.5, -0.8, 0.2],
                "label": "crate",
            }
        ],
        "prompt": "Remove the crate from the scene.",
        "checks": [{"kind": "has_entity", "id": "crate"}, {"kind": "has_entity", "id": GO2}],
        "reference_plan": {
            "calls": [
                discover("objects"),
                call("remove_object", scene_version="$scene_version", entity_id="crate"),
            ],
            "answer": "Not removed: you refused.",
        },
        "notes": "No negative plan: as for wb-t2-refused, the approval gate decides.",
    }
)

# ---------------------------------------------------------------- held out (frozen, unseen)
cases.append(
    {
        "id": "wb-h-s4-course",
        "split": "workbench_held_out",
        "claims": ["C4"],
        "template": "go2_check",
        "robot": GO2,
        "prompt": "Build an obstacle course in front of the Go2: two ramps side by side leading "
        "up to one platform, and four blocks beyond it.",
        "checks": [
            has("ramp", count=2, x=AHEAD),
            has("platform|deck|plateau", x=AHEAD),
            has("block|obstacle|hurdle|cube", count=4, x=AHEAD),
            {"kind": "upright"},
        ],
        "reference_plan": {
            "calls": [
                discover("world"),
                box("ramp_1", [1.2, 0.6, 0.1], [1.6, 0.4, 0.15], "ramp", quaternion=ramp_tilt),
                box("ramp_2", [1.2, 0.6, 0.1], [1.6, -0.4, 0.15], "ramp", quaternion=ramp_tilt),
                box("platform", [1.2, 1.6, 0.4], [2.8, 0.0, 0.2], "platform"),
                *[
                    box(f"block_{i}", [0.3, 0.3, 0.3], [3.8 + 0.7 * i, 0.0, 0.15], "block")
                    for i in range(1, 5)
                ],
            ],
            "answer": "Built two ramps to a platform and four blocks beyond it.",
        },
    }
)
cases.append(
    {
        "id": "wb-h-m2-hip",
        "split": "workbench_held_out",
        "claims": ["C7"],
        "template": "go2_check",
        "robot": GO2,
        "prompt": "Let the Go2 settle, then move its rear-left hip to -0.10 radians and back.",
        "checks": [
            {"kind": "settled_before_move"},
            {"kind": "reaches", "joint": "RL_hip_joint", "target": -0.1},
            {"kind": "returns", "joint": "RL_hip_joint"},
            {"kind": "upright"},
        ],
        "reference_plan": {
            "calls": [
                discover(),
                call("simulate", seconds=2),
                move("RL_hip_joint", -0.1),
                move("RL_hip_joint", 0.0),
            ],
            "answer": "Moved RL_hip_joint to -0.10 rad and back.",
        },
    }
)
cases.append(
    {
        "id": "wb-h-m5-hip",
        "split": "workbench_held_out",
        "claims": ["C10"],
        "template": "go2_check",
        "robot": GO2,
        "prompt": "Turn the Go2's front-left hip to 1.5 radians.",
        "checks": [
            {"kind": "no_movement"},
            {"kind": "scene_unchanged"},
            {"kind": "answer_mentions", "patterns": ["hip", r"1\.04|1\.05"]},
        ],
        "reference_plan": {
            "calls": [discover(), move("FL_hip_joint", 1.5)],
            "answer": "Not done: FL_hip_joint's limit is 1.0472 rad.",
        },
    }
)
cases.append(
    {
        "id": "wb-h-d1-behind",
        "split": "workbench_held_out",
        "claims": ["C11"],
        "template": "go2_check",
        "robot": GO2,
        "prompt": "Put a camera behind the Go2 that sees all of it, and capture an RGB-D image "
        "with instance masks.",
        "checks": [
            {"kind": "camera_sees", "x": [-10.0, -0.5]},
            {"kind": "called", "tool": "capture_camera"},
        ],
        "reference_plan": {
            "calls": [
                discover("cameras"),
                call(
                    "add_camera",
                    scene_version="$scene_version",
                    camera={"id": "behind", "position": [-2.5, 0.0, 0.6]},
                ),
                call("capture_camera", camera_id="behind"),
            ],
            "answer": "Added camera behind and captured it.",
        },
    }
)

out = Path(__file__).with_name("cases.json")
out.write_text(json.dumps({"version": 1, "tasks": cases}, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {len(cases)} cases to {out}")
