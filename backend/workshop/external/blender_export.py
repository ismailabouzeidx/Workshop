"""Trusted generation runner, executed by Blender ONLY inside the external-tool sandbox.

Runs the model's authoring code once per seed on an empty scene, then reads each
result with blender_scene exactly as an imported file is read.
"""

import hashlib
import json
import random
import sys
from pathlib import Path

import bpy

# Read-only authoring helpers: `from workshop_blender import MATERIALS, use_material`.
sys.path.insert(0, "/opt/workshop")
from blender_scene import extract  # noqa: E402

request = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
code = request["authoring_code"]
code_sha256 = hashlib.sha256(code.encode()).hexdigest()
for seed in (*request["train_seeds"], *request["evaluation_seeds"]):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 1
    random.seed(seed)
    namespace = {"bpy": bpy, "seed": seed, "random": random, "__name__": "__authoring__"}
    exec(compile(code, "authoring.py", "exec"), namespace)
    extract(
        Path("/workspace/variants") / str(seed) / "import",
        look=request.get("look", "baked"),
        source_sha256=code_sha256,
    )
