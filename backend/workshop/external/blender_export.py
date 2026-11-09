"""Trusted generation runner, executed by Blender ONLY inside the external-tool sandbox.

Runs the model's authoring code once per seed on an empty scene, then reads each
result with blender_scene exactly as an imported file is read.
"""

import contextlib
import hashlib
import io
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
    # Whatever the code prints (measurements, choices) goes back to its author, whether
    # the build succeeds or fails.
    variant = Path("/workspace/variants") / str(seed)
    variant.mkdir(parents=True, exist_ok=True)
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            exec(compile(code, "authoring.py", "exec"), namespace)
    finally:
        (variant / "authoring.txt").write_text(printed.getvalue()[-4000:])
    extract(
        variant / "import",
        look=request.get("look", "baked"),
        source_sha256=code_sha256,
        # Drafts are looked at, never loaded.
        display=not request.get("draft", False),
    )
