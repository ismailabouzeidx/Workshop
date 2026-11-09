"""Trusted importer, executed by Blender ONLY inside the external-tool sandbox.

Opens a scene file without running its scripts and reads it with blender_scene;
Workshop checks every value again outside the sandbox.
"""

import hashlib
import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, "/opt/workshop")
from blender_scene import extract  # noqa: E402

request = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
source = Path("/workspace/source") / request["source_name"]
digest = hashlib.sha256()
with source.open("rb") as stream:
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)

if request["format"] == "blend":
    # The file's own Python (startup scripts, registered text blocks) never runs.
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))

extract(
    Path("/workspace/import"),
    look=request.get("look", "materials"),
    source_sha256=digest.hexdigest(),
    display=True,
)
