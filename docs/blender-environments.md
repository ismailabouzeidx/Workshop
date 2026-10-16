# Generated environments

The `assets` tool group authors new static worlds with Blender Python, exports
portable geometry, validates physical spawn/support, and loads an accepted
variant through the existing simulation owner. The model writes actual `bpy`
code; Workshop does not map phrases to a fixed warehouse preset.

## Setup

Install the pinned Python requirements. Install Blender separately, plus Linux
Bubblewrap and util-linux (`bwrap` and `prlimit` must be on PATH). Blender 5.2.1
LTS was verified; authoring uses its built-in OBJ exporter. Set this in `.env`:

```bash
WORKSHOP_BLENDER=/absolute/path/to/blender
```

You can instead put `blender` on PATH. Launch `./workshop`, open a project, prepare
and pause it, and connect a tool-capable model. Missing setup is shown by
**Inspect tools** and `list_external_tools`; generation is omitted from the
language bindings until its executable dependencies are present. Workshop also
starts a trivial Bubblewrap sandbox (re-checked every 30 seconds) and omits
generation, with the `bwrap` error, when the host forbids it. There is no
unrestricted fallback.

Ubuntu 24.04+ restricts unprivileged user namespaces with AppArmor
(`kernel.apparmor_restrict_unprivileged_userns=1`), so `bwrap` started from a normal
terminal fails with `setting up uid map: Permission denied` or
`loopback: Failed RTM_NEWADDR`. Allow them for `bwrap` only, as Ubuntu does for
Flatpak, by creating `/etc/apparmor.d/bwrap`:

```text
abi <abi/4.0>,
include <tunables/global>

profile bwrap /usr/bin/bwrap flags=(unconfined) {
  userns,

  include if exists <local/bwrap>
}
```

Then load it with `sudo apparmor_parser -r /etc/apparmor.d/bwrap`. This lets any
local program use `bwrap` to create user namespaces, the default on distributions
without this restriction.

Example language task:

> Generate a new warehouse in Blender with a solid floor, two walls and a wide
> doorway. Vary obstacle positions with training seed 42 and evaluation seed
> 1042. Leave space for a Go2 at (-3, 0, 0.55). Validate both layouts, load the
> training layout, then spawn a Go2 and add a front RGB-D camera.

The result depends on the connected model's ability to author valid Blender
code and follow the tools. Tool completion and physical validation are recorded
independently of its final statement. Invalid code or unsupported geometry
produces an explicit failed job. Its message, including the Python traceback from
the authoring code, is returned to the model. After a failed job the model may submit
corrected code, up to three generation attempts per run; nothing is retried implicitly.

## Textures

`resources/materials/manifest.json` pins 35 CC0 textures from
[Poly Haven](https://polyhaven.com) (grass, soil, rock, sand, snow, thatch, wood,
concrete, brick, plaster, tiles, asphalt, metal and rubber) by direct 1K JPEG URL,
SHA-256, size, real-world tile size and mean color. `scripts/fetch_materials.py`
downloads them once to `artifacts/materials` (or `WORKSHOP_MATERIALS`) with a
Workshop User-Agent, as Poly Haven's API terms ask, and rejects any file whose hash
differs. Textures are credited to Poly Haven wherever they are listed.

The sandbox mounts that folder read-only at `/materials`, only when it holds exactly
the pinned files. Authoring code applies one per object:

```python
from workshop_blender import use_material

use_material(floor, "leafy_grass")                 # tiles at its real 2 m size
use_material(crate, "weathered_brown_planks", scale=1.0, tint=(1.0, 0.9, 0.8))
```

`list_materials` returns the IDs, names, tile sizes, mean colors and tags. The runner
records each object's request; the host worker checks the ID against the manifest, the
scale (0.2–20 m per tile) and tint, and allows at most 8 different textures per
environment. It then writes a canonical render OBJ with world-aligned box-projected
UVs, so textures continue across neighbouring objects, and smooth normals only across
edges under 35°. Model-written UVs and sandbox image files are never used: the texture
bytes come from the verified library. Both go into the job's `blobs/` folder, created
by the host after Blender exits, and into the project's `assets/` folder when a variant
is loaded. Flat colors use the Principled Base Color when set, otherwise the viewport
color, converted from Blender's linear values to sRGB.

A procedural node tree linked into the Principled Base Color (Noise, Voronoi, color
ramps and so on) is baked inside the sandbox with Cycles on the CPU: its color over
one unit square of its texture coordinates, 512 px by default
(`material["workshop_resolution"]`, 64–1024). The host accepts only square PNGs
named by the runner, checks their size before decoding, makes them repeat without
seams by cross-fading with half-offset copies one axis at a time, re-encodes them,
and maps them like library textures every `material["workshop_scale"]` meters
(default 2). Baking is deterministic, so identical materials across seeds share one
file. A bake costs well under a CPU-second; `export.json` records the runner's
CPU-seconds against the 240 CPU-second limit. Library and baked textures together
are limited to 8 per environment. Normal, roughness and other maps are not baked:
neither MuJoCo renderer uses them.

## Previews

After a job's variants are imported, the worker renders two JPEG previews of each
one with Workshop's own MuJoCo renderer (headless EGL), through the same compile path,
textures and look as the editor: a 768 × 432 overview framed on the variant's bounds,
with a Go2 at the first spawn point for scale, and a 480 × 360 robot-eye view from that
spawn looking along +X, the direction a spawned robot faces and walks. They show what
Workshop will actually draw, not Blender's rendering. Files go into the job's
`previews/` folder, created by the host after Blender exits, with their SHA-256 on the
variant; the service refuses an altered file. The **Environments** tab shows both
thumbnails for the selected variant. A host without offscreen OpenGL still gets a
ready job, with the reason on the variant.

## Looking and revising

At the start of a language run Workshop asks whether the connected model accepts
images: OpenRouter's public model metadata (`input_modalities`, no key or task content
sent) or Ollama's `/api/show` capabilities. `WORKSHOP_AGENT_VISION=1` or `0` overrides
the answer; an unreachable probe means text only. For an image-capable model, a ready
`generate_environment` result is followed by one user message carrying the first
training seed's two previews, and `preview_environment(job_id, seed)` shows any other
variant. The images ride only on the next model call, so they are not resent. Earlier
attempts' `authoring_code` is shortened in the history; the newest stays in full for
the model to revise.

Such a model may then revise a ready job, generating a corrected one, up to 2 times
and only after it has been shown that job's previews; together with retries after
failed jobs, a run makes at most three jobs. Text-only models validate and load the
ready job instead. Every attempt is a separate recorded job. Language runs now allow
1200 seconds and 4096 output tokens, so three generations and longer authoring code fit.

## Contracts and ownership

| Tool | Result |
|---|---|
| `list_external_tools` | Registered provider IDs, setup availability and adapter descriptions. |
| `list_materials` | Pinned CC0 texture IDs, names, real tile sizes, mean colors and tags, with Poly Haven attribution. |
| `preview_environment` | For image-capable models: the overview and robot-eye previews of a ready variant, sent as images on the next call. |
| `generate_environment` | Managed job UUID, variants, hashes and library versions. Waits off the GUI thread; Stop cancels its owned job. |
| `environment_status`, `list_environments` | Actual job status, variant inventory and validation evidence. |
| `cancel_environment` | Terminates and reaps the generation process, retaining partial artifacts. |
| `validate_environment` | Headless MuJoCo spawn-volume, drop/contact and settling probes. |
| `load_environment` | Same-owner scene transaction, using job UUID, seed and current scene version. |

`GenerateEnvironment` accepts a description, bounded `authoring_code`, distinct
`train_seeds`/`evaluation_seeds`, 1–4 separated `spawn_points` and CoACD collision
tolerance. Blender receives `bpy`, `seed` and seeded `random`. Use meters, Z-up,
and robot-root spawn heights. Author closed mesh solids, including a physical
floor. Modifiers are applied during export. Surfaces are library textures or flat
colors (see Textures); animation, lights and dynamic Blender objects are not imported.

The durable `EnvironmentService` owns a background worker separately from the
agent turn, Qt and the interactive physics clock. `ProviderRegistry` resolves
fixed adapters; agents cannot supply executable names, shell commands or output
paths. Add another provider by implementing its SDK adapter, validated request
and result contracts, lifecycle and actual verification. A registered description
alone does not create a working tool.

Blender authorship runs inside Bubblewrap with an empty environment, no network,
no host home, read-only runtime files and one writable job directory. The host
processor never executes the author's code. Subprocess groups and Bubblewrap's
parent lifetime stop descendants on cancellation/closure. Jobs have a 240-second
total deadline, a 140-second Blender deadline, CPU/data-memory/file limits and
monitored export/log budgets. The isolated `/tmp` has a 256 MiB limit. These are
local resource guards, not a distributed job scheduler.

`Trimesh` welds OBJ seams, checks bounded watertight solid geometry and normals,
and builds convex hulls for already convex objects. `CoACD` decomposes concave
objects; visual triangles and convex collision solids are separate. MuJoCo
normally collides against a mesh's convex hull, so importing a concave room as
one collider would fill its empty space. Workshop keeps decomposed colliders
under the terrain body for shared editor/training contact sensing. The visual
mesh has no contact; opaque collision meshes stay in hidden group 5, included by terrain rays and
excluded from viewport and RGB-D rendering.

The physical validator compiles those same colliders in its own bounded CPU
probe world. At every spawn it checks a 0.7 × 0.36 × 0.36 m root clearance volume,
then drops a sphere and measures stable support after 2.5 simulated seconds.
This verifies floor/support and approximate spawn clearance; it does not certify
all robot limbs, reachable routes, planning or learned skills. Generated worlds
have no invisible fallback ground plane. An absent floor fails validation.

Loading requires successful physical validation and unchanged managed geometry
checksums. It replaces props/terrain, retains robots and cameras, moves retained
robots to validated spawn points and rebuilds/warmups the existing owner before
swapping. Failure retains the old world. Default later robot spawning uses those
spawn points. Save the project to preserve its portable mesh arrays; reopening
needs no Blender process to render or simulate an already saved scene.

## Reproducibility and held-out evaluation

Artifacts live under `<project>/.workshop/environments/<job UUID>/`: accepted
request, authoring source, logs, seed directories containing `.blend`/OBJ files,
portable `asset.json`, and job/validation records. Source-code and geometry hashes,
seeds, train/evaluation split and library versions bind outputs to their generator.
Symlinks, unexpected file paths, altered manifests, non-solid geometry and
oversized exports are rejected. Bounds and vertices are limited to 32 meters;
there are at most 48 objects, 4096 vertices/8192 triangles per visual object,
16 convex collision parts per object, eight seeds per split and 64 MiB of raw
exports per job. Portable project JSON is capped at 8 MiB.

Geometry-only hashing rejects an evaluation layout identical to any training
layout. Different seed numbers or material colors alone do not establish an
unseen layout. Exact duplicate detection does not establish broad statistical
coverage or semantic novelty. A generator must actually use `seed` to change
physical geometry.

For a loaded **train** variant, Go1/Go2 `walk` PPO copies its actual static meshes
and spawn into mjlab's vectorized world. Generated worlds currently support the
existing velocity-tracking objective; authoring stairs does not create a new
stair/navigation reward automatically. A terrain override and training on an
evaluation split are rejected.

If its managed job contains evaluation variants, validate them before starting
learning. The first evaluation variant becomes an immutable `evaluation_scene`
in the job; both baseline and learned policy are evaluated there. Training
preview uses `training_scene`, while evaluation replay renders
`evaluation_scene`. Evaluation evidence records the held-out environment seed
and geometry hash, separately from the policy's random evaluation seed.
Without an available evaluation variant, evaluation uses held-out robot poses on
the training layout; that is not unseen-world evaluation. Training clones one
selected layout across the rollout batch; multi-layout curricula remain future
work. Other robots/movable props/cameras are excluded as in existing tasks.

## Library choices

| Dependency | Version / license | Role and compatibility |
|---|---|---|
| Blender | 5.2.1 LTS verified / GPL-3.0-or-later | Optional external executable; background `bpy` authoring and built-in OBJ export. Not embedded in Qt. |
| Trimesh | 4.8.3 / MIT | Portable mesh import/topology/normal/hull validation; Python >=3.8. |
| Poly Haven textures | 35 × 1K JPEG, pinned by SHA-256 / CC0-1.0 | Optional albedo library fetched by `scripts/fetch_materials.py`; credited in `list_materials` and the Environments tab. |
| CoACD | 1.0.14 / MIT | Convex decomposition of concave solids; Python >=3.9, Linux ABI3 wheel works on the supported Python range. |
| NumPy | 2.3.4 / BSD-3-Clause | Geometry arrays; pinned to retain compatibility with mjlab's media dependencies. |
| Bubblewrap | System executable / LGPL-2.0-or-later | Linux process/filesystem/network isolation. |

References: [Blender Python API](https://docs.blender.org/api/current/),
[Trimesh](https://trimesh.org/), [CoACD](https://github.com/SarahWeiii/CoACD),
[MuJoCo mesh geometry](https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-mesh),
[Bubblewrap](https://github.com/containers/bubblewrap).

Verification: opt-in Blender tests cover real seeded export, same-seed geometry
reproducibility, train/evaluation duplicate rejection, isolation and worker
cancellation. CPU probes, owner rollback, portable save/reopen and tamper checks
also run in the normal contract suite. Native/CUDA results and a generated-world
screenshot are recorded in [the measured verification](blender-verification.json).
