# Blender environments

The `assets` tool group authors new static worlds with Blender Python, validates
physical spawn/support, and loads an accepted variant through the existing simulation
owner. The model writes actual `bpy` code for a whole scene — rooms, furniture,
materials and lights — and Workshop reads the result exactly as it reads a scene you
[import](#importing-scenes) from Blender or any glTF tool: evaluated modifiers,
convex collision shapes, a spawn point and, by default, lighting baked by Cycles.
Workshop does not map phrases to a fixed preset.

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

> Generate a cosy two-room house in Blender: a living room with a sofa, rug, table
> and chairs, and a bedroom, joined by an open doorway, with windows and warm
> afternoon sunlight. Use library textures for the floor and walls. Leave a Go2
> spawn in the living room, validate it and load it.

The result depends on the connected model's ability to author valid Blender
code and follow the tools; Sonnet-class models write convincing multi-room scenes,
small local models rarely do. Tool completion and physical validation are recorded
independently of its final statement. Invalid code or unsupported geometry
produces an explicit failed job. Its message, including the Python traceback from
the authoring code, is returned to the model. After a failed job the model may submit
corrected code, up to eight generation attempts per run (each receipt counts those
left, and the last is told to be a baked, non-draft job); nothing is retried implicitly.

A task may also carry a spend budget in dollars (the **$** field beside the prompt; 0 is no
budget), metered from the cost the provider reports for every model call, so a local
Ollama model has nothing to meter. The agent reads it in its instructions and in every
tool result (`budget.spent_usd`, `budget.left_usd`), and `generate_environment` adapts the
rounds to it: it measures what the model time between two generations cost (writing the
scene, then looking, critiquing and revising), and once the spend left covers fewer than two
such cycles it refuses another draft and says to make the next build the final one, baked
and loadable; when it covers less than one it refuses generation and says to load the best
ready job. Once the budget is used up the model can only answer in text, so a scene left
loaded before that is the task's result. The run record keeps the spend (`spent_usd`).

## Textures

`resources/materials/manifest.json` pins 35 CC0 textures from
[Poly Haven](https://polyhaven.com) (grass, soil, rock, sand, snow, thatch, wood,
concrete, brick, plaster, tiles, asphalt, metal and rubber) by direct 1K JPEG URL,
SHA-256, size, real-world tile size and mean color. `scripts/fetch_materials.py`
downloads them once to `artifacts/materials` (or `WORKSHOP_MATERIALS`) with a
Workshop User-Agent, as Poly Haven's API terms ask, and rejects any file whose hash
differs. Textures are credited to Poly Haven wherever they are listed.

The sandbox mounts that folder read-only at `/materials`, only when it holds exactly
the pinned files. Authoring code applies them per object:

```python
from workshop_blender import use_material

use_material(floor, "leafy_grass")                 # tiles at its real 2 m size
use_material(crate, "weathered_brown_planks", scale=1.0, tint=(1.0, 0.9, 0.8))
```

`list_materials` returns the IDs, names, tile sizes, mean colors and tags.
`use_material` builds a real Blender material that box-projects the texture in world
space every `scale` meters, so Cycles sees it when baking lighting or rendering photos,
and records the request on the material. The host checks the ID against the manifest,
the scale (0.2–20 m per tile) and tint, and maps the texture the same way in the editor,
so textures continue across neighbouring objects. The texture bytes always come from the
verified library, never from the sandbox. Render files go into the job's `blobs/` folder,
created by the host after Blender exits, and into the project's `assets/` folder when a
variant is loaded. Flat colors use the Principled Base Color when set, otherwise the
viewport color, converted from Blender's linear values to sRGB.

A procedural node tree linked into the Principled Base Color (Noise, Voronoi, color
ramps and so on) is baked inside the sandbox with Cycles on the CPU: its color over
one unit square of its texture coordinates, 512 px by default
(`material["workshop_resolution"]`, 64–1024). The host accepts only square PNGs
named by the runner, checks their size before decoding, makes them repeat without
seams by cross-fading with half-offset copies one axis at a time, re-encodes them,
and maps them like library textures every `material["workshop_scale"]` meters
(default 2). Baking is deterministic, so identical materials across seeds share one
file. A bake costs well under a CPU-second; each seed's `scene.json` records the
runner's CPU-seconds so far against its limit (5400 for generation, 1800 for imports). All textures of a scene
share its budget of 8 million texels: the scene's own images, then the library's photo
textures, then the swatches baked from procedural materials are downscaled to fit, largest
first, and only a scene that overflows at their smallest fails. Normal, roughness and other maps are not baked:
neither MuJoCo renderer uses them. With baked lighting (the default), surfaces show
their lightmap instead, which already holds their textures' colors.

## Models, textures and skies from Poly Haven

The pinned library covers ground and wall surfaces; for furniture, props, vehicles,
plants and skies the agent shops the rest of Poly Haven's CC0 catalog (about 520
models, 870 textures and 1,000 skies). `browse_assets` with no category lists the
catalog's sections and their counts (Furniture/Seating, Furniture/Tables,
Lighting/Ceiling, Nature/Trees, Tools & Equipment/Hand Tools; textures' Wood or Stone;
skies' Interiors or Pure Skies), and with one lists every asset filed there with its id,
real size and polycount, so a shopping list is written from what exists rather than
guessed. `search_assets` returns IDs, names, sections, tags, real sizes in meters and
polygon counts; `queries` searches a whole list at once, one result set per query. A query
may list alternatives ("tyre barrel bucket"): assets matching the most words come first,
plurals match ("shelves" finds shelf models) and a word inside a name counts ("shelf"
finds a bookshelf). `fetch_asset` downloads up to 24 assets per call, 64 per run, so a
whole scene's props cost one or two tool calls; a model Poly Haven publishes without a
glTF file is listed under `failed` with the reason instead of ending the run (64 per run):

- models as Poly Haven's 1K glTF with its textures;
- textures as their 1K color, roughness and height maps, and their 2K copies where Poly
  Haven has them, for Cycles and the editor's display scene (MuJoCo and the robot
  cameras keep the 1K files; a texture cached before Workshop kept height maps or 2K
  copies is topped up once on its next fetch);
- skies as a 1K HDR, and the 4K copy where there is one: Cycles lights and photographs
  with it, and the editor shows it behind every window.

Downloads have no size cap: Poly Haven's mature scanned trees are hundreds of MiB at 1K
(`pine_tree_01` is 17 million triangles), and `use_model` lightens any model to its
`triangles=` budget inside Blender's 8 GiB.

Only `api.polyhaven.com` and `dl.polyhaven.org` are contacted, from the host process,
with Workshop's User-Agent, and never with redirects. File paths are checked and every
file must match the size and MD5 Poly Haven lists before it is kept. The cache
(`artifacts/polyhaven`, or `WORKSHOP_ASSET_CACHE`) records each file's SHA-256, and a
file that changes afterwards is refused. A run may fetch at most 64 assets. Catalogs are
cached for a week, and an asset is downloaded once.

Generation jobs mount the cache read-only at `/assets`; Blender itself still has no
network. Authoring code places downloads with the same helpers:

```python
from workshop_blender import use_material, use_model, use_sky

cart = use_model("tool_cart", location=(1.5, 2.6, 0.0), rotation=1.57)
use_model("tool_cart", location=(-2.0, 2.6, 0.0))      # shares the first one's meshes
use_model("hand_truck", location=(0.5, 3.0, 0.0), collision=False)  # decoration only
use_material(floor, "concrete_floor_worn_001")          # a downloaded texture
use_sky("kloofendal_48d_partly_cloudy")                 # lights bakes and photos
```

`use_material(..., variation=0.3)` shades a texture within 30% in slow noise about four
tiles across, so an 80 m ground stops showing its repeats from above; Cycles and baked
lighting show it, a live-lit surface in the editor does not. `use_material` also turns a
downloaded texture's height map into a Cycles bump about 2 cm
deep per meter of tile, so photos, looks and baked lighting show the relief of litter,
stones and grain that the photo texture alone shows flat at grazing light. The editor
draws the color map as before; a baked surface carries the bump in its lightmap.

Many Poly Haven vegetation and rock files hold several plants or stones side by side:
`fir_tree_01` is three firs in a row, and the saplings come in threes, which is why a
catalog width of 20 m or more on a single tree is a tell. Placed whole, such a file always
shows the same row. `model_parts(id, triangles=...)` splits it into one root per part,
each standing at its own foot at the origin, with the thinned needles and leaves visual
only (`leaves_collide=True` keeps them solid) so trunks collide and a robot passes under
the branches; `place_copy(part, location, rotation, scale)` places more copies sharing
its meshes. Lightening keeps a model's vertex colors: Poly Haven's firs take both their
bark color and their needle cut-out from them, and until 2026-11-08 every thinned copy
rendered as black poles without needles. Neither editor renderer has vertex colors, so
an image multiplied by vertex colors exports as its image (bark and needles show their
textures in the editor), and in a baked scene a procedural material on surfaces too fine to
bake (grass blades sharing one UV square) still gets its swatch instead of the default
white of an unbaked color.

Models arrive at their real size with their base at z = 0 (a file whose origin sits
elsewhere, as a hanging lamp's does at its mount, is moved so, and the variant's output
says by how much and how tall the model is), parented to an Empty that
`location`, `rotation` (about Z) and `scale` move; `on=<object>` stands a model on top of
another object or placed model (a toolbox on a bench), and `bounds_of(obj)` measures
anything. A model denser than 200,000 triangles is lightened at import to about that
(`triangles=` sets the budget), so a dozen Poly Haven trees stay under the scene's
3 million while their canopies keep enough leaves to read as trees: solid surfaces are edge-collapsed, while scattered pieces such as leaf sprigs
and twigs are thinned whole, the survivors enlarged to keep their cover, because
collapsing them turns a canopy into confetti. It happens once, is printed into the
variant's output, and later copies share the lightened meshes (so a park of ten trees
costs one tree's memory). The lightened meshes are what physics, the MuJoCo render
files and the robot cameras read; each keeps its full mesh beside it, and right after
physics has read the scene the export puts the full meshes back (thinned leaves
hidden), so the Cycles photos and the editor's display scene draw every model whole.
A model whose file is grossly larger or smaller in every
direction than the size the catalog lists (one shelf's file is ten times its catalog
size) is scaled to the listed size, and the scaling is printed into the variant's output;
a single long axis is left alone, since a tree's listing spans the LOD copies in its .blend. Later copies of a model share the
first one's meshes, materials and textures, so repeated chairs cost no extra texture
budget. They collide like any other object unless `collision=False`. A downloaded
texture becomes a library material: the host takes its color map from the verified
cache and tiles it at Poly Haven's real-world size. A sky lights the Cycles bake and
photos. A scene without lamps also gets Workshop's default sun, so the editor has
shadows. Each environment's notes credit the Poly Haven assets it uses.

![A generated garage furnished with Poly Haven models](images/workshop-polyhaven-garage.jpg)

A user-style run built this garage from "make a realistic garage for the robot to
explore": the agent asked what kind of garage, fetched a workbench, drill press, tool
and storage carts, barrels and boxes, wrote only the walls and floor itself, and the
result generated, baked and validated in about a minute.

Measured with a real 29,394-triangle tool cart, a downloaded concrete texture and a
sky on an 8 m slab: generation took 12 s with live materials and 29 s baked on the CPU.
The cart became 31 convex shapes, and a robot spawn was found beside it. A detailed
model unwraps into many lightmap islands whose packing margins would crowd out the
atlas, so a scanned model's own UV layout serves as its islands instead, and a model
without a usable layout that is tessellated finer than four texels per triangle keeps
live lighting; here the scene took one 1024² atlas. Scene bounds and the far-atlas
split weigh every object equally, so one finely modelled prop does not shrink them
onto itself.

## Rooms, slabs and stacking

Architecture is the one thing the agent still models itself, and the one thing that
went wrong most often: walls with holes cut by Booleans, floors below or above zero,
props placed through each other. `room(size, height, thickness, center, openings,
ceiling, floor_material, wall_material, ceiling_material)` builds a rectangular room
from solid boxes: a floor slab whose top is z = 0, four walls outside the inner
footprint, an optional ceiling, and every opening `(wall, offset, width, height, sill)`
cut as separate wall pieces (a lintel above, a sill below a window), so each piece stays
a convex solid that collides. `box(name, size, center)` makes any other slab or block.
Whatever the authoring code prints comes back as the variant's `output` (its last 2,000
characters), and with a failed job's error, so an author measures a model with
`bounds_of` and prints the result rather than guessing or raising to see a value.

## Sculpted ground

Ground need not be flat. MuJoCo collides convex shapes, and a hull around hills fills
their valleys, so the robot would walk on air over every hollow. Before this, a sculpted
ground of more than 512 faces was visual only, and a closed one went to CoACD, which
spent over 12 minutes on one 20,000-face hillside without finishing (2026-11-09).
Workshop now turns sculpted ground into a MuJoCo heightfield (`external/ground.py`): one
exact collision shape that contacts, rays and the robot's height scan all see, as mjlab's
own rough terrain is.

- **What counts as ground.** A connected part of a colliding object becomes ground when
  it spans at least 2 m on each side and 16 m², is not within 2 cm of a plane (flat
  floors stay exact slabs), and its upward faces cover its footprint once. A cave or an
  overhang has a second upward layer over more than 2 % of the footprint and stays with
  the convex shapes. Rocks and trees joined to the ground object are separate parts and
  keep their own shapes. `workshop_ground = True` on an object (or a parent) makes all of
  it one ground; `False` keeps it convex.
- **The grid.** Heights are sampled every 10 cm, or coarser so that a scene's grounds hold
  at most 1,048,576 samples together (a 100 m square at 10 cm). mujoco_warp tests a shape
  against every prism (two per cell) in its bounding box that reaches above the shape's
  lowest point, separated or not, keeps the first 50 in row order and skips the rest; at
  5 cm a 0.4 m crate met about 128 and sank 0.4 m into the hills, and on 13 cm cells a
  0.6 m crate kept the contacts of one side only and slid 3.5 m over them. A scene with
  movable objects coarsens its heightfields when it is compiled to a quarter of the
  diagonal of their widest collision shape, which no pose exceeds, so a shape spans at
  most 5 x 5 cells: a 0.6 m crate rests on 26 cm cells, a 0.8 m one on 35 cm. Robots
  touch the ground with their feet and are unaffected.
- **Parts.** Each ground becomes its own static parts: its heightfield, its own render
  triangles and a coarse closed proxy drawn if render files are missing. A ground with
  more than 262,144 triangles or 32 render surfaces is split into tiles that share their
  middle line of heights. Outside the ground's outline but inside its grid the heights
  lie at its lowest point; the notes give that share when it is over 5 %.
- **Authoring.** `terrain(size, relief, feature, roughness, cell, flat, seed, material,
  scale, variation)` builds a smooth-shaded grid of hills from Blender's fractal noise,
  `relief` meters from the lowest hollow to the highest top, tagged as ground. `flat`
  lists `(x, y, radius)` spots levelled to their centre's height and blended back over
  half the radius again; the ground at the origin, or at the first flat spot, is at
  height 0. `ground_at(x, y, on=obj)` reads a surface's height by casting a ray onto that
  object and its parts; without `on` it reads the highest visible mesh, a canopy
  included. `use_model(..., on=obj)` and `place_copy(..., on=obj)` stand a model on the
  surface under its location, or on the object's top when the location is beside it,
  then lower it until the part of its base nearest the surface touches, so a fallen
  trunk never hangs over a hollow; `rest_on(obj, on)` does that to anything. Parts split
  by `model_parts` are rooted at their own base, so a fir standing higher in its file
  than its neighbours no longer floats by the difference.
- **Checks.** Spawn search reads the heightfield as floor and accepts ground rising about
  7° (3 cm plus 12 cm per meter over 0.4 m). The validator drops a robot-footprint box,
  which stands on a slope where a sphere would roll. The layout report judges every
  object over the ground, trees and rocks included, by the heights under its base:
  floating when no part of the base reaches the ground, sunk when all of it lies deeper
  than a fifth of the object's height, since rocks and posts are set into the ground a
  little. Photo and look cameras stand their eyes on the ground under them.

Measured on 2026-11-09 with a 16 m hillside sampled every 10 cm: the Go2 stands on its
feet in the editor's physics with four contacts; a 0.4 m mesh stone rolls on the surface
at its radius; mjlab builds the walking task's training environment with the heightfield,
its terrain scan sees 1.2 m of relief, and nothing goes unstable. On a 27° spot most
standing robots with zero actions fell within 6 s; on a 13° spot 12 of 16 did, so keep
spawns level.

## Movable objects

Everything a Blender scene holds becomes static scenery unless it is tagged movable.
Before this, crates, balls and chairs authored in Blender were welded into the static
parts with the walls, and only editor primitives and training task objects could move.
A `workshop_mass` custom property in kilograms, on an object or on a parent, now makes
the nearest tagged object and everything under it one body: it falls, slides, tips and
is pushed by robots in the editor's physics.

- **Authoring.** `box(..., mass=12)`, `use_model(id, ..., mass=2)` and
  `place_copy(model, ..., mass=2)` take kilograms; `movable(obj, kg)` tags anything else,
  and is the same as `obj["workshop_mass"] = kg`, which an imported `.blend` can carry
  too. A copy made with `use_model` or `place_copy` is movable only when given its own
  `mass`. Parts tagged `workshop_collision = False` under a movable parent (a label, a
  handle) ride along without colliding. A scene may hold 16 movable objects of up to
  1,000 kg each; a Go2 weighs 15 kg, so what it should push must be lighter than that.
  An object inside an instanced collection or a scatter is a body per copy.
- **Frame.** The body is turned as the tagged object is (its nearest rotation, without
  scale or shear) and centred on its own bounds in that frame, so a crate turned 30°
  collides as an axis-aligned box, which MuJoCo contacts exactly, and the editor shows
  its true size. Its collision shapes come from its own triangles as for any object
  (convex hulls, CoACD, slabs, merging), decomposed before the static scene so the time
  budget goes to them first; more than 32 shapes become one hull. Its mass is spread
  over its shapes by their volume.
- **Look.** A movable object keeps its own render surfaces and textures and stays out of
  the lighting bake, so its light follows it when it moves or tips. Its shadow on the
  floor is baked where it was authored and stays there. Robot cameras draw it as a plain
  stand-in, its largest convex shape in its main color, as they draw training task
  objects.
- **Spawns and validation.** Spawn search treats movable objects as obstacles that are
  never floor, so a robot never starts on a crate or within 0.4 m of one; the validator's
  clearance and drop probes see them standing where they start.
- **Sculpted ground.** Movable objects coarsen the heightfields when the scene is
  compiled to a quarter of their widest collision shape's diagonal (see [Sculpted
  ground](#sculpted-ground)): a 0.6 m crate rests on 26 cm cells. A 5 m log coarsens the
  whole ground to 1.3 m cells, so on sculpted ground keep movable things under about a
  meter and leave long logs static.
- **Loading and training.** Loading places them where they were built, beside the
  static parts, and keeps robots at the spawn points. Training copies only static
  geometry, as before: movable objects are left out and listed in the job's receipt.

The importer's notes name each movable object with its mass and convex shapes, and the
live scene's edit summary lists the tagged objects. Measured on 2026-11-09:

- A synthetic yard: a 12 kg crate turned 30° and 0.3 m above the floor fell and rested
  at its half height within 1 cm, still turned 30°; a ball of 64 hull vertices rolled on.
- Real Blender (5.2.1, baked): a crate tagged on its parent Empty with a label that only
  shows, a UV sphere and two copies of an instanced stool became four bodies with live
  lighting beside the baked floor; the build took 49 s, and after 2 s the crate lay on
  the floor and the stools stood, all at rest.
- mjlab: a Go2 standing 5 cm behind the imported 12 kg crate, shoved forward at 2 m/s,
  pushed it 4.8 cm straight ahead and stayed on its feet; on hills of 26 cm cells the
  crate came to rest on the slope where it landed, with no heightfield overflow.

## Previews and photos

After a job's variants are imported, the worker renders two JPEG previews of each
one with Workshop's own MuJoCo renderer (headless EGL), through the same compile path,
textures and look as the editor: a 768 × 432 overview framed on the variant's bounds,
with a Go2 at the first spawn point for scale, and a 480 × 360 robot-eye view from that
spawn looking along +X, the direction a spawned robot faces and walks. They show what
Workshop will actually draw, not Blender's rendering.

The first training seed of a generated job is also photographed by Cycles, in the same
sandbox as photos of the editor, from the variant's own packed scene with its lights,
materials and sky, at 960 × 540 with 48 samples and denoising: the robot's eye at the
spawn looking along +X, a person's eye from the corner across from the spawn, and a
layout view: under a roof, a cutaway from above with every mesh that hangs wholly above
2.2 m (ceilings, roofs, joists) left out, so the whole layout shows; in the open, an
overlook from the edge of the scene, low enough to keep the sky and the far ground in
the picture rather than a patch floating in space. Photos use the GPU only when
`WORKSHOP_BLENDER_GPU=1`, as photos of the editor do, and take about half a minute per
view on the CPU. They are what the scene can look like; the editor shows a baked
approximation. Files go into the job's `previews/` and `photos/` folders, created by the
host after Blender exits, with their SHA-256 on the variant; the service refuses an
altered file. The **Environments** tab shows all five thumbnails for the selected
variant. A host without offscreen OpenGL or a working Cycles still gets a ready job,
with the reason on the variant.

## Layout report

Every variant carries a `layout` report, measured from each top-level object's world
bounds (a placed model with all its parts, or one scripted mesh): props floating above
whatever lies under them, sunk into the floor, overlapping another prop by more than
30 % of the smaller one's box, or standing outside the floor, plus counts of distinct
models, placements and scripted meshes and the six heaviest assets by triangles. Floors,
walls, ceilings and trees count as architecture and are not judged, except over sculpted
ground (see [Sculpted ground](#sculpted-ground)). Boxes are a rough
measure, so a chair tucked under a table may show as overlapping it. The first findings
are repeated in the variant's notes for the Environments tab, and a scene that reaches
beyond 64 m of the origin fails naming the object, before any bake. A scene heavier
than physics reads is lightened instead of refused (see [Heavy scenes](#heavy-scenes)).

## Building in rounds

A scene is built the way a set designer works, not in one shot. The system prompt lays
out the rounds and the tools make each one cheap. Since 2026-11-08 the agent builds in a
live Blender scene (next section) and drafts from it; `generate_environment` still builds
a whole script in one job, and the rounds below describe both:

1. **Brief.** The agent decides the footprint, style, time of day, zones and a shopping
   list of 25-60 objects in layers (architecture, large pieces, what sits on every
   surface, floor clutter, wall items, light fixtures, plants). The brief is the job's
   `description`.
2. **Shop.** `browse_assets` and `search_assets(queries=[...])` find a real model for
   every object that is not architecture; `fetch_asset` downloads them all.
3. **Draft.** `generate_environment(draft=true)`: no lighting bake and only 15 seconds of
   convex decomposition, so a draft takes about a minute plus its photos. Drafts return
   their layout report and photos but cannot be validated or loaded.
4. **Look.** For an image-capable model the photos follow the ready result as one user
   message; `preview_environment(look='photo' | 'editor')` shows them again. Then
   `critique_environment` asks the connected model, in a fresh context without tools or
   the author's own code in front of it, to judge the photos against the user's request
   as a demanding art director: a score from 1 to 10, what the request asked for that is
   missing, what looks wrong, and up to eight concrete fixes. Scores of 8 or more
   accept; one verdict per job.
5. **Revise.** Fix what the report, the critic and the agent's own look found and
   generate again. A run may make 8 jobs, 6 of them revisions of ready jobs; a model that
   can see must look before revising, and a text-only model revises from the layout
   report.
6. **Finish.** The accepted scene is generated once more with `draft=false` and
   `look='baked'`, validated and loaded.

At the start of a language run Workshop asks whether the connected model accepts
images: OpenRouter's public model metadata (`input_modalities`, no key or task content
sent) or Ollama's `/api/show` capabilities. `WORKSHOP_AGENT_VISION=1` or `0` overrides
the answer; an unreachable probe means text only. Images ride only on the next model
call, so they are not resent. Earlier attempts' `authoring_code` is shortened in the
history; the newest stays in full for the model to revise. Lookups that change nothing
in the scene (`discover_tools`, `observe`, `browse_assets`, `search_assets`,
`fetch_asset`, `list_*`) may run side by side; world-changing tools run one at a time. Time spent inside a generation job does not count against the run's
hour of model time, since the job's own deadlines bound it, and each generation allows
six more model and tool calls. Every attempt is a separate recorded job. A reply whose
last line only announces the next step ("Now I'll build the draft") is asked once for
the call itself, since some models write a long tool call as text and stop; setting
`WORKSHOP_AGENT_TRACE=/path/to/replies.jsonl` records every model reply for diagnosis.

### Measured on 2026-11-08

The same four prompts were run on the previous pipeline (one-shot generation, three
attempts, no photos or critic) and on the rounds pipeline, with the same models through
OpenRouter, one run at a time on a 16-core laptop with an RTX 3060. Each row shows the
robot-eye Cycles photo of the run's last ready job.

![Before and after: old pipeline on the left, rounds on the right](images/workshop-environment-rounds.jpg)

| Scene, model | Old pipeline | Rounds pipeline |
| --- | --- | --- |
| Garage, DeepSeek V4.1 Flash | 52 min, about $0.35, hit its 48-call limit, nothing loadable: a bare hall | 39 min, $0.16, loaded: a lit bay with a covered car, benches, drums and pegboards, 361 objects |
| Garage, Claude Sonnet 5.5 | 21 min, $0.90, 85 objects, no ceiling | 25 min, $3.48, loaded: car, hanging lamps, carts, wainscot |
| Living room, DeepSeek | crashed after one minute on a missing glTF entry, twice | 27 min, $0.13, loaded; eight generations two to three minutes apart; the Go2 stands on the floor |
| Park, DeepSeek | 12 min, $0.03, loaded with live lighting and collapse-decimated trees | 29 min, $0.09, loaded and baked; cobbled paths, statue, hedges; the trees are the weak point |
| Cafe, Claude Opus 5.5 | not run | 27 min, $6.90, loaded; six generations, the critic's 6/10 rose to 8/10 once the agent found the window glass blocking the sun; the best photos of the day; the Go2 stands at its spawn and on open floor |
| Kitchen, DeepSeek, $0.06 budget | not run | 13 min, $0.045, loaded and baked; three drafts, then the agent made the final build "rather than spend the remaining budget" on a third revision; lit in the editor |

Running the loop found faults that single-shot runs never reached, all fixed in the
commits of that day: collapse decimation turned photogrammetry trees into confetti and
a decimate modifier per copy ran Blender out of memory (models are lightened once, by
thinning scattered pieces, and copies share the result); a 140 m lawn failed after a
bake with a message that did not say why (the reach check runs while authoring and
names the object); a draft took 22 minutes to build because a convexity test wanted a
10 GiB matrix and two potted plants' 27,000 leaf hulls made 7 million merge candidates
before the deadline was checked (50 s now); parts failed past 32 materials or 40 parts
(split further; 64 parts); textures failed past the texel budget (downscaled instead);
render files failed past 256 MiB at 2 million triangles (512 MiB); a pendant lamp's
file hangs below its origin (bases are grounded); a 120 m lawn hull let the robot fall
over because MuJoCo's convex contacts jitter on huge flat hulls (box hulls are MuJoCo
boxes now); and DeepSeek repeats a query-less `search_assets` until the run stops (it
gets the catalog's sections instead). The blind critic sometimes answers with nothing
(asked again) and sometimes calls present objects absent, since it judges three photos.

Looking at the cafe in the editor, not only in its Cycles photos, exposed one more
fault: every baked scene of the day had an all-black 2048² lightmap and rendered black
in the editor and robot cameras. Scanned models unwrapped into hundreds of thousands of
lightmap islands, and Blender's packer shrank the layout to fit their margins until no
island covered a texel. Models tessellated finer than the lightmap now keep live
lighting, a collapsed layout fails, and the importer rejects a black atlas; the same
cafe re-imported through the sandbox then drew lit in the editor. Its furniture stayed
flat beside the baked room until the models' own UV layouts became their lightmap
islands (see [Baked lighting](#baked-lighting) below).

![Cafe by Opus 5.5: Cycles photos above; below, the editor before and after the lightmap fix](images/workshop-cafe-opus.jpg)

What still caps quality: the only CC0 trees are 1-2 million triangle scans, so a park
of a dozen real trees sits at the 3 million triangle cap even lightened to 200,000 each,
and models tend to fall back to stylized primitives for the rest; the critic's three
viewpoints; the editor's 2048² lightmaps; the flat live shading of the plants and other
models whose UV layouts stack or mirror and so stay out of the lightmap; and the
Workbench renderer in the editor.

## Importing scenes

**Import scene…** in the **Environments** tab brings in a `.blend` file or a glTF
binary (`.glb`). Workshop copies the file into the job folder while recording its
SHA-256, then opens the copy read-only in the same sandbox as generation: no network,
and the file's own Python never runs (`use_scripts=False`). Blender evaluates the scene
the way it renders it — modifiers, drivers, constraints, linked duplicates and
collection instances — and skips objects hidden from rendering. Everything it reports
is checked again outside the sandbox.

- **Look.** Each material becomes a MuJoCo surface. An image on Base Color (directly,
  through a multiply tint, or through a 2D Mapping node) keeps the object's own UVs; a
  procedural Base Color is baked into a tileable swatch, as for generated worlds; other
  materials keep their color. Transmission stays see-through, emission glows, and
  metallic/roughness set the highlight. Images are downscaled to fit the scene's
  8 million texel budget. The strongest sun light sets the editor's sun direction.
- **Collisions.** Objects collide unless tagged with a `workshop_collision = False`
  custom property (on the object, a parent or its instancer; an MJCF-derived
  `mjcf_collision` property is read the same way). They are static unless tagged with
  `workshop_mass` in kilograms (see [Movable objects](#movable-objects)). Closed parts
  that are nearly convex become their convex hull and clearly concave ones are
  decomposed by CoACD, the biggest objects first so the five minutes of decomposition go
  to what a robot can bump into;
  parts under 0.4 m across keep their hull, since a can's concavity is nothing to a
  robot. An object in more than 32 small pieces (a plant's leaves, pebbles, a shelf of
  books) collides as clumps, one hull per meter-sized cell, rather than as a shape per
  piece: two potted plants once made 27,000 hulls and 7 million merge candidates, and a
  draft that took 20 minutes to build now takes 50 s. Parts that bevels or booleans left
  slightly open count as solids when their faces point outward. A hull that is an
  axis-aligned box (a floor, a lawn, a wall piece) reaches MuJoCo as an analytic box
  rather than a convex mesh: box contacts are exact and steady, where a robot dropped on a
  120 m lawn hull fell over while it stood on the 30 m path hull laid over it. Open surfaces — single-sided floors and walls, rooms modelled
  from the inside — become 5 cm slabs behind their visible side, unless a shell is
  faceted into more than 48 pieces, which keeps its hull. Neighbouring shapes then merge
  while the merge fills less than a liter: pieces of one object with each other, and
  thin slabs across objects, so tiled floors become a few slabs while doorways, chair
  legs and the space under tables stay apart, and a cluttered room no longer tries every
  prop against its neighbours. Measured on an agent's garage of 190 objects and 750k
  triangles, the import step fell from 963 s to 286 s: 246 s of CoACD's own budget, 24 s
  of merging (it was 635 s) and 9 s of surfaces. A decomposition sliver whose hull is no
  closed solid is dropped. Parts under 4 cm or over 200 m never collide.
- **Parts.** The scene is split by location into at most 40 static entities, each with
  up to 64 convex shapes and one render surface per material.
- **Spawn.** Empties named `workshop_spawn…` (up to four, in name order) are used as
  they are. Otherwise Workshop intersects every convex shape exactly with a grid of
  vertical lines, and reads sculpted ground's heights, to find floor with 0.9 m of
  headroom that rises no more than about 7°, prefers spots with room around
  them and two meters of open floor ahead (+X, where a spawned robot faces) near the
  middle of the scene, and confirms each spot with the same MuJoCo check that validation
  runs.

Validate and load the result like a generated variant. Imports also keep a packed copy
of the evaluated scene (`import/environment.blend`) for later photoreal renders.

### Baked lighting

With **Bake lighting** (on by default), Cycles also bakes the file's own lights, world
and bounce light into lightmaps, so the editor and robot cameras show the scene the way
Blender renders it. The bake runs on one mesh made of exactly the imported triangles,
so the atlas maps back onto them one to one; procedural materials keep their Object and
Generated texture coordinates through mesh attributes, and glass is left out so light
passes through windows. Lightmap UVs reuse each model's own UV layout where it can
carry a lightmap, and come from Blender's angle-based unwrap for the rest, all brought
to one texel density and packed as boxes. A model's layout is judged per material,
since each material's texture fills the unit square on its own. Faces that reach
outside the square (a tiled texture) or overlap other faces (Blender's exact test) are
unwrapped afresh, and when they are most of the layout, as in a mirrored model or a
plant whose every leaf reads one texture region, the whole layout is set aside; faces
starved of texels (degenerate UVs) stay and read their neighbours' texels, so they may
cover at most 2% of the layout; and the islands need at least four texels each at the
atlas's density. Coincident vertices are welded first, because glTF splits them at
every seam while Blender joins islands only through shared edges, and UVs that an edge
collapse pulled slightly apart are snapped together, so a lightened scan keeps its few
islands instead of one per triangle. Whatever has no usable layout of its own
(generated boxes and rooms, text, the odd mirrored model) is unwrapped afresh; when
that is tessellated finer than four texels per triangle it stays out of the atlas and
keeps live lighting under the editor's sun, with a note naming the models and counting
those that are live only in part. Angle-based islands of such models would otherwise
make Blender's packer shrink the whole layout below a texel, and the bake would write
nothing: that is what happened to every baked scene before 2026-11-08, which rendered
black in the editor while its Cycles photos looked fine. A layout that still collapses
fails the job, and the importer rejects an all-black atlas. The middle of the scene gets
an atlas sized for about 2 cm texels (up to 2048²); far-reaching grounds and backdrops
share a coarse one (about 10 cm, up to 1024²), so an 80 m ground does not crowd out the
house. Since the packer shrinks every island to fit, the atlas side then grows until the
islands keep at least 80% of the texels their surface asks for, up to those limits: a
floor baked at half its texel density shows its lighting as soft blotches in the editor.
Black texels, the gaps between islands and the floor under objects where no light
arrives, take the nearest lit texel's colour when the importer stores the atlas, so the
renderer's filtering has no darkness to blend into the visible surface beside them. After
the bake, any triangle whose texel holds no light, such as a trunk strip packed thinner
than a texel, is lit live rather than drawn black, and the bake's note counts them. The
atlases are saved through the file's own color management (for example AgX),
and `scene.json` records how many layouts were reused and the share of the texels each
atlas's islands asked for that the packer could give them.

Measured on the cafe of 2026-11-08 (216 objects, 1.0 M triangles): 222 of its 255
material layouts came in as their own islands, so the 2048² atlas holds 470k triangles
where the angle-based unwrap alone could hold the 11k of the architecture, and the
islands got 95% of the texel density they asked for. 26 models (420k triangles) stay
live-lit: the plants' leaves, pebbles and soil, whose every piece reads one texture
region, cakes whose islands are a texel each, and the chalk text; the overlapping or
tiled parts of 29 more (the bar chairs' woven seats, the mirrored half of the coffee
cart's props) do too. The bake took 106 s on the CPU, 16 s of it unwrapping.

![Editor view of the cafe with dense models live-lit, and with their own UV layouts in the lightmap](images/workshop-cafe-own-uv.jpg)

MuJoCo's two renderers light surfaces differently, so baked surfaces are calibrated per
renderer when the scene compiles (`render_look.baked_finish`), from the direction each
surface group faces:

- **Editor and previews (classic OpenGL)** add emission and the headlight in one pass
  and the sun in another. Baked surfaces split their brightness between them so lit
  pixels show the baked texel while a robot's live shadow still darkens them, by up to
  45%. Baked geometry and glass never cast live shadows, which would darken the baked
  shadows twice.
- **Robot cameras (mujoco_warp)** ignore emission and light intensities, so the material
  color divides out Warp's ambient and sun terms. Warp cannot leave static geometry out
  of its shadow rays, so in baked scenes the sun casts no live shadows there.

Measured on the Courtyard Atelier: the bake takes 43 s on the GPU (128 samples) or 83 s
on four CPU threads (32 samples, 312 CPU-seconds), and the editor's view and a Go2's
camera agree with each other and with the Cycles render's look.

![Baked versus live lighting in the editor](images/workshop-baked-lighting.jpg)

Limits: files up to 8 GiB; every part within 64 m of the origin; 256 materials and 128
images. A heavier scene than physics reads is lightened, not refused ([Heavy
scenes](#heavy-scenes)). External images that are not packed show as colors (in Blender, **File →
External Data → Pack Resources** first). Doors and other moving parts stay where the
file has them, so open a door in Blender before importing to walk through it. An import
has 90 minutes in total, of which Blender has an hour, 7200 CPU-seconds and up to 16 GiB
of memory (half the machine's at most).

### Heavy scenes

Imports and generated scenes are fitted to two budgets before anything is read, rather
than refused (`blender_scene.fit`). The editor's display scene and the photos draw at
most 10 million triangles; past that, the heaviest objects are lightened for good. (The
editor's view takes about 1.3 ms a frame per million triangles in sight on an RTX 3060
laptop at 1280×720 with shadows: 13 ms at 10 million, 25 ms at 20 million.) Then
physics, its render files, the robots' cameras and the lighting bake read at most 3
million; past that, the heaviest objects are lightened again, keeping the meshes from
the first step for the photos and the display (as `use_model` keeps a model's whole
mesh). Both steps share one rule (`mesh_pieces.shares`): every object keeps up to one
common number of triangles, so light objects stay whole and the heaviest give way
first, none below a fiftieth of its triangles or a dozen per copy. Lightening thins
scattered pieces such as leaves into fewer, larger ones and edge-collapses solid
surfaces; objects with modifiers have them applied first, copies keep sharing one
lighter mesh, and curves, text and objects whose modifiers instance others are drawn as
they are. A scene that still does not fit fails naming its heaviest objects. A test
scene of 4.8 million triangles imports in 86 s: physics reads 2.9 million, with a
subdivided rock and a pair of linked copies lightened and ten thousand leaf cards left
whole, while the editor draws all 4.8 million. Infinigen's forest clearing (29 million
triangles, 85% of them in two trees) prompted it.

Measured on the Courtyard Atelier house (1,400 objects, 501k triangles after bevels,
22 materials): 39 s in total — Blender 19 s including 18 swatch bakes, surfaces and
collision shapes 17 s (307 colliding objects become 278 convex shapes), spawn search
0.4 s, previews 2 s. The saved project holds 6.4 MB of portable geometry plus 69 MB of
render files; a Go2 stands on its hall floor. See
[the measured verification](blender-verification.json).

![Go2 in the imported Courtyard Atelier house](images/workshop-imported-house.png)

## Photos

**Render Photo…** in the viewport header renders what the viewport shows, as it is now,
with Cycles in the same sandbox: robots and every other entity at their current poses
(exported from the editor's own MuJoCo model), seen through the viewport's camera. An
imported scene renders from its packed `environment.blend`, with its original materials,
lights and world; other scenes get a sun matching the editor's and one of Blender's
bundled CC0 skies (Poly Haven). Photos never change the scene or physics. The dialog
shows a 1280-pixel preview at 64 samples per pixel, offers **Render final quality**
(1920 pixels, 256 samples) and saves PNG files; each render keeps its inputs and
`photo.png` under the project's `.workshop/photos/`.

Cycles renders on the CPU by default. To use an NVIDIA GPU, set
`WORKSHOP_BLENDER_GPU=1` in `.env`: Workshop then binds `/dev/nvidiactl`,
`/dev/nvidia-uvm` and `/dev/nvidia0` into the sandbox for photo renders only (CUDA and
OptiX libraries come from the read-only `/usr`). This exposes the graphics driver to
the sandboxed Blender, which is why it is off unless you choose it. Measured on an
RTX 3060 Laptop: the imported house at 1280 × 720 renders in 15 s on the GPU and 54 s
on four CPU threads.

![Cycles photo of a Go2 in the imported house](images/workshop-photo.jpg)

## The live Blender scene

Every look used to cost a whole generation: Blender started, the agent's full script ran,
the scene was exported and decomposed and three Cycles photos rendered in separate Blender
processes, about five minutes per round. Realism comes from many small corrections, so
that loop capped quality. A live session keeps one sandboxed Blender running for the run
instead (`backend/workshop/external/session.py`, runner `blender_session.py`), with the
same isolation as generation: Bubblewrap with no network, read-only helpers, models and
textures, 8 GiB of memory, no GPU (the agent's code runs there), and four CPU-hours.

- `edit_blender_scene(code)` runs Blender Python against the scene in memory, in one
  namespace prepared exactly as generation prepares authoring code (an empty scene,
  `bpy`, `seed`, and `random` seeded with it). It returns what the code printed, its
  error with the edit's own frames, and the scene: object counts, triangles before
  modifiers, bounds, placed models, spawn points, lights and sky. Edits that place no
  new model return in well under a second; a 66k-triangle boulder takes about 1.5 s.
- `look_at_blender_scene(views, cameras, quality)` renders Cycles views with the scene's
  own lights and sky and a Go2 standing at the first spawn for scale: the photos' robot,
  corner and wide cameras, or up to four cameras the agent places. Quick quality is
  640 × 360 at 16 samples with denoising, about 2-3 s per view on a small scene; Cycles
  keeps its data between looks. A look restores every setting it changes and removes
  what it adds, and the Go2 lives in its own collection with prefixed names, so the scene
  an edit sees is never altered by looking.
- `build_blender_scene(description, draft, look)` replays the edits in order as authoring
  code (an edit that raised in the session raises at the same point in the replay and is
  passed over) and builds it through ordinary generation, with every check, report,
  photo and limit `generate_environment` has. The session stays open for more edits.

Every edit is kept on the host. When Blender crashes, an edit runs past 10 minutes or the
session idles for 30 minutes, the process stops and the next call starts a fresh Blender
and replays the edits first, so only the edit that broke it is lost. The live scene
belongs to the agent that built it: an outside agent that goes quiet and comes back
keeps it, while a different agent or the built-in agent's next run starts empty.

## The editor's sky

The editor used to draw every generated scene under a blue gradient, so an outdoor scene
looked like a tile floating in a studio even when its Cycles photos showed a forest. At
the end of each seed's export, Blender now renders the world alone (every object hidden)
as six 512 × 512 cube faces with Cycles and the photos' AgX view transform, so the
editor's sky is the world that lit the scene, rotation and strength included, whether a
Poly Haven sky or any authored world shader. The host checks the faces, mirrors each
left to right (MuJoCo shows skybox faces mirrored from inside; measured with a marked
test cube) and stores them as MuJoCo's 2048 × 1536 cube cross `.U..LFRB.D..` on the
scene's `source_environment.sky`, a checked texture copied into the project on load
like any other. The editor's fog takes the sky's eye-level color and starts far beyond
the scene, since fog is drawn over the skybox too. The sky is a render-only texture: it
is not part of the 8 million texel budget, physics or robot cameras.

## The editor's display scene

Since 2026-11-09 the editor draws a loaded environment with three.js from a display
scene the export writes beside the physics files (`blender_display.py`, run right after
the lighting bake; drafts skip it, since they are never loaded). It is the authored
scene as Blender's glTF exporter writes it, so every texture keeps the resolution it was
authored at and copies keep sharing their meshes; none of the editor's old budgets
(8 million texels, one 2048² atlas holding colour and light together, 64 parts of 32
surfaces) applies to it, since they exist for MuJoCo's renderer and the robot cameras.

Three things glTF cannot say directly are converted on the way out. `use_material`
projects textures by world position, which glTF has no form for, so those surfaces get
real UVs at the same tile size, each face read on the axis and with the mirroring that
Cycles' box projection picks from its object-space normal (floors read (y, x), so planks
run as in the photos), and their height maps become normal maps of the same relief, one
per height image and tile for every material that shares them (a castle's 140 wall
pieces with a 2048² map each ran its bake out of memory); the
tint becomes the glTF base colour factor, while slow brightness drifts stay Cycles-only.
With baked lighting a second Cycles bake on the
same lightmap meshes and UVs stores the light alone (the diffuse pass without the
surface colour), denoised with Open Image Denoise (Apache-2.0, bundled with Blender and
run through its compositor's Denoise node, since Cycles leaves bakes noisy and 128
samples showed as speckle on every lightmapped surface), as linear half-float EXR, with
the suns' own direct light (a third, sun-only bake with the sky dark) in its alpha, so
the editor multiplies light by full-resolution textures instead of showing one blurred
atlas; objects wholly in the lightmap give way to the lightmap meshes, wholly live ones are exported as they are, and
the live triangles of objects in between are gathered into one mesh. `display.json`
keeps the sky's strength and turn, area lights, the exposure and which mesh carries
which lightmap; the sky itself is the world's environment image.

Cycles caches the tiles of an image wider than its tile in Blender's temp folder, so the
sandbox's `/tmp` (and `HOME`) is a scratch folder inside the job's own folder on disk,
capped at 16 GiB apart from the job's outputs and removed when Blender exits. It was a
256 MiB tmpfs until a 4096² light bake filled it, failed a tile with only a line in the
log, and then cut short every image the glTF exporter re-encodes through a temporary
file. Bakes use tiles of at most 2048 (`blender_common.BAKE_TILE`) whatever tile size
the scene was authored with, since as one tile a 4096² bake holds its 26 floats of passes
per texel at full size (1.7 GB); photos, at most 3840 wide, render as one tile. The display bake is also checked against the
physics bake of the same atlas; one left dark over nine tenths of the texels the physics
bake lit is dropped with a note, and its surfaces are lit live in the editor (metal and
glass have no diffuse light of their own, so a sound bake of a castle's armour and
windows is 17% dark).

The host treats the display files as untrusted: one GLB holding its own data, no file
or network references, known extensions only, every embedded image a PNG or JPEG that
runs to its end marker; EXR and HDR headers checked; and the
sidecar rebuilt from validated fields with every file named by its content hash. A
refused display file leaves a note and the editor draws the render files instead.
Physics, validation, training and robot cameras never read it.

## Contracts and ownership

| Tool | Result |
|---|---|
| `list_external_tools` | Registered provider IDs, setup availability and adapter descriptions. |
| `list_materials` | Pinned CC0 texture IDs, names, real tile sizes, mean colors and tags, with Poly Haven attribution. |
| `browse_assets` | The catalog's sections with their counts, every source filed under Poly Haven's, or one section's assets from every source with ids, real sizes, polycounts, source and license. |
| `search_assets` | Models, textures or skies from every source matching a query, or each of several queries: IDs, names, sections, tags, real sizes, polygon counts, source and license. |
| `fetch_asset` | Downloads and verifies up to 24 assets into the cache; returns how authoring code uses each, and lists any that failed. |
| `preview_environment` | For image-capable models: a ready variant's Cycles photos (robot, corner, cutaway) or editor previews, sent as images on the next call. |
| `critique_environment` | For image-capable models: a blind critic's score, missing items, problems and fixes for a ready variant, judged from its photos against the request. |
| `generate_environment` | Managed job UUID, variants with their layout reports, hashes and library versions. Drafts skip the bake. Waits off the GUI thread; Stop cancels its owned job. |
| `edit_blender_scene` | Runs code in the live Blender scene; returns its output, its error and the scene's counts, triangles, bounds, placed models, movable objects, spawns, lights and sky. |
| `look_at_blender_scene` | For image-capable models: quick Cycles views of the live scene, sent as images on the next call. |
| `build_blender_scene` | The live scene's edits replayed and built as a managed job, exactly as `generate_environment` builds authoring code. |
| `environment_status`, `list_environments` | Actual job status, variant inventory and validation evidence. |
| `cancel_environment` | Terminates and reaps the generation process, retaining partial artifacts. |
| `validate_environment` | Headless MuJoCo spawn-volume, drop/contact and settling probes. |
| `load_environment` | Same-owner scene transaction, using job UUID, seed and current scene version. |

`GenerateEnvironment` accepts a description, `authoring_code` (up to 400,000
characters, room for a live session's replayed edits), distinct `train_seeds`/`evaluation_seeds`, optional `spawn_points`, a CoACD
collision tolerance and a `look` (`baked`, the default, or `materials` for quick live-lit
drafts). Blender runs the code once per seed on an empty scene with `bpy`, `seed` and
seeded `random`, in meters and Z-up; each seed's scene is then read exactly like an
imported file (see [Importing scenes](#importing-scenes)): any number of objects,
evaluated modifiers and instances, materials, lights, `workshop_collision`,
`workshop_ground` and `workshop_mass` tags and `workshop_spawn` empties. Animation and
Blender's own physics are not imported; tagged objects move in Workshop's physics.

The durable `EnvironmentService` owns a background worker separately from the
agent turn, Qt and the interactive physics clock. `ProviderRegistry` resolves
fixed adapters; agents cannot supply executable names, shell commands or output
paths. Add another provider by implementing its SDK adapter, validated request
and result contracts, lifecycle and actual verification. A registered description
alone does not create a working tool.

Blender authorship runs inside Bubblewrap with an empty environment, no network,
no host home, read-only runtime files and one writable job directory. The host
processor never executes the author's code. Subprocess groups and Bubblewrap's
parent lifetime stop descendants on cancellation/closure. A generation job has 90
minutes in total: Blender has 45 minutes and 5400 CPU-seconds to author, export and bake
every seed, its photos 15 minutes, and collision shapes and previews the rest. A forest of
about 120 downloaded models on flat ground spent 3 minutes authoring and 11 baking (10 of
them laying out lightmap UVs). Imports have 90 minutes, an hour of them in Blender with 7200
CPU-seconds and up to 16 GiB of memory, as generation has. Jobs also have data-memory/file limits and monitored export/log budgets. Generation never gets the GPU: the opt-in GPU access
covers photos and imports only, so model-written code never reaches the driver. The sandbox's `/tmp` is a scratch folder in the job's folder, capped at 16 GiB and removed when Blender exits. These are
local resource guards, not a distributed job scheduler.

Collision shapes follow how each part is modelled (see Importing scenes): convex
hulls for nearly convex parts, `CoACD` decompositions of concave solids, thin
slabs behind open surfaces, merged across neighbours while that fills less than a
liter, and heightfields for sculpted ground (see [Sculpted ground](#sculpted-ground)). Visual triangles and convex collision shapes are separate. MuJoCo collides
against a mesh's convex hull, so one collider for a concave room would fill its empty
space. Workshop keeps decomposed colliders
under the terrain body for shared editor/training contact sensing. The visual
mesh has no contact; opaque collision meshes stay in hidden group 5, included by terrain rays and
excluded from viewport and RGB-D rendering.

The physical validator compiles those same colliders in its own bounded CPU
probe world. At every spawn it checks a 0.7 × 0.36 × 0.36 m root clearance volume,
then drops a 0.4 × 0.24 × 0.1 m box, a robot's footprint, and measures stable support
after 2.5 simulated seconds.
This verifies floor/support and approximate spawn clearance; it does not certify
all robot limbs, reachable routes, planning or learned skills. Generated worlds
have no invisible fallback ground plane. An absent floor fails validation.

Loading requires successful physical validation and unchanged managed geometry
checksums. It replaces props/terrain (movable objects start where they were built),
retains robots and cameras, moves retained
robots to validated spawn points and rebuilds/warmups the existing owner before
swapping. Failure retains the old world. Default later robot spawning uses those
spawn points. Save the project to preserve its portable mesh arrays; reopening
needs no Blender process to render or simulate an already saved scene.

## Reproducibility and held-out evaluation

Artifacts live under `<project>/.workshop/environments/<job UUID>/`: accepted
request, authoring source, logs, per-seed folders with the scene's packed
`environment.blend`, its description and lightmaps, portable `asset.json`, and
job/validation records. Source-code and geometry hashes, seeds, train/evaluation split
and library versions bind outputs to their generator. Symlinks, unexpected file paths,
altered manifests and oversized exports are rejected. A scene is lightened to 3 million
triangles for physics (see [Heavy scenes](#heavy-scenes)) and may have 256 materials,
within 64 m of the origin; it becomes at most 64 static parts with
up to 128 convex shapes and 32 render surfaces each, packed 128 to a part (a part that
would mix more materials is split further rather than failing). The scene keeps at most 4,608
collision shapes: past that, the smallest objects fall back to one shape each (the
variant's notes say how many) rather than failing after a bake. There are at most eight seeds per split and 4 GiB of raw
exports per job. Portable project JSON is capped at 32 MiB and written compactly, as is each
variant's asset file: an agent's garage of 230 objects needs 10-14 MiB of collision shapes,
which indented JSON would quadruple. A scene loading would refuse (over that size, or over
256 textures and 8 million texels) fails its build with the reason instead of becoming ready.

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
| Poly Haven API | On demand, 1K files / CC0-1.0 | Models (glTF), textures and HDR skies an agent searches for and downloads; MD5-checked, SHA-256 cached, credited in notes. |
| CoACD | 1.0.14 / MIT | Convex decomposition of concave solids; Python >=3.9, Linux ABI3 wheel works on the supported Python range. |
| SciPy | 1.16.2 / BSD-3-Clause | Qhull convex hulls and half-spaces for imported collision shapes and floor search; distance transforms for spawn room. |
| Rtree | 1.4.1 / MIT | Spatial index of neighbouring shapes while imported hulls merge. |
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
