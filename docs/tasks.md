# Workshop tasks

The links into `artifacts/` below open only on the machine that made those files: `artifacts/`
is git-ignored, so the projects, images and videos are not in the repository.

## Open directly to a new chat

- [x] Remove the startup project chooser. Launch Workshop into a fresh chat with the composer ready to type in, even while scene resources are loading.
- [x] Add the chat to the sidebar when the user sends the first message. Verify that typing a draft, closing an unused chat, and relaunching Workshop leave no empty entries, and that a submitted chat appears exactly once.
- [x] Measure cold launch time from starting Workshop to the first accepted keystroke. Compare the old and new flows on the same machine, including the time spent in the chooser.

## Make sidebar chats readable and manageable

- [x] Give each chat a distinct row with enough height for its title and actions. Test a full sidebar with long titles at narrow widths and increased text size. Rows should scroll, and clicking a title should open the intended chat.
- [x] Add **Rename** and **Delete** actions to each saved chat. Verify that a renamed title survives relaunch and that deleting a chat removes its transcript and sidebar entry while preserving its project, scenes, and other chats.
- [x] Delete the active chat and verify that Workshop opens another chat or a fresh composer. An unused composer should follow the same sidebar rule as a new chat at startup.

## Restyle Workshop to match T3 Code

- [x] Use T3 Code’s standard dark desktop appearance as the visual reference. Match the window, sidebar, and composer colors, text hierarchy, borders, spacing, and hover, selection, and keyboard-focus states. [T3 Code appearance reference](https://t3.codes/_astro/app-desktop.BHuzLVLF.webp)
- [x] Apply the theme across chat, scene controls, the inspector, model selection, and dialogs. Compare screenshots of an empty chat and a populated workspace against T3 Code at the same window size. Check that the active chat, focused input, and selected scene object are easy to identify.

## Choose an OpenRouter model from the live catalog

- [x] Add a searchable picker to the OpenRouter model field. Fetch the full catalog when the picker opens, outside the UI thread, and allow refresh. Request all output modalities and let users search by display name or exact model ID. [OpenRouter models API](https://openrouter.ai/docs/api/api-reference/models/get-models)
- [x] Show which models support text chat and tool calls. Keep the whole catalog browsable and explain any incompatibility with the current task in the picker.
- [x] Verify that the unfiltered picker contains every distinct ID in the API response. Select a compatible model, restart Workshop, and verify that the next chat request uses the saved ID. A failed refresh should leave the saved selection usable.

## Speed up project switching

- [x] Time sidebar switches between a small project and a detailed world in both directions. Record when the destination chat accepts input and when its scene is ready to use.
- [x] Reduce the measured delays and repeat the same switches. Verify that the destination shows its own conversation and world, that cancelling a switch preserves unsaved work, and that only one simulation owns the active scene.

## Select individual objects in the world inspector

- [x] Make each authored object selectable from the viewport and the inspector, including objects in generated worlds that currently appear as one item. Selecting an object in either place should highlight it and show its own name and properties.
- [x] Test with two identical chairs beside a table. Select each chair independently, then the table. Reopen the project and repeat to verify that object identities survive saving and loading.

## Verify scene generation and robot training through MCP

- [x] Generate three scenes through MCP. Try a primitive course with a floor, ramp, and blocks, a furnished room with a clear walking route, and a detailed workbench with a reachable object.
- [x] Inspect each scene in the Workshop viewport. For the detailed scenes, check scale, materials, lighting, and placement against the prompt. For all three, check spawn clearance and verify floor or tabletop support by stepping physics. Revise and recheck any scene that fails.
- [x] Train a quadruped on a walking task in both the primitive course and the furnished room. Train a manipulator on a reaching or lifting task at the workbench. Confirm in each evaluation replay that the robot interacts with the generated scene.
- [x] For each run, save the MCP prompt, scene image, robot and task, run ID, and measured evaluation result. Mark a pairing verified only when the policy meets its task criterion and the replay shows the intended motion.

## Verification on November 23, 2026

Workshop ran on Linux with a GeForce RTX 3060 Laptop GPU. The launch benchmark typed into a new process and automated the old project chooser. The updated launch figure is the median of five fresh processes. Filesystem and driver caches were available.

| Operation | Before | After |
| --- | ---: | ---: |
| Launch to first accepted keystroke | 5.56 s | 0.23 s |
| Small → furnished, destination accepts input | 1.14 s | 0.37 s |
| Small → furnished, scene ready | 6.31 s | 1.77 s |
| Furnished → small, destination accepts input | 0.39 s | 0.29 s |
| Furnished → small, scene ready | 0.65 s | 0.56 s |

The furnished test project contains 339,260 triangles. The original switching measurements used a single round trip. The updated measurements are medians of five round trips on the same machine with the native renderer and CPU simulation while a GPU training job ran. Scene-ready timing includes both render-model compilation and physics preparation.

The default regression suite passed 537 tests. The native desktop and physics suite passed 73 tests. A separate Blender round-trip checked both .blend and glTF object identities and a baked-lighting import.

The native checks exercised a narrow sidebar containing 26 chats with long titles at 17-point text, rename and delete through the row menu, save/cancel during switching, and restoring the destination transcript. The picker exposed all 742 distinct IDs returned in one live response. A separate test selected a tool-capable model, failed a refresh, reloaded preferences, and checked the ID passed to the OpenRouter adapter using a test credential.

Actual viewport clicks selected the two lounge chairs and the coffee table independently, both before and after reopening the project.

New Blender imports preserve authored names across packed render surfaces. For old worlds that discarded those names, Workshop identifies connected mesh parts and labels them by number. The legacy sitting room exposed 56 connected parts across its two saved batches. Touching pieces that share vertices can remain joined. Reimport the original scene to recover its authored names.

### MCP scenes and training

The three local examples live under [artifacts/chat-workspace-checks](../artifacts/chat-workspace-checks/). Each contains a portable project, its prompt, the MCP call log, a scene image and a native viewport capture. Training jobs store checkpoints, evaluations and replay videos under each project's `.workshop/training/` directory.

| Project | Robot and task | Evaluation |
| --- | --- | --- |
| [Course](../artifacts/chat-workspace-checks/Course/project.workshop) | Go2 walks a lane with a ramp and three blocks | Passed all walking criteria. 8/8 survived and averaged 10.24 m in 20 s. [Replay of run 50da315b-5916-45d2-b791-ae963fdf07ad](../artifacts/chat-workspace-checks/Course/.workshop/training/50da315b-5916-45d2-b791-ae963fdf07ad/evaluation.mp4) |
| [Lounge](../artifacts/chat-workspace-checks/Lounge/project.workshop) | Go2 walks past a seating area with two matching chairs | Passed all walking criteria. 8/8 survived and averaged 9.80 m in 20 s. [Replay of run e4d15940-5801-4bd8-854d-698f52fff8db](../artifacts/chat-workspace-checks/Lounge/.workshop/training/e4d15940-5801-4bd8-854d-698f52fff8db/evaluation.mp4). |
| [Bench](../artifacts/chat-workspace-checks/Bench/project.workshop) | Panda reaches a cube on a textured workbench | 8/8 within 5 cm, up from 0/8 before training. Mean final distance fell from 49.1 cm to 1.85 cm. [Replay of run 5591be19-bf74-49e8-8bd1-73c881169065](../artifacts/chat-workspace-checks/Bench/.workshop/training/5591be19-bf74-49e8-8bd1-73c881169065/evaluation.mp4) |

All three scenes passed `check_world` after stepping physics. The lounge needed a table moved and an overlapping notebook removed. The first 10-iteration PPO runs explored the full training and replay path. Both Go2 policies stayed upright and made less than 1 cm of forward progress. The initial Panda placement policy missed its target by 30 cm. The reaching run used its own criterion fixed before training, 400 PPO iterations, 512 environments and seed 42.

The two walking policies began with 1,500 PPO iterations and 256 environments. The first lounge policy stayed upright but turned toward a wall and finished 1.59 m behind the start. A further 650 iterations from its checkpoint rewarded holding the lane heading and moving along the world’s forward axis. The evaluation kept the original thresholds and seed. The final replay shows Go2 walking past both chairs, the coffee table and the bookshelf.

## Make generated scenes feel inhabited and usable

- [x] Plan around an activity and the route into it. Review the doorway view, the working height and the space a person or robot needs to move.
- [x] Give chat and MCP the same local placement frame, edge-to-edge spacing, resting faces, numbered shelves and worktop contact. Give the generator editable reference layouts for reading, shelving and radio repair.
- [x] Flag coffee-table arrangements with outward-facing seats, excessive reaching distance or tall objects in a seated sightline. Keep these observations available separately from physics failures.
- [x] Test the original lounge and build new rooms with the revised tools. The original flagged both chairs facing away and the vase standing 69 cm above the coffee table.

### Scene gallery

![The original lounge and three Workshop scenes built through MCP](images/workshop-scene-composition.jpg)

| Scene | What to inspect |
| --- | --- |
| [Window Library](<../artifacts/scene-gallery/Window Library/project.workshop>) | Two seats share a notebook and cup. A reading lamp sits beside a chair. Reference shelves and lending shelves have different stocking patterns. Returned books have their own table. |
| [Radio Room](<../artifacts/scene-gallery/Radio Room/project.workshop>) | Follow a receiver from the intake shelf to the technician's stool. The screwdriver and wrench lie flat. The vise bears on the bench while its handle hangs over the edge. |
| [Orchard Coffee](<../artifacts/scene-gallery/Orchard Coffee/project.workshop>) | A freestanding menu identifies the ordering point. The seating groups leave Go2 a route past the terrace. The café uses the general placement tools and a public-facing service counter. |

Each project contains editable geometry, three Workshop camera views, the MCP edits and its physics report. The café also includes its Go2 walking-task preflight.

### Reference-based scene generation

Attach a photo or sketch with **Reference…** beside the chat composer. With an image-capable model, the author sees that image before it places anything. The critic receives the same image alongside the simulated views. A headless MCP session can also start with `--reference image.jpg` and read it with `look(include_reference=true, views=[])`.

- [x] Build missing equipment at its working dimensions with `build_fixture`. Use `on` to seat it on a support and `repeat` to place individually editable copies. Give handled objects mass.
- [x] Show the critic the original catalog name when a scene label could disguise a substitution. Inspect the grouped suggestions in `check_world.catalog_choices` alongside the working view.
- [x] Inspect an activity at its own scale. Pass object IDs in a `focus` view to see the group from above and at working height.
- [x] Check the actual arm's reach to object-local grip and release points with `check_world.arm_reach`. Verify grasp, clearance and release in a physical rollout.

[Google's cookie-sorting demo](https://github.com/google-deepmind/robotics-antigravity-plugin#cookie-factory) provided the layout reference for this benchmark. The Workshop version uses the installed Franka Panda, a stationary belt, two open trays and five movable packets.

![Panda above the two open trays after transferring a biscuit from the belt](images/workshop-sorting-bench.jpg)

The gripper lifted the middle packet 12.9 cm. After release and withdrawal, the packet rested inside the shortbread tray, 4.4 mm from its center in plan. This was one scripted contact-driven rollout. [Open the project](<../artifacts/workcells/Biscuit Sorting Bench/project.workshop>) · [Watch the transfer](<../artifacts/workcells/Biscuit Sorting Bench/transfer.mp4>) · [Inspect the measured poses](<../artifacts/workcells/Biscuit Sorting Bench/transfer.json>)

In a separate run, Workshop chat received the sorting reference and an empty project. It built its own bench, installed a Panda, and placed five movable biscuit packets on the belt. The arm reached the requested pick point and both tray destinations within 1 cm in the kinematic check. The project passed the physics check. Chat reached its call limit while polishing the saved scene. Workshop now reserves the last call for the reply. [See the generated bench](<../artifacts/workcells/Photo to Sorting Bench/Generated bench.jpg>) · [Open the generated project](<../artifacts/workcells/Photo to Sorting Bench/project.workshop>)

### A pottery studio from a text prompt

The first pass put a mug on the wheel but placed nine wooden cutting boards on a rack as glaze samples and used a 34 cm floral vase as a brush pot. Two automatic revision attempts failed to correct the scene. The final studio was edited through MCP. The rack now sits beside the wheel and holds nine individually selectable ceramic samples with exposed clay and three glaze finishes. A small brush crock and graduated beaker sit on the bench within reach of the stool. The saved studio passed its physics check. [Open the revised studio](<../artifacts/workcells/Potters Glazing Studio/project.workshop>) · [Inspect the original chat output](<../artifacts/workcells/Pottery First Pass/project.workshop>)

![Original and revised studio in Workshop. The bench is shown above the detail of each drying rack.](images/workshop-glaze-comparison.jpg)

### Indoor collection for manipulation research

Run the following with Workshop's Python environment and a working native renderer. The generator uses authored briefs and fetches missing catalog assets. Its output directory holds portable projects, two camera views per room, the physics reports, timing measurements and an offline gallery.

```bash
PYTHONPATH=backend python scripts/generate_indoor_rooms.py artifacts/indoor-collection
```

Select one brief with `--room "Cycle Service Bay"` or a particular arrangement with `--layout Stockroom`. Each saved project has passed a 1.5-second settling check after reopening. The report lists each movable target and its receiving tray. Stock and furniture retain individual scene identities. The generated projects and downloaded assets live outside version control.

The indoor run produced 128 projects across 32 briefs, with 9,164 entities and 796 movable targets. Twenty-four work areas each have five arrangements. Eight more interiors have individually authored layouts. On the development machine with cached assets, the median was 3.59 seconds to build, save, reopen, check and render two views of a project. Individual times ranged from 2.89 to 8.88 seconds. The two earlier chat-authored scenes took 7m 38s and 7m 44s to first save, before review or corrections.

### Activity rooms and indoor stock distribution

- [x] Stage a wheel truing bench, morning pastry counter, reference library, propagation nursery and biscuit-packing room around the work someone performs there. Support custom station layouts through the same chat and MCP tool.
- [x] Seat editable models on their physical supports and measure a 65 cm route from the doorway to each designated working position before committing the scene.
- [x] Store an opening camera in the project. Inspect both the whole room and the working view in the native renderer.
- [x] Group shelf stock by lot and use its dimensions for spacing, depth and stack height. A stockroom has back stock, a record library has edge-on sleeves and an archive has stacked folios.
- [x] Compare the packing workcell against the published cookie sorter, then verify a stationary-belt Panda transfer to each carton in live physics. Google’s example uses a moving belt and labels its main view Blender Cycles. [Google DeepMind example](https://github.com/google-deepmind/robotics-antigravity-plugin#cookie-factory)

Generate a featured room with the installed Panda ID from `list_robots`, or load a custom drawing.
The project includes the authored views, physics checks and local generation timings.

```bash
PYTHONPATH=backend python scripts/generate_indoor_rooms.py artifacts/indoor-revision \
    --layout Activity --room "Biscuit Packing Room" --panda "$PANDA_ASSET_ID"
PYTHONPATH=backend python scripts/generate_indoor_rooms.py artifacts/indoor-revision \
    --design resources/interiors/shortwave-repair.json
```

An empty output directory produces fresh projects. Existing completed projects are
skipped. The offline gallery puts activity rooms first. Its working view shows the
operation at hand, and its reverse view shows how the surrounding room supports it.
The revised gallery contains 134 projects across 35 briefs, with 830 movable task props.
On the development laptop with cached assets, the median was 4.19 seconds to build,
reopen, check and render a project. The six activity rooms took 10.0–12.5 seconds each
for three 1280 × 832 views and the route check. Five more rooms passed under seed 7.
[Local revised gallery](../artifacts/indoor-revision/index.html)
