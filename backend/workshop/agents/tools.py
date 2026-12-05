"""Inspectable environment contracts; schemas come from validated domain models."""

from dataclasses import dataclass

from pydantic import BaseModel

from ..actions import ArmPose, CancelAction, MoveJoints, PickPlace
from ..cameras import CameraArtifact
from ..collection.models import (
    CollectionReport,
    CollectionStatus,
    ExportDataset,
    StartRecording,
    StopRecording,
)
from ..contracts import (
    AddCamera,
    AddObject,
    CreateEnvironment,
    RemoveCamera,
    RemoveObject,
    SpawnRobot,
    UpdateObject,
)
from ..external.models import (
    BrowseAssets,
    BuildScene,
    EditScene,
    EnvironmentJob,
    EnvironmentRequest,
    EnvironmentValidation,
    FetchAsset,
    GenerateEnvironment,
    LoadEnvironmentRequest,
    SearchAssets,
    VariantRequest,
)
from ..robot_library import DownloadRobot, SearchRobots
from ..scene import Snapshot
from ..training.models import (
    JobRequest,
    Preflight,
    TaskQuery,
    TermQuery,
    TrainingJob,
    TrainingRequest,
)
from ..walking import WalkRequest
from ..worlds.furnishing import Furnish
from ..worlds.interiors import StageInterior
from ..worlds.tools import (
    AddHills,
    AddLights,
    AddStructure,
    ArrangeModel,
    BuildFixture,
    CheckRequest,
    CritiqueRequest,
    LookRequest,
    ObjectsRequest,
    PlaceModels,
    SetAtmosphere,
    SetSky,
    SetSurface,
)
from .memory import RecallRuns
from .models import (
    AskUser,
    CaptureRequest,
    DiscoverRequest,
    PlaybackRequest,
    SelectRobotRequest,
    SimulateRequest,
    ToolDiscovery,
    TrainingWait,
)


@dataclass(frozen=True)
class ToolContract:
    name: str
    title: str
    description: str
    request_model: type[BaseModel] | None
    rules: tuple[str, ...]
    result_model: type[BaseModel] | None = Snapshot

    def input_schema(self) -> dict:
        return (
            self.request_model.model_json_schema()
            if self.request_model
            else {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            }
        )

    def result_schema(self) -> dict:
        return self.result_model.model_json_schema() if self.result_model else {"type": "object"}


TOOL_CONTRACTS = (
    ToolContract(
        name="observe",
        title="Read environment state",
        request_model=None,
        description="Read the latest immutable snapshot. Takes no arguments: call with {}.",
        rules=(
            "No arguments. Returns scene/episode identity, clock, entities and action state.",
            "Positions use meters and Z-up; quaternions use wxyz; joints use radians and rad/s.",
            "Check ready and error. Before preparation, poses describe the saved starting state.",
            "World contacts are a total count, not a classification of individual foot contacts.",
        ),
    ),
    ToolContract(
        name="move_joints",
        title="Execute named joint targets",
        request_model=MoveJoints,
        description="Submit absolute joint targets through the shared executor and backend "
        "controller. Motor limits remain enforced during physical execution.",
        rules=(
            "Requires a prepared robot with named position control and a current scene/episode.",
            "Targets must have unique names and remain within the robot's source joint limits.",
            "Unspecified joints retain their held targets. One movement is active per environment.",
            "Timeout must exceed minimum_duration. Times follow physics; pause freezes them.",
            "Result acknowledges acceptance with an action ID. Observe until terminal.",
            "Success requires measured position tolerance and joint speed at most 0.1 rad/s.",
            "This is a joint goal. Learning uses separate training tools.",
        ),
    ),
    ToolContract(
        name="cancel_action",
        title="Cancel an active movement",
        request_model=CancelAction,
        description="Cancel a movement by action ID and hold its last reference target.",
        rules=(
            "Use the exact active action ID returned by move_joints or observe.",
            "Hold the last reference with zero target velocity. Saved poses are not restored.",
            "Harness runs cancel their own action ID. Physics pause is a separate control.",
        ),
    ),
)

# Harness utilities, distinct from capabilities implemented by a robot backend.
LANGUAGE_CONTRACTS = (
    ToolContract(
        name="discover_tools",
        title="Discover this robot's tools",
        request_model=DiscoverRequest,
        description="Discover implemented tools and world identity. {} loads core tools. "
        "Use group='objects', 'world', 'robots', 'cameras', 'datasets', 'training' or "
        "'assets'. core: observe, simulate, move_joints and cancel_action for the selected "
        "robot, and training jobs. objects: add a box or ball, move, list or remove objects, "
        "and simulate. world: terrain, "
        "objects, catalog models, structures, surfaces, lights, sky, looks and checks. "
        "robots: list, spawn and "
        "select robots. cameras: RGB-D cameras. datasets: record and export LeRobot or COCO. "
        "training: tasks and configuration checks. "
        "assets: the asset catalog, and environments authored in Blender.",
        rules=(
            "Recording prompts begin with the datasets group available.",
            "Discovery unlocks implemented tools advertised by the selected backend.",
            "The language movement adapter waits for physical completion and pauses physics.",
        ),
        result_model=ToolDiscovery,
    ),
    ToolContract(
        name="ask_user",
        title="Ask the person",
        request_model=AskUser,
        description="Ask the person one short question when the task leaves out something "
        "only they can decide (where, which, how many, how big) and the scene does not "
        "answer it, e.g. 'add a camera' without saying where. Offer up to four concrete "
        "options. Waits for the answer, which the person may also type themselves.",
        rules=(
            "Ask only when the choice changes the result and cannot be read from the scene.",
            "Choose small details yourself and list them as assumptions in the final answer.",
            "At most two questions per task. If no answer comes, continue with stated assumptions.",
        ),
        result_model=None,
    ),
    ToolContract(
        name="simulate",
        title="Observe after a bounded physics interval",
        request_model=SimulateRequest,
        description="Run the existing simulation for 0.1–5 seconds, pause, and return real state.",
        rules=(
            "Used for settling or observing dynamics. Seconds follow the simulation clock.",
            "The harness coordinates Play/Pause through the existing owner.",
            "Requires discovery and a prepared, current episode with no active movement.",
        ),
    ),
    ToolContract(
        name="set_playback",
        title="Play or pause the shared simulation",
        request_model=PlaybackRequest,
        description="Set playing=true to Play or playing=false to Pause, like the desktop "
        "controls. Returns the shared scene's current status. Use simulate for a timed interval.",
        rules=("Finish or cancel a joint movement before starting playback.",),
    ),
    ToolContract(
        name="recall_runs",
        title="Recall earlier runs in this project",
        request_model=RecallRuns,
        description="Find what earlier runs in this project measured, newest first: each "
        "run's request, status, movements with their measured results, acceptance verdict "
        "and cost. Use it when the person refers to an earlier run ('last time', 'again', "
        "'the joint that stopped short').",
        rules=(
            "Read-only. Returns measured results only; earlier answers are not stored here.",
            "Earlier results describe the world then: observe it now before acting.",
        ),
        result_model=None,
    ),
)

TRAINING_CONTRACTS = (
    ToolContract(
        name="start_training",
        title="Train a policy for a task",
        request_model=TrainingRequest,
        result_model=TrainingJob,
        description="Start mjlab / RSL-RL PPO for the selected robot on a built-in task or a "
        "custom task spec. Defaults to the selected robot's baseline, 1500 iterations, "
        "256 environments and seed 42. Returns a "
        "job ID immediately; saves checkpoints and evaluates the task's own measures from rest. "
        "On the CPU a job is limited to 20 iterations and 64 environments: a check of the "
        "loop that learns no policy.",
        rules=(
            "A headless process owns vectorized training; the editor stays paused.",
            "Uses preserved Menagerie actuators and the task's mjlab terms and expressions.",
            "Copies scene terrain and static obstacles unless environment is explicitly "
            "overridden.",
            "Bind saved movable props by ID in spec.scene_objects. The job receipt lists "
            "other robots, unbound movable props and cameras as excluded.",
            "Each task trains only in the worlds it declares; task='stairs' requires stairs "
            "terrain. Unsupported algorithms and bad batch sizes fail validation.",
            "Randomize only what the user asked for: terrain patches and *_range settings in "
            "environment, world_variants for a generated world, events in a custom spec. The "
            "job's variety lists all of it.",
            "Run preflight_training on a custom spec and fix its problems first.",
            "One job at a time: starting again while it trains returns it. Once it has "
            "finished, the next attempt may start, within the request's training budget.",
            "Started or finished is not success. Read evaluation.passed, checks and baseline.",
        ),
    ),
    ToolContract(
        name="wait_for_training",
        title="Wait for training and read its report",
        request_model=TrainingWait,
        result_model=None,
        description="Wait until a job finishes, or for `minutes`, then return its report: each "
        "requirement as measured and as the policy measured at the start, how failed test "
        "episodes ended and which terminations ended them, and learning curves (total and "
        "per-term reward, episode length, the share of episodes each termination ended, "
        "curriculum levels, metrics) at five points. Waiting does not count against the "
        "run's time; it ends early if the training budget runs out or the person stops.",
        rules=(
            "Only jobs for the selected robot and project world can be waited on.",
            "When the budget runs out mid-job, the job is cancelled; report what was learned.",
        ),
    ),
    ToolContract(
        name="training_report",
        title="Read a training job's report",
        request_model=JobRequest,
        result_model=None,
        description="A job's report now, as wait_for_training returns it: progress and learning "
        "curves while it trains, and its evaluation once finished. Use it for earlier attempts.",
        rules=("Only jobs for the selected robot and project world can be read.",),
    ),
    ToolContract(
        name="training_status",
        title="Inspect training progress and evaluation",
        request_model=JobRequest,
        result_model=TrainingJob,
        description="Read a job by job_id: actual iteration, TensorBoard metrics, checkpoint "
        "and measured evaluation. Use a real UUID from start_training or list_training_runs; "
        "never guess one. Never infer task success from training status alone.",
        rules=("Only jobs for the selected robot and project world can be inspected.",),
    ),
    ToolContract(
        name="list_training_runs",
        title="Find this robot's training runs",
        request_model=None,
        result_model=None,
        description="List this robot's saved training jobs: actual UUIDs, status and evaluation. "
        "Call this first to inspect an existing run. Takes exactly {}. "
        "observe cannot find job IDs.",
        rules=("Read-only. Existing project runs survive closing and reopening the application.",),
    ),
    ToolContract(
        name="cancel_training",
        title="Stop a training job",
        request_model=JobRequest,
        result_model=TrainingJob,
        description="Cancel this robot's training job by job_id; retain logs and checkpoints.",
        rules=("Cancellation stops the training process; it does not reset the editor's world.",),
    ),
)

SCENE_RULES = (
    "Requires the current scene_version, a paused world and no active movement.",
    "Transactionally rebuilds the same owner; success resets all entities to saved poses.",
    "The run adopts only its own successful edit's version and episode. Failed edits "
    "preserve the world.",
)
WORLD_CONTRACTS = (
    ToolContract(
        "create_environment",
        "Configure terrain",
        "Replace the ground with flat, stair or rough terrain from mjlab generators. "
        "Use only when the user asks for terrain; it does not build structures. "
        "Preserves scene entities and cameras.",
        CreateEnvironment,
        SCENE_RULES,
    ),
    ToolContract(
        "add_object",
        "Add a physical object",
        "Add a box or sphere. mass=0 makes a static obstacle; positive mass makes a "
        "movable object. Sizes are full dimensions (sphere radius is size[0]).",
        AddObject,
        SCENE_RULES,
    ),
    ToolContract(
        "update_object",
        "Edit an object's saved pose",
        "Reposition an object or robot while editing. This resets physics; use "
        "move_joints for a physical movement. A group's id moves all its copies; one copy "
        "(group#n) moves alone, turning about z only.",
        UpdateObject,
        SCENE_RULES,
    ),
    ToolContract(
        "remove_object",
        "Remove a scene object",
        "Remove an object or unselected robot and its attached cameras. Ground and the "
        "currently selected robot cannot be removed. A group's id removes all its copies; "
        "one copy (group#n) goes alone and the others keep their numbers.",
        RemoveObject,
        SCENE_RULES,
    ),
    ToolContract(
        "place_model",
        "Place catalog models",
        "Place up to 32 real models fetched with fetch_asset, each at its real size with its "
        "own PBR materials, colliding as convex pieces of its own shape (a bowl holds what is "
        "put in it, a shelf has room on it). [x, y] stands a model on whatever is under that "
        "point (floor, table); [x, y, z] sets its base height; on=<id> stands it on that "
        "entity at the first fitting height. level='top' selects its worktop; an integer selects "
        "a shelf from the bottom. rest_on turns a prop onto its side or back before yaw. "
        "An optional frame moves and turns the whole arrangement. At yaw 0 a model faces -y. "
        "Static unless movable, which gives it a "
        "mass from its size and matter (or mass= kilograms) so it falls and can be pushed. "
        "A model over 250,000 triangles (a realistic tree holds millions) is simplified to "
        "that, or to triangles=; its leaves and twigs then draw without colliding. A model "
        "set (fetch_asset lists its members: 8 flowers, 3 firs, 6 rocks in one file) places "
        "one with member=.",
        PlaceModels,
        SCENE_RULES
        + (
            "Each model converts once (seconds to a minute for big ones) and is cached; the "
            "receipt lists every placed id, size, mass and number of collision shapes.",
        ),
    ),
    ToolContract(
        "stage_interior",
        "Stage a furnished indoor workspace",
        "Build a complete editable cycle service bay, bakery counter, reading room, plant nursery "
        "or biscuit packing line in an empty flat scene. For other briefs supply a custom design "
        "with a room, named activity stations, models on actual supports, approaches and cameras. "
        "Checks a 65 cm access route and physically settles the scene before accepting. Includes "
        "task props, lighting and authored camera views. Returns each station's object IDs.",
        StageInterior,
        SCENE_RULES,
    ),
    ToolContract(
        "furnish",
        "Furnish an activity area",
        "Place an editable, scaled furniture group in a local frame, front facing -y. "
        "reading_pair seats two at a shared notebook and cup with a reading lamp (4 x 2 m). "
        "reference_bookcase stocks a 1.38 x 0.59 m case on several levels. "
        "radio_repair stages a receiver, vise, flat tools, notes and stool (2.5 x 1.9 m). "
        "Reserve an approach at the front. The receipt lists the individual editable objects. "
        "When a model is missing the tool lists all asset IDs to fetch before retrying.",
        Furnish,
        SCENE_RULES,
    ),
    ToolContract(
        "arrange_model",
        "Arrange many copies of a model",
        "Place many copies of one fetched model in one call, as groups whose copies are "
        "each an object (group#n) with their own segmentation value: a row from start to end "
        "(an avenue, benches along a wall), a ring around a point or an object (chairs round "
        "a table, around=<id>), a grid, a natural scatter in a circle, a rectangle or on an "
        "object's top (flowers in a bed, books on a table: within=<id>), or rows along both "
        "edges of a path (along=<id>). Copies stand on whatever is under them, keep clear of "
        "other objects' shapes below 2 m, of robots' starts and of each other (spacing, "
        "from the model's size if unset). A model set's members are spread over the copies "
        "for variety. Facing: random, center, outward, along or fixed. Copies keep at most "
        "four collision shapes; models under 40 cm (flowers, grass) are ground cover that "
        "robots walk through.",
        ArrangeModel,
        SCENE_RULES
        + (
            "One call makes up to 8 groups (one per member) and 2,000 copies; the answer "
            "gives each group's copies and why points were skipped. Copies of one model share "
            "its memory, so a world holds many more of them than of distinct models.",
        ),
    ),
    ToolContract(
        "build_fixture",
        "Draw custom equipment and props",
        "Draw the actual item the user needs when no catalog mesh fits. Required: label and "
        "pieces, e.g. pieces=[{center:[0,0,0.005],size:[0.1,0.08,0.01],surface:'clay'}]. "
        "A tube with wall thickness has a physical opening. Give handled items a mass. "
        "Use on to rest an item on a named support. repeat=[{id,position,yaw}] shares the drawing "
        "across separate items. replace_existing redraws the named mesh entities at the given "
        "poses. Each item keeps its own ID and collision geometry.",
        BuildFixture,
        SCENE_RULES,
    ),
    ToolContract(
        "add_structure",
        "Build architecture",
        "Build a structure from its dimensions. For task props and equipment use build_fixture. "
        "A sign uses width, height, thickness "
        "and sign={title, lines, standing}, facing -y. For rooms, window openings support "
        "panes, and panel_height fits the paneling around doors. Surfaces take a fetched "
        "texture id or paint. Structure kinds include floor, wall (with "
        "openings), room (inner size, height, doorways and windows per wall +x/-x/+y/-y, "
        "optional ceiling), platform, stairs (steps, rise, run, width, landing; climbing "
        "+x), ramp (length, width, rise, landing; climbing +x), spiral_ramp and "
        "spiral_stairs (outer radius, width, turns, total rise, segments or steps per turn, "
        "an outer rail and a central column; starting at +x and winding counterclockwise), "
        "column, plaza (paving 4 cm up, round by radius or rect by size, optional curb) and "
        "bed (planting soil raised rise= inside an edging; plants arranged within it stand on "
        "the soil). Everything collides as convex solids; a floor's top is 1 cm above the "
        "ground.",
        AddStructure,
        SCENE_RULES,
    ),
    ToolContract(
        "set_surface",
        "Change a surface",
        "Cover the ground, a structure (one part or all) or a box with a fetched texture or "
        "a paint '#rrggbb'. The surface's matter (wood, stone, fabric, metal, ground...) sets "
        "its friction; it is read from the texture's name unless given.",
        SetSurface,
        SCENE_RULES,
    ),
    ToolContract(
        "add_light",
        "Light the world",
        "Add or replace lights by id, or remove some: 'sun' (directional, intensity in lux: "
        "100000 clear noon, 20000 overcast, 500 dusk), 'spot' and 'point' lamps (intensity "
        "in lumens: a bulb 800, a work light 5000, a stadium flood 50000), with color, a "
        "spot's cutoff angle, a bulb radius for soft shadows and shadows on or off.",
        AddLights,
        SCENE_RULES + ("Lights change only what views, videos and pictures show.",),
    ),
    ToolContract(
        "set_sky",
        "Set the sky",
        "Light the world with a fetched HDRI sky (search_assets for hdris, then fetch_asset): "
        "it fills every shadow as an image light, shows as the background, and its sun "
        "becomes a directional 'sun' light at sun_lux. null removes the sky.",
        SetSky,
        SCENE_RULES,
    ),
    ToolContract(
        "set_atmosphere",
        "Set exposure, fog and bloom",
        "The camera and the air: exposure compensation in stops (lights are calibrated so 0 "
        "suits daylight and lit rooms), fog density, color and start distance, bloom around "
        "bright highlights, and a lens vignette.",
        SetAtmosphere,
        SCENE_RULES,
    ),
    ToolContract(
        "look",
        "Look at the world",
        "Draw views of the scene with the same renderer and settings the person's view uses: "
        "robot (its eye, looking ahead), close (a three-quarter view of it), corner (a "
        "person's eye from a corner), overview (from above, ceilings cut away), camera:<id>, "
        "or fit the actual geometry of named objects with {name, focus:[ids], azimuth, elevation}. "
        "Read an attached image first with include_reference=true and views=[]. "
        "You can also specify "
        "{name, eye, target, fovy}. The frames come back as images; judge them against the "
        "request.",
        LookRequest,
        ("Read-only; takes a few seconds.",),
        None,
    ),
    ToolContract(
        "critique",
        "Ask a critic about the world",
        "A blind critic scores the views 1-10 against the request and lists what is missing, "
        "what looks wrong and concrete fixes; accept at 8 or more.",
        CritiqueRequest,
        ("Read-only. Uses Workshop's own model when it has one; otherwise judge yourself.",),
        None,
    ),
    ToolContract(
        "check_world",
        "Check the world's physics",
        "Settle the static parts and movable objects for a few seconds on the CPU and report "
        "what overlaps at the start, what fell or slid, static models floating or sunk, robot "
        "starts that are blocked or not level, and the texture and triangle budgets. Composition "
        "notes measure chair facing, table reach and obstructions to seated sightlines. For an "
        "arm, pass arm_reach={robot, targets:[{object, offset}]} to fit the real gripper to "
        "pick and drop points under the source joint limits. Offsets are in each object's frame.",
        CheckRequest,
        ("Read-only; changes nothing in the scene.",),
        None,
    ),
    ToolContract(
        "add_hills",
        "Add hills around the world",
        "Rolling hills beyond a flat middle, one exact heightfield covered in the ground's "
        "texture (or another): outdoors the ground then meets the sky at a horizon of hills "
        "instead of a straight seam. Trees and rocks placed on them stand on their slopes. "
        "The same id again replaces them.",
        AddHills,
        ("Requires the current scene_version, a paused world and no active movement.",),
        None,
    ),
    ToolContract(
        "list_objects",
        "List every object and its data",
        "Every object in the world: its id, label (what it is, as camera segmentation names "
        "it) and name, the catalog asset or structure it came from, its pose now, size, "
        "mass, whether it moves, what it is made of, friction and collision shapes; also "
        "saved as a JSON file in the project, every copy of every group included. The "
        "answer gives each group in one line; group= lists its copies (group#n), paged by "
        "offset and limit.",
        ObjectsRequest,
        ("Read-only; changes nothing in the scene.",),
        None,
    ),
)
# A simple object edit (add a box or a ball, move or remove an object, then let the robot
# settle) needs only these. Loaded for it, the world group bound all 19 world tools to every
# later call, about 17,000 tokens at 4 characters a token, and its discovery answer listed
# them again: the next call read about 51,000 tokens against 6,000 before (F13). The world
# group keeps them too, so building a scene never has to switch groups to refine it.
OBJECT_CONTRACTS = tuple(
    c
    for c in WORLD_CONTRACTS
    if c.name in ("add_object", "update_object", "remove_object", "list_objects")
)
ROBOT_CONTRACTS = (
    ToolContract(
        "walk_go2",
        "Steer the selected Go2 with its default walking policy",
        "Run the bundled flat-ground policy in the live scene while the recorder samples. "
        "Use motion={kind:'waypoint',x:...,y:...,speed_m_s:0.5} for an unobstructed world XY "
        "target; leave clearance from walls. Or use kind='velocity' with forward_m_s, left_m_s, "
        "yaw_rad_s (positive turns left) and seconds. Pauses and reports the measured pose.",
        WalkRequest,
        ("Go2 only. Start paused. Use successive waypoints for a clear route around furniture.",),
        None,
    ),
    ToolContract(
        "plan_arm_motion",
        "Plan a gripper pose",
        "Solve pose IK with a world quaternion or downward yaw and check a joint path. "
        "Return the ordered joint angles without moving. Offsets are local to the named object.",
        ArmPose,
        ("Read-only. The reported motion describes the observed starting step.",),
        None,
    ),
    ToolContract(
        "pick_place",
        "Pick and place an object",
        "Use the selected fixed-base gripper to physically pick a movable item and release it on a "
        "named receiver. Give local grasp and release offsets in meters and downward yaw in "
        "degrees. Returns the measured lift, joint states and placement outcome.",
        PickPlace,
        ("Starts paused. The owner executes collision-checked joint paths and pauses.",),
        None,
    ),
    ToolContract(
        "list_robots",
        "Discover robot profiles",
        "List installed robots with source body names, joint limits, controllers and "
        "training support.",
        None,
        ("Read-only installed catalog; use search_robots to find downloadable descriptions.",),
        None,
    ),
    ToolContract(
        "search_robots",
        "Find downloadable robots",
        "Search the pinned MuJoCo Menagerie catalog by robot, maker or type. Returns "
        "description IDs, licenses and installation status without downloading assets.",
        SearchRobots,
        ("Metadata only; compatibility is checked after the person chooses a download.",),
        None,
    ),
    ToolContract(
        "download_robot",
        "Choose and download a robot",
        "Offer one to three search_robots description IDs. Workshop asks the person to "
        "select one, then robot_descriptions downloads it and MuJoCo checks compatibility. "
        "No download starts without that answer.",
        DownloadRobot,
        (
            "The first download caches a large pinned Menagerie snapshot. Cancel/Stop leaves "
            "the scene unchanged.",
            "Only compatible floating-base position-actuated robots are installed. "
            "Installation adds no trained or balance policy; spawn is a separate scene edit.",
        ),
        None,
    ),
    ToolContract(
        "spawn_robot",
        "Spawn an installed robot",
        "Spawn a bundled or verified downloaded robot at an optional saved root position. "
        "Selects the new "
        "robot for subsequent tools.",
        SpawnRobot,
        SCENE_RULES,
    ),
    ToolContract(
        "select_robot",
        "Bind this run to another robot",
        "Select an existing robot by its observed entity_id; subsequent movement/training"
        " uses that robot.",
        SelectRobotRequest,
        ("Changes client selection only; physics and the scene remain unchanged.",),
    ),
)
CAMERA_CONTRACTS = (
    ToolContract(
        "add_camera",
        "Add a calibrated RGB-D camera",
        "Add a world camera or attach one to an installed robot body. "
        "Positions/quaternions are local to the parent; camera views along local -Z, +Y "
        "is up. Sensor uses mjlab/MJWarp.",
        AddCamera,
        SCENE_RULES,
    ),
    ToolContract(
        "list_cameras",
        "Inspect scene cameras",
        "List camera IDs, parent frames, resolution, field of view and enabled depth output.",
        None,
        ("Read-only sensor definitions; the editor orbit camera is separate.",),
        None,
    ),
    ToolContract(
        "capture_camera",
        "Capture a physical RGB-D observation",
        "Capture a scene camera without advancing physics. Saves RGB PNG, metric float32 "
        "depth NPY, a 16-bit segmentation PNG of which scene object each pixel shows (with "
        "every object's id and label), and calibration/scene/step metadata. With segmentation "
        "enabled, metadata.visible contains a pixel bbox [x, y, width, height] for each visible "
        "object and bbox_preview_path points to the annotated sensor image.",
        CaptureRequest,
        (
            "Requires a prepared, paused scene. No arbitrary paths; at most 128 captures "
            "per project.",
            "Image-capable models also see the RGB image on their next call; text-only "
            "models receive metadata and artifact paths.",
        ),
        CameraArtifact,
    ),
    ToolContract(
        "remove_camera",
        "Remove a camera sensor",
        "Remove a configured camera by its actual ID.",
        RemoveCamera,
        SCENE_RULES,
    ),
)
DATASET_CONTRACTS = (
    ToolContract(
        "start_recording",
        "Record a dataset episode",
        "Record from a calibrated scene camera. Supply a position-controlled robot_id for "
        "a LeRobot demonstration, or omit it for vision. Reuse the name to append episodes.",
        StartRecording,
        (
            "Use the current scene_version and episode. Play, simulate or move the "
            "robot to collect frames. Vision also captures the starting view.",
        ),
        CollectionReport,
    ),
    ToolContract(
        "stop_recording",
        "Finish the current episode",
        "Save the identified episode with its outcome, or discard this take. Returns frame counts.",
        StopRecording,
        ("Use the recording_id returned as recording.id. Finish before scene edits or resets.",),
        CollectionReport,
    ),
    ToolContract(
        "dataset_status",
        "Inspect project datasets",
        "List datasets, export formats, live recording and latest export status/path.",
        CollectionStatus,
        (),
        CollectionReport,
    ),
    ToolContract(
        "export_dataset",
        "Export saved episodes",
        "Export the saved episodes to a local LeRobotDataset v3.0 or COCO instance dataset. "
        "Use dataset_status to get completion and the output path.",
        ExportDataset,
        (
            "Each export is a new directory. COCO needs a segmentation camera. "
            "LeRobot needs recorded joint actions and a task instruction.",
        ),
        CollectionReport,
    ),
)
TRAINING_SETUP_CONTRACTS = (
    ToolContract(
        "list_training_tasks",
        "Discover training tasks",
        "List the built-in tasks with the robots and worlds each suits and what passing "
        "requires, trainable robots, algorithms, and how to write a custom task spec.",
        None,
        ("Read-only. Use before selecting a new task; never invent task IDs or algorithms.",),
        None,
    ),
    ToolContract(
        "describe_training_task",
        "Read a built-in task spec",
        "Return one built-in task's complete spec: control, sensors, commands, observations, "
        "rewards, terminations, events and evaluation, with the exact names a custom spec "
        "that extends it can change.",
        TaskQuery,
        ("Read-only.",),
        None,
    ),
    ToolContract(
        "list_training_terms",
        "Find mjlab task terms",
        "Search mjlab's reward, observation, termination, event, metric and curriculum "
        "functions by kind and words; returns their parameters and descriptions, and the "
        "expression language for anything no term covers.",
        TermQuery,
        ("Read-only. Use only returned term names and parameters.",),
        None,
    ),
    ToolContract(
        "validate_training",
        "Inspect a training configuration",
        "Validate training arguments and the task spec without starting a job. Returns the "
        "task, selected robot, copied environment, excluded entities, rollout batch and "
        "optimizer mini-batches.",
        TrainingRequest,
        (
            "No GPU allocation or learning. minibatch_size must divide num_envs × rollout_steps.",
            "Checks term names, parameters and expressions; preflight_training runs them.",
        ),
        None,
    ),
    ToolContract(
        "preflight_training",
        "Try a task on a few real environments",
        "Build the task on four environments for one simulated second, holding the robot's "
        "default pose, and report every term's range and any problem: values that are not "
        "finite, terminations that end every episode at rest. Takes about 20 seconds.",
        TrainingRequest,
        ("Uses the GPU briefly in its own process; trains and saves nothing.",),
        Preflight,
    ),
)
TOOL_GROUPS = {
    "world": WORLD_CONTRACTS,
    # A subset of world: these tools are in both groups.
    "objects": OBJECT_CONTRACTS,
    "robots": ROBOT_CONTRACTS,
    "cameras": CAMERA_CONTRACTS,
    "datasets": DATASET_CONTRACTS,
    "training": (*TRAINING_CONTRACTS, *TRAINING_SETUP_CONTRACTS),
}
EXTENSION_CONTRACTS = (
    *WORLD_CONTRACTS,
    *ROBOT_CONTRACTS,
    *CAMERA_CONTRACTS,
    *DATASET_CONTRACTS,
    *TRAINING_SETUP_CONTRACTS,
)
ALL_TOOL_CONTRACTS = (
    *TOOL_CONTRACTS,
    *LANGUAGE_CONTRACTS,
    *TRAINING_CONTRACTS,
    *EXTENSION_CONTRACTS,
)

# External jobs belong to the harness; physics imports still use its scene command boundary.


ASSET_CONTRACTS = (
    ToolContract(
        "list_external_tools",
        "Inspect external providers",
        "List registered external tool providers and their actual setup availability.",
        None,
        ("Read-only; never exposes executable paths or shell access.",),
        None,
    ),
    ToolContract(
        "generate_environment",
        "Author an environment in Blender",
        "Create a new environment in Blender with Python. authoring_code runs once per seed "
        "on an empty scene in isolated background Blender, with bpy, seed and seeded random "
        "available. Workshop then reads the scene the way Blender renders it, like an "
        "imported .blend: modifiers (bevel, array, boolean, mirror) and instances are "
        "evaluated and objects hidden from renders are skipped. Build complete places in "
        "meters, Z-up: a floor or ground, walls with real openings for doorways (separate "
        "wall pieces or booleans), furniture and props, any number of objects. Everything "
        "collides: closed parts become convex hulls, concave ones are decomposed and open "
        "surfaces become thin slabs; set obj['workshop_collision'] = False on pure "
        "decoration. Everything is static unless it has a mass: obj['workshop_mass'] = "
        "kilograms (or mass= in box, use_model and place_copy) makes an object and its "
        "children one body that falls and that robots push, with its own convex shapes; use "
        "it for crates, balls, chairs and logs, at most 16. Doors stay as placed, so leave "
        "doorways open for robots. Add lights: a "
        "SUN for daylight (bpy.data.lights.new(name, 'SUN'), energy 3-5, tilted), optionally "
        "AREA or POINT lights indoors and a world color; with look='baked' Cycles bakes them "
        "and their bounce light into the surfaces. Materials belong to obj.data: Principled "
        "Base Color as a constant, procedural nodes or an image, metallic and roughness, "
        "Transmission for glass, Emission for lamps; or `from workshop_blender import "
        "use_material` and use_material(obj, id, scale=None, tint=(r,g,b), variation=0) for "
        "a CC0 photo texture from list_materials, box-projected every scale meters "
        "(variation=0.3 breaks a large ground's repeats). Put an Empty named "
        "workshop_spawn where a robot starts (about 0.55 m above the floor, open floor along "
        "+X), pass spawn_points, or omit both to let Workshop find open floor. Place real "
        "models fetched with fetch_asset via use_model(id, location, rotation, on=object) "
        "and light with use_sky(id) instead of modelling props from boxes; room(size, height, "
        "openings=[...], floor_material=..., wall_material=...) builds a rectangular room with "
        "doorways and windows; terrain(size, relief, feature, roughness, flat=[(x, y, r)], "
        "material=...) sculpts hills that collide exactly as a heightfield (so does any large "
        "sculpted ground), and ground_at(x, y, on=ground) reads their height; on=ground "
        "stands a model on the slope there. Never call Workshop tools inside Blender; no host "
        "files, "
        "network or packages. Use seed and random to vary layouts between seeds. Waits for "
        "generation; returns the job with each variant's layout report (floating, sunk, "
        "overlapping and stray objects, heaviest assets) and whatever the code printed "
        "(measure with bounds_of and print). Validate before loading.",
        GenerateEnvironment,
        (
            "Up to eight jobs per run: drafts (draft=true) to check and revise, failed jobs "
            "corrected, and the accepted scene generated once more baked. No implicit retry. "
            "Stop terminates the owned job.",
            "Identical train/evaluation geometry is rejected. "
            "Seed labels alone do not create unseen worlds.",
            "A draft takes about a minute; a baked seed takes minutes (a "
            "forest of 120 models about 15), and Blender has 45 minutes for all seeds "
            "together, so give a large baked scene few evaluation seeds. The editor draws "
            "the scene's own PBR materials (colour, normal and roughness maps) at full "
            "resolution with its baked light; robot cameras see a simpler baked colour. No "
            "animation or Blender physics: only objects tagged workshop_mass move, in "
            "Workshop's own physics, and they keep live lighting while the rest is baked. "
            "Models denser than 200,000 triangles are lightened for physics and robot "
            "cameras (solid surfaces collapsed, scattered leaves thinned; triangles= sets "
            "the budget); the editor draws them whole.",
        ),
        EnvironmentJob,
    ),
    ToolContract(
        "edit_blender_scene",
        "Edit the live Blender scene",
        "Run Blender Python in a live scene that stays open for the whole run: each edit "
        "sees everything the earlier edits built, so make the scene in small steps (the "
        "ground or architecture, lights and a sky, then models in groups), measure with "
        "bounds_of and print, and fix what you see. The same environment as authoring_code: "
        "bpy, seed, random, the workshop_blender helpers (room, box, bounds_of, "
        "use_material, use_model, model_parts, place_copy, use_sky, terrain, ground_at, "
        "rest_on, movable) and "
        "models fetched with "
        "fetch_asset; no host "
        "files, network or packages. Returns what the edit printed, its error if it raised "
        "(what it did up to that point stays), and the scene now: objects, triangles, "
        "bounds, placed models, movable objects, spawn points, lights and sky.",
        EditScene,
        (
            "Every edit is kept in order and replayed by build_blender_scene, so never depend "
            "on time, files or anything outside the scene; an edit that raised replays and "
            "raises at the same point.",
            "Blender restarts by itself after a crash, an edit over 10 minutes or 30 idle "
            "minutes, replaying the edits.",
            "Triangles count as in generate_environment: models are lightened to their "
            "triangles= budget when placed, and a scene above 3,000,000 is lightened further, "
            "heaviest objects first, for physics and the robots' cameras.",
        ),
        None,
    ),
    ToolContract(
        "build_blender_scene",
        "Build the live scene",
        "Build the live scene as an environment job, as generate_environment builds "
        "authoring code: the session's edits replay in a fresh Blender for each seed, then "
        "collision shapes and the lighting bake follow. draft=true returns the "
        "layout report in about a minute; build the accepted scene with "
        "draft=false and look='baked', validate_environment each seed, then "
        "load_environment. The live scene stays open, so keep editing and build again.",
        BuildScene,
        (
            "Builds count against the eight generation jobs and six revisions of a run. "
            "Stop terminates the job.",
            "Seeds other than the session's own replay the same edits, so only what they "
            "place with random differs.",
        ),
        EnvironmentJob,
    ),
    ToolContract(
        "list_materials",
        "Browse the texture library",
        "List photographic CC0 textures that authoring code can apply with "
        "use_material: id, name, real tile size in meters, mean color and tags.",
        None,
        ("Read-only. Textures by Poly Haven (polyhaven.com), CC0.",),
        None,
    ),
    ToolContract(
        "browse_assets",
        "Browse the asset catalog by section",
        "Page through the whole asset catalog by section: every source search_assets "
        "searches (NVIDIA SimReady, Poly Haven, Amazon Berkeley Objects, Google's scans, "
        "Objaverse, and ambientCG among textures) is filed under one set of sections. An empty "
        "category lists the sections of models, textures or skies with their asset counts "
        "(Furniture/Seating, Furniture/Tables, Lighting/Ceiling, Nature/Trees, Tools & "
        "Equipment/Hand Tools, Bathroom & Cleaning, textures' Wood or Stone, skies' Interiors "
        "or Pure Skies); with one, every asset filed there with its id, real size in meters, "
        "polycount, source, license and `variants`, the sources taking turns so each page "
        "shows what each holds. Browse the sections a scene needs before writing its "
        "shopping list, so nothing the catalog offers is missed.",
        BrowseAssets,
        (
            "Read-only; Poly Haven's catalog is cached for a week, the other sources' "
            "indexes are local (scripts/fetch_catalogs.py builds them).",
            "Any license is fine unless the person asks otherwise: then pass licenses.",
        ),
        None,
    ),
    ToolContract(
        "search_assets",
        "Search real 3D assets",
        "Use source='simready' to find NVIDIA OpenUSD models. Also searches Poly Haven's CC0 "
        "library (500+ real 3D models "
        "of furniture, tools, plants, rocks and props, 800+ textures, 900+ HDRI skies) and "
        "Amazon Berkeley Objects (7,900+ artist-made furniture and home products with PBR "
        "materials: sofas, beds, desks, office chairs, lamps, shelving, rugs, kitchenware; "
        "CC BY 4.0), Google Scanned Objects (1,000+ scanned household items: mugs, teapots, "
        "shoes, toys, boxes, for shelves and tables; CC BY 4.0) and Objaverse (50,000 "
        "curated objects of every kind, from microscopes and vending machines to hospital "
        "beds and traffic cones; each under its Sketchfab author's license), plus ambientCG's "
        "2,000+ CC0 materials (wood floors, tiles, plaster, fabric, metal) beside Poly "
        "Haven's textures. Returns ids, "
        "names, sections, tags, real sizes in meters (width, depth, height), polycounts, each "
        "asset's source and license, `variants` (the same product in other colours) and "
        "`goes_on` (floor, object, wall or ceiling: where it belongs; stand an 'object' one "
        "on a table or shelf with use_model's on=). `queries` searches a whole shopping list "
        "in one call. Prefer real models over boxes for every object that is not "
        "architecture; prefer matching NVIDIA SimReady models, then Poly Haven, Amazon Berkeley "
        "Objects and the scans, whose quality is even, over Objaverse's uploads.",
        SearchAssets,
        (
            "Read-only; Poly Haven's catalog is cached for a week, the other sources' "
            "indexes are local (scripts/fetch_catalogs.py builds them).",
            "Any license is fine unless the person asks otherwise: then pass licenses, "
            "e.g. ['CC0'] for assets with no conditions.",
            "Keep the scene's total triangles in mind: polycount adds up.",
        ),
        None,
    ),
    ToolContract(
        "fetch_asset",
        "Download a 3D asset",
        "Prepare NVIDIA SimReady OpenUSD packages or download other catalog assets "
        "(up to 24 per call) into "
        "Workshop's local cache from their own source, checked against its checksums, and "
        "return for each "
        "the world tool call that uses it: place_model for a model, set_surface or "
        "add_structure's surfaces for a texture, set_sky for a sky (and, under 'blender', the "
        "line Blender authoring code would use). Fetch every asset before using it.",
        FetchAsset,
        (
            "At most 64 assets per run; cached assets return immediately. Assets that "
            "cannot be fetched are listed under failed, with the reason; choose another.",
            "Each result names its license; Workshop credits every asset a scene uses, "
            "with its author and license, in the scene's notes.",
        ),
        None,
    ),
    ToolContract(
        "environment_status",
        "Inspect generation",
        "Read a managed environment job by its returned UUID.",
        EnvironmentRequest,
        ("Job records and authoring source survive project reopening.",),
        EnvironmentJob,
    ),
    ToolContract(
        "list_environments",
        "Find generated environments",
        "List this project's generated jobs, variants, hashes and validation.",
        None,
        ("Read-only. Use returned IDs and seeds; never invent them.",),
        None,
    ),
    ToolContract(
        "cancel_environment",
        "Stop generation",
        "Stop a managed generation job and retain partial artifacts.",
        EnvironmentRequest,
        ("Cancels external authoring, without changing the editor world.",),
        EnvironmentJob,
    ),
    ToolContract(
        "validate_environment",
        "Validate physical geometry",
        "Compile a generated variant in a headless MuJoCo probe world. "
        "Checks clear spawn volume, physical floor support and settling at each spawn.",
        VariantRequest,
        ("Does not step the editor or certify a complete locomotion task.",),
        EnvironmentValidation,
    ),
    ToolContract(
        "load_environment",
        "Load a generated variant",
        "Load a physically validated variant through the shared scene owner. "
        "Replaces props/terrain, preserves robots/cameras, "
        "and places robots at validated spawn points.",
        LoadEnvironmentRequest,
        SCENE_RULES,
    ),
)
TOOL_GROUPS["assets"] = ASSET_CONTRACTS
ALL_TOOL_CONTRACTS = (*ALL_TOOL_CONTRACTS, *ASSET_CONTRACTS)
