"""Inspectable environment contracts; schemas come from validated domain models."""

from dataclasses import dataclass

from pydantic import BaseModel

from ..actions import CancelAction, MoveJoints
from ..cameras import CameraArtifact
from ..contracts import (
    AddCamera,
    AddObject,
    CreateEnvironment,
    RemoveCamera,
    RemoveObject,
    SpawnRobot,
    UpdateObject,
)
from ..scene import Snapshot
from ..training.models import JobRequest, TrainingJob, TrainingRequest
from .models import (
    CaptureRequest,
    DiscoverRequest,
    SelectRobotRequest,
    SimulateRequest,
    ToolDiscovery,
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
        "Use group='world', 'robots', 'cameras', or 'training' to load that tool group.",
        rules=(
            "The language policy initially receives only this tool.",
            "Discovery unlocks implemented tools advertised by the selected backend.",
            "The language movement adapter waits for physical completion and pauses physics.",
        ),
        result_model=ToolDiscovery,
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
)

TRAINING_CONTRACTS = (
    ToolContract(
        name="start_training",
        title="Train a locomotion policy",
        request_model=TrainingRequest,
        result_model=TrainingJob,
        description="Start mjlab / RSL-RL PPO for the selected Go2/Go1, task and environment. "
        "Defaults: 1500 iterations, 256 environments, seed 42. Returns a job ID immediately; "
        "automatically saves checkpoints and evaluates walking from rest.",
        rules=(
            "A headless process owns vectorized training; the editor stays paused.",
            "Uses preserved Menagerie actuators and mjlab joint-position actions/velocity rewards.",
            "Copies scene terrain and static obstacles unless environment is explicitly "
            "overridden.",
            "Other robots, movable props and cameras are excluded and listed in the job receipt.",
            "task='stairs' requires stairs terrain; unsupported algorithms and bad batch "
            "sizes fail validation.",
            "One job at a time. Repeated starts in the same agent run return the same job.",
            "Started or finished is not walking success. Read evaluation.passed and baseline.",
        ),
    ),
    ToolContract(
        name="training_status",
        title="Inspect training progress and evaluation",
        request_model=JobRequest,
        result_model=TrainingJob,
        description="Read a job by job_id: actual iteration, TensorBoard metrics, checkpoint "
        "and measured evaluation. Use a real UUID from start_training or list_training_runs; "
        "never guess one. Never infer walking success from training status alone.",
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
        "Create flat, stair or rough terrain with mjlab generators. Preserves scene "
        "entities and cameras.",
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
        "move_joints for a physical movement.",
        UpdateObject,
        SCENE_RULES,
    ),
    ToolContract(
        "remove_object",
        "Remove a scene object",
        "Remove an object or unselected robot and its attached cameras. Ground and the "
        "currently selected robot cannot be removed.",
        RemoveObject,
        SCENE_RULES,
    ),
)
ROBOT_CONTRACTS = (
    ToolContract(
        "list_robots",
        "Discover robot profiles",
        "List installed robots with source body names, joint limits, controllers and "
        "training support.",
        None,
        ("Read-only catalog; no assets are downloaded by an agent tool.",),
        None,
    ),
    ToolContract(
        "spawn_robot",
        "Spawn an installed robot",
        "Spawn an allowlisted Go2 or Go1 at an optional saved position. Selects the new "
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
        "depth NPY and calibration/scene/step metadata; returns artifact paths.",
        CaptureRequest,
        (
            "Requires a prepared, paused scene. No arbitrary paths; at most 128 captures "
            "per project.",
            "The text model receives metadata and artifact paths; this does not add "
            "vision to a text-only model.",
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
TRAINING_SETUP_CONTRACTS = (
    ToolContract(
        "list_training_tasks",
        "Discover training profiles",
        "List implemented robot/task/environment combinations and supported algorithms. "
        "Smoke-tested task support is distinct from learned-policy success.",
        None,
        ("Read-only. Use before selecting a new task; never invent task IDs or algorithms.",),
        None,
    ),
    ToolContract(
        "validate_training",
        "Inspect a training configuration",
        "Validate training arguments without starting a job. Returns selected robot, "
        "copied environment, excluded entities, rollout batch and optimizer mini-batches.",
        TrainingRequest,
        ("No GPU allocation or learning. minibatch_size must divide num_envs × rollout_steps.",),
        None,
    ),
)
TOOL_GROUPS = {
    "world": WORLD_CONTRACTS,
    "robots": ROBOT_CONTRACTS,
    "cameras": CAMERA_CONTRACTS,
    "training": (*TRAINING_CONTRACTS, *TRAINING_SETUP_CONTRACTS),
}
EXTENSION_CONTRACTS = (
    *WORLD_CONTRACTS,
    *ROBOT_CONTRACTS,
    *CAMERA_CONTRACTS,
    *TRAINING_SETUP_CONTRACTS,
)
ALL_TOOL_CONTRACTS = (
    *TOOL_CONTRACTS,
    *LANGUAGE_CONTRACTS,
    *TRAINING_CONTRACTS,
    *EXTENSION_CONTRACTS,
)
