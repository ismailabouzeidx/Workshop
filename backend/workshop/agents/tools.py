"""Inspectable environment contracts; schemas come from validated domain models."""

from dataclasses import dataclass

from pydantic import BaseModel

from ..actions import CancelAction, MoveJoints
from ..scene import Snapshot
from ..training.models import JobRequest, TrainingJob, TrainingRequest
from .models import SimulateRequest, ToolDiscovery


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
        request_model=None,
        description="Discover this bound robot's tools, limits and world identity. "
        "Takes no arguments: call with {}. Do not supply robot or entity_id.",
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
        title="Train a Go2 walking policy",
        request_model=TrainingRequest,
        result_model=TrainingJob,
        description="Start real mjlab / RSL-RL PPO training for the selected Go2 on flat ground. "
        "Defaults: 1500 iterations, 256 environments, seed 42. Returns a job ID immediately; "
        "automatically saves checkpoints and evaluates walking from rest.",
        rules=(
            "A headless process owns vectorized training; the editor stays paused.",
            "Uses Menagerie Go2 motors and mjlab joint-position actions and velocity rewards.",
            "Trains flat-ground velocity tracking, independently of editor obstacles.",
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
