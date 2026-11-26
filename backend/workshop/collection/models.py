"""Operations shared by the editor, language agent and MCP clients."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

DatasetName = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")]
Task = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Format = Literal["coco", "lerobot"]


class CollectionCommand(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class StartRecording(CollectionCommand):
    dataset: DatasetName
    task: Task | None = None
    camera_id: str
    robot_id: str | None = Field(default=None, description="Position-controlled robot for VLA.")
    fps: Literal[1, 5, 10, 15, 20, 24, 30, 60] = 15
    scene_version: int = Field(ge=0)
    episode: int = Field(ge=0)

    @model_validator(mode="after")
    def demonstration_instruction(self):
        if self.robot_id and not self.task:
            raise ValueError("Enter a task instruction for the robot demonstration.")
        return self


class StopRecording(CollectionCommand):
    recording_id: UUID
    outcome: Literal["completed", "success", "failure", "discard"] = "completed"


class ExportDataset(CollectionCommand):
    dataset: DatasetName
    format: Format


class CollectionStatus(CollectionCommand):
    pass


class DatasetSummary(BaseModel):
    name: str
    episodes: int
    frames: int
    fps: int
    formats: list[Format]
    preview_path: str | None = None


class RecordingStatus(BaseModel):
    id: UUID
    dataset: str
    task: str | None
    camera_id: str
    robot_id: str | None
    fps: int
    frames: int
    preview_path: str | None = None


class ExportStatus(BaseModel):
    episodes: int = 0
    frames: int = 0
    dataset: str
    format: Format
    status: Literal["exporting", "ready", "failed"]
    path: str | None = None
    error: str | None = None


class CollectionReport(BaseModel):
    recording: RecordingStatus | None
    datasets: list[DatasetSummary]
    export: ExportStatus | None
    message: str
