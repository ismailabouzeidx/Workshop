"""Typed authoring input for scene briefs beyond the example workspaces."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...scene import LightDefinition, OpeningView, Vector3
from ..structures import Fixture, Opening
from ..tools import ID, ModelPlacement, PlacementFrame, SurfaceChoice

Point = tuple[float, float]
Dimension = Annotated[float, Field(ge=2, le=20)]
Finish = str | SurfaceChoice


class Drawing(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=ID)
    position: Vector3
    yaw: float = 0
    materials: dict[str, Finish]
    fixture: Fixture


class Station(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    activity: str = Field(min_length=1, max_length=100)
    frame: PlacementFrame = Field(default_factory=PlacementFrame)
    approach: Point = Field(description="Standing position in the station's local frame.")
    fixtures: tuple[Drawing, ...] = Field(default=(), max_length=12)
    models: tuple[ModelPlacement, ...] = Field(default=(), max_length=64)


class Design(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    task: str = Field(min_length=1, max_length=300)
    size: tuple[Dimension, Dimension]
    height: float = Field(default=3, ge=2, le=8)
    floor: Finish
    walls: Finish
    trim: Finish = "#5a6157"
    ceiling: Finish = "#e9e4d7"
    panel_height: float = Field(default=0, ge=0, le=2)
    openings: tuple[Opening, ...] = Field(min_length=1, max_length=16)
    entrance: Point = Field(description="Inside the door, with room to stand. World meters.")
    stations: tuple[Station, ...] = Field(min_length=1, max_length=12)
    sky: str = Field(default="quadrangle_sunny", pattern=ID)
    sun_direction: Vector3 = (0.72, -0.46, -0.5)
    lighting: tuple[LightDefinition, ...] = Field(default=(), max_length=12)
    views: tuple[OpeningView, ...] = Field(
        min_length=2, max_length=3, description="Room, close working view, optional reverse view."
    )

    @model_validator(mode="after")
    def validate_stations(self):
        if any(o.wall is None for o in self.openings) or not any(
            o.sill == 0 for o in self.openings
        ):
            raise ValueError("Provide a doorway and name a wall for every opening.")
        names = [s.activity for s in self.stations]
        if len(names) != len(set(names)):
            raise ValueError("Each station needs a distinct activity.")
        ids = ["ground", "room"]
        for s in self.stations:
            if not (s.fixtures or s.models):
                raise ValueError("Each activity needs physical furniture or props.")
            ids += [d.id for d in s.fixtures] + [item.id for item in s.models]
        if None in ids or len(set(ids)) != len(ids):
            raise ValueError("Give each fixture and model a unique ID.")
        if any(
            light.kind == "sun" or light.id in ("sun", "room_bounce") for light in self.lighting
        ):
            raise ValueError("Add local lamps in lighting and give the sun its own direction.")
        if self.sun_direction[2] >= 0:
            raise ValueError("The sun must shine downward.")
        if len({light.id for light in self.lighting}) != len(self.lighting):
            raise ValueError("Give local lamps distinct IDs.")
        return self


def compose_design(studio, design):
    """Custom rooms and the included examples share geometry, lighting and access checks."""
    d = design.model_dump()
    studio.task = design.task
    studio.shell(
        design.size,
        design.height,
        d["floor"],
        d["walls"],
        d["trim"],
        d["ceiling"],
        [(o.wall, o.offset, o.width, o.height, o.sill, o.panes) for o in design.openings],
        panel=design.panel_height,
    )
    studio.entrance = design.entrance
    for station in design.stations:
        studio.station(station.activity, station.frame.origin, station.frame.yaw)
        studio.approaches[station.activity] = station.frame.point(station.approach)
        for item in station.fixtures:
            studio.structure(
                item.id,
                "fixture",
                item.position,
                item.model_dump()["materials"],
                fixture=item.fixture.model_dump(),
                yaw=item.yaw,
            )
        studio.pending.extend(station.models)
        studio.stations[station.activity].extend(item.id for item in station.models)
    studio.lights.extend(design.lighting)
    for name, view in zip(("Room", "Work", "Aisle"), design.views):
        studio.camera(name, view.eye, view.target, view.fovy)
    return studio.finish(design.sky, design.sun_direction)
