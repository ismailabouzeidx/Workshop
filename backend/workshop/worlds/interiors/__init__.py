"""Activity-led indoor scenes shared by Workshop chat, MCP and the gallery generator."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .design import Design


class StageInterior(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    scene_version: int = Field(ge=0)
    setting: (
        Literal[
            "biscuit_dispatch", "cycle_service", "morning_bakery", "reading_room", "plant_nursery"
        ]
        | None
    ) = None
    design: Design | None = None
    seed: int = Field(default=0, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def choose(self):
        if (self.setting is None) == (self.design is None):
            raise ValueError("Choose an example setting or supply a custom interior design.")
        return self


def stage_interior(runtime, request):
    from ...projects import ProjectDocument
    from ..tools import assets_of, edit
    from .studies import build

    snap = runtime._observe()
    if snap.scene.version != request.scene_version:
        raise ValueError("The scene changed. Observe it before staging an interior.")
    if (
        any(e.shape != "plane" for e in snap.scene.entities)
        or snap.scene.source_environment
        or snap.scene.terrain.kind != "flat"
    ):
        raise ValueError("Stage a complete interior in an empty, flat project.")
    store = assets_of(runtime)
    if request.design:
        from .design import compose_design
        from .studio import Studio

        study = Studio(store, snap.scene, request.seed, runtime._cancel)
        scene = compose_design(study, request.design)
    else:
        scene, study = build(store, snap.scene, request.setting, request.seed, runtime._cancel)
    from ..check import check

    ProjectDocument.supported_scene(scene)
    findings = check(scene, seconds=1.5)
    if not findings["ok"]:
        raise ValueError(
            "Interior did not pass its settling check. " + " ".join(findings["problems"])
        )
    access = study.check_access(scene)
    if runtime._cancel.is_set():
        raise InterruptedError("Interior staging was cancelled.")
    original = {e.id for e in snap.scene.entities}
    added = tuple(e for e in scene.entities if e.id not in original)
    return {
        **edit(runtime, snap, request.scene_version, add=added, look=scene.look),
        "task": study.task,
        "views": study.views,
        "stations": study.stations,
        "access": access,
        **({"arm_setup": study.arm_setup} if study.arm_setup else {}),
        "settled_objects": findings["movable"],
    }
