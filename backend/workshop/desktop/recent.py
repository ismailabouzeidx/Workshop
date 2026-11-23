"""Recent-project preferences; these entries never own or delete project files."""

import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QSettings

if TYPE_CHECKING:
    from ..projects import Project


@dataclass(frozen=True)
class RecentProject:
    name: str
    file: str
    opened_at: str


class RecentProjects:
    def __init__(self, settings: QSettings | None = None):
        self.settings = settings if settings is not None else QSettings("Workshop", "Workshop")

    def entries(self) -> tuple[RecentProject, ...]:
        try:
            values = json.loads(self.settings.value("recent_projects", "[]"))
            if not isinstance(values, list):
                return ()
            entries = []
            for value in values:
                if set(value) != {"name", "file", "opened_at"}:
                    continue
                if all(isinstance(item, str) for item in value.values()):
                    entries.append(RecentProject(**value))
            return tuple(entries)
        except (ValueError, TypeError):
            return ()

    def opened(self, project: "Project", *, title=None) -> RecentProject:
        entries = self.entries()
        previous = next((item for item in entries if item.file == str(project.file)), None)
        entry = RecentProject(
            previous.name if previous else title or project.name,
            str(project.file),
            datetime.now().astimezone().isoformat(),
        )
        others = [item for item in entries if item.file != entry.file]
        self._store([entry, *others])
        return entry

    def remember_location(self, project: "Project") -> None:
        self.settings.setValue("project_location", str(project.file.parent.parent))

    def rename(self, file: str, title: str):
        self._store(
            [replace(item, name=title) if item.file == file else item for item in self.entries()]
        )

    def remove(self, file: str) -> None:
        self._store([item for item in self.entries() if item.file != file])

    def location(self, fallback: str) -> Path:
        return Path(self.settings.value("project_location", fallback))

    def _store(self, entries) -> None:
        self.settings.setValue("recent_projects", json.dumps([asdict(item) for item in entries]))
