"""Recent-project preferences; these entries never own or delete project files."""

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSettings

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
            for value in values[:12]:
                if set(value) != {"name", "file", "opened_at"}:
                    continue
                if all(isinstance(item, str) for item in value.values()):
                    entries.append(RecentProject(**value))
            return tuple(entries)
        except (ValueError, TypeError):
            return ()

    def opened(self, project: Project) -> None:
        entry = RecentProject(
            project.name, str(project.file), datetime.now().astimezone().isoformat()
        )
        others = [item for item in self.entries() if item.file != entry.file]
        self._store([entry, *others][:12])
        self.settings.setValue("project_location", str(project.file.parent.parent))

    def remove(self, file: str) -> None:
        self._store([item for item in self.entries() if item.file != file])

    def location(self, fallback: str) -> Path:
        return Path(self.settings.value("project_location", fallback))

    def _store(self, entries) -> None:
        self.settings.setValue("recent_projects", json.dumps([asdict(item) for item in entries]))
