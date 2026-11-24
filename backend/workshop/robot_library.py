"""Menagerie discovery and immutable local installs, backed by robot_descriptions."""

import hashlib
import importlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SearchRobots(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    query: str = Field(
        default="", max_length=120, description="Robot, maker or type, e.g. humanoid."
    )
    offset: int = Field(default=0, ge=0, le=1000)
    limit: int = Field(default=12, ge=1, le=20)


class DownloadRobot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    candidates: tuple[str, ...] = Field(
        min_length=1,
        max_length=3,
        description="One to three description IDs returned by search_robots. The person chooses.",
    )

    @field_validator("candidates")
    @classmethod
    def unique(cls, values):
        if len(set(values)) != len(values):
            raise ValueError("Offer each robot once.")
        for value in values:
            description(value)
        return values


class InstalledRobot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    asset_id: str = Field(pattern=r"^menagerie_[a-z0-9_]+_[a-f0-9]{12}$", max_length=100)
    description_id: str
    name: str
    commit: str = Field(pattern=r"^[a-f0-9]{40}$")
    mjcf: str
    license: str | None
    files: dict[str, str] = Field(min_length=1, max_length=10000)


def library_root() -> Path:
    return (
        Path(os.getenv("WORKSHOP_ROBOT_CACHE", "~/.cache/workshop/robots")).expanduser().resolve()
    )


def descriptions():
    # Metadata only: never import robot modules here (their imports download assets).
    from robot_descriptions._descriptions import DESCRIPTIONS

    return {
        k: v for k, v in DESCRIPTIONS.items() if v.has_mjcf and v.repository == "mujoco_menagerie"
    }


def description(name):
    try:
        return descriptions()[name]
    except KeyError:
        raise ValueError("Choose a Menagerie description_id returned by search_robots.") from None


def revision():
    from robot_descriptions._repositories import REPOSITORIES

    return REPOSITORIES["mujoco_menagerie"].commit


def asset_id(name, commit=None):
    # Some upstream names contain '+', which is unsuitable for a scene identifier.
    slug = re.sub(r"[^a-z0-9_]", "_", name.removesuffix("_mj_description"))
    return f"menagerie_{slug}_{(commit or revision())[:12]}"


def manifests():
    return tuple(sorted((library_root() / "installed").glob("*/robot.json")))


def catalog_revision():
    return tuple((str(p), p.stat().st_mtime_ns) for p in manifests())


def read_install(path: Path):
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Robot manifest is too large.")
    record = InstalledRobot.model_validate_json(path.read_bytes())
    if record.asset_id != path.parent.name:
        raise ValueError("Robot manifest identity does not match its folder.")
    if record.asset_id != asset_id(record.description_id, record.commit):
        raise ValueError("Robot manifest identity does not match its source revision.")
    return record


def installed_source(identifier):
    if not isinstance(identifier, str) or not identifier.startswith("menagerie_"):
        raise ValueError(f"Unknown robot asset: {identifier}")
    # Validate before constructing a path; model names and paths never come from the model.
    if not re.fullmatch(r"menagerie_[a-z0-9_]+_[a-f0-9]{12}", identifier):
        raise ValueError(f"Unknown robot asset: {identifier}")
    folder = library_root() / "installed" / identifier
    try:
        record = read_install(folder / "robot.json")
        for relative, expected in record.files.items():
            path = (folder / relative).resolve()
            if not path.is_relative_to(folder) or not path.is_file():
                raise ValueError("Robot package contains a missing or invalid file.")
            stat = path.stat()
            _verify(str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, expected)
        entry = (folder / record.mjcf).resolve()
        if record.mjcf not in record.files or not entry.is_relative_to(folder):
            raise ValueError("Robot entry point is not in its verified package.")
        return record.name, entry
    except OSError as error:
        raise ValueError(
            f"Robot {identifier} is missing. Download it on this machine first."
        ) from error


@lru_cache(maxsize=16384)
def _verify(path, modified, changed, size, expected):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise ValueError("Downloaded robot files changed; restore the pinned robot package.")


@lru_cache(maxsize=1)
def _verified_support(commit):
    """Measured Workshop compatibility, tied to the Menagerie snapshot we tested."""
    path = Path(__file__).resolve().parents[2] / "resources/menagerie/compatibility.json"
    matrix = json.loads(path.read_text())
    if matrix["commit"] != commit:
        return {}
    return {
        name: (group["support"], group.get("reason", ""))
        for group in matrix["groups"]
        for name in group["descriptions"]
    }


def catalog_robots(query=""):
    """Search installed and upstream descriptions without fetching or compiling a model."""
    commit = revision()
    verified = _verified_support(commit)
    installed = {}
    for record in map(read_install, manifests()):
        if record.description_id not in installed or record.commit == commit:
            installed[record.description_id] = record.asset_id
    installed.update({"go1_mj_description": "unitree_go1", "go2_mj_description": "unitree_go2"})
    matches = []
    words = query.casefold().split()
    for key, item in sorted(descriptions().items()):
        if not all(
            w in " ".join((key, item.robot, item.maker or "", *item.tags)).casefold() for w in words
        ):
            continue
        local = installed.get(key)
        support, reason = verified.get(key, ("untested", ""))
        if local and local.startswith("menagerie_") and local != asset_id(key, commit):
            support, reason = "untested", ""
        matches.append(
            {
                "description_id": key,
                "name": item.robot,
                "maker": item.maker,
                "tags": sorted(item.tags),
                "license": item.license_spdx,
                "asset_id": local,
                "status": "installed" if local else "downloadable",
                "support": support,
                "support_reason": reason,
            }
        )
    return matches


def search(request: SearchRobots):
    matches = catalog_robots(request.query)
    return {
        "robots": matches[request.offset : request.offset + request.limit],
        "total": len(matches),
        "next_offset": request.offset + request.limit
        if request.offset + request.limit < len(matches)
        else None,
        "source": "robot_descriptions / Google DeepMind MuJoCo Menagerie",
        "commit": revision(),
        "compatibility": "Downloads are checked for one floating root or a base fixed to the "
        "world (arms), limited hinge and slide joints, direct position actuators and grippers "
        "whose fingers move together. Other model types are not yet supported. Downloading "
        "adds no trained policy; quadrupeds, bipeds and arms with grippers can train the tasks "
        "list_training_tasks lists for them.",
        "download_scope": "The library caches a complete Menagerie snapshot on the first "
        "download; it may be large. Only your chosen compatible robot is installed in Workshop.",
    }


def install_failure(tail):
    """Why the install process failed, from the end of its output: the exception its
    traceback ends with, such as a compatibility refusal, without the stack."""
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    if lines and "Traceback (most recent call last)" in tail:
        return lines[-1].removeprefix("ValueError: ")
    return tail


def download(name, cancel):
    """Cancellable SDK worker. It returns an installed asset, never edits the scene."""
    description(name)
    if cancel.is_set():
        raise InterruptedError("Robot download cancelled.")
    identifier = asset_id(name)
    destination = library_root() / "installed" / identifier
    if (destination / "robot.json").exists():
        installed_source(identifier)
        return read_install(destination / "robot.json")
    root = library_root()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="install-", dir=root) as temp:
        stage = Path(temp) / identifier
        log = Path(temp) / "download.log"
        environment = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                filter(
                    None,
                    (
                        str(Path(__file__).resolve().parents[1]),
                        os.getenv("PYTHONPATH", ""),
                    ),
                )
            ),
            "ROBOT_DESCRIPTIONS_CACHE": str(root / "downloads"),
            "ROBOT_DESCRIPTION_COMMIT": revision(),
            "GIT_TERMINAL_PROMPT": "0",
        }
        with log.open("wb") as output:
            process = subprocess.Popen(
                [sys.executable, "-m", "workshop.robot_library", name, str(stage)],
                env=environment,
                stdout=output,
                stderr=output,
                start_new_session=True,
            )
            started = time.monotonic()
            try:
                while process.poll() is None:
                    if cancel.wait(0.1):
                        raise InterruptedError("Robot download cancelled.")
                    if time.monotonic() - started > 1800 or log.stat().st_size > 16 * 1024 * 1024:
                        raise ValueError("Robot download exceeded its time or output budget.")
                if process.returncode:
                    with log.open("rb") as source:
                        source.seek(max(0, log.stat().st_size - 3000))
                        reason = install_failure(source.read().decode(errors="replace"))
                    raise ValueError(f"Robot was not installed: {reason}")
                if cancel.is_set():
                    raise InterruptedError("Robot download cancelled.")
                record = read_install(stage / "robot.json")
                if record.description_id != name or record.commit != revision():
                    raise ValueError("Downloaded robot does not match the selected description.")
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    stage.rename(destination)
                except OSError:
                    if not destination.is_dir():
                        raise
                    # A concurrent project may have installed the same revision.
                    installed_source(identifier)
                return record
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def _install(name, destination):
    """Worker entry: the SDK owns cloning; MuJoCo validates the unmodified MJCF."""
    from filelock import FileLock

    from .robots import downloaded_spec

    item = description(name)
    if not item.license_file:
        raise ValueError("Description has no source license file.")
    cache = Path(os.environ["ROBOT_DESCRIPTIONS_CACHE"])
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / "menagerie.lock", timeout=1800):
        module = importlib.import_module(f"robot_descriptions.{name}")
        package = Path(module.PACKAGE_PATH).resolve()
        entry = Path(module.MJCF_PATH).resolve()
        if not entry.is_relative_to(package):
            raise ValueError("Description entry point must be inside its package.")
        # Verify fetched provenance before making a private, immutable package copy.
        from git import Repo

        repository = Repo(module.REPOSITORY_PATH)
        if repository.head.commit.hexsha != revision() or repository.is_dirty(untracked_files=True):
            raise ValueError("Robot library returned an unexpected revision.")
        for path in package.rglob("*"):
            if path.is_symlink():
                raise ValueError("Robot packages with symbolic links are unsupported.")
        shutil.copytree(package, destination)
        license_path = Path(module.REPOSITORY_PATH) / item.license_file
        shutil.copyfile(license_path, destination / "SOURCE_LICENSE")
    downloaded_spec(destination / entry.relative_to(package)).compile()
    files = {
        str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in destination.rglob("*")
        if p.is_file()
    }
    record = InstalledRobot(
        asset_id=asset_id(name),
        description_id=name,
        name=f"{item.maker or ''} {item.robot}".strip(),
        commit=revision(),
        mjcf=str(entry.relative_to(package)),
        license=item.license_spdx,
        files=files,
    )
    (destination / "robot.json").write_text(record.model_dump_json(indent=2))


if __name__ == "__main__":
    _install(sys.argv[1], Path(sys.argv[2]))
