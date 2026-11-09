"""A live Blender scene for an agent's whole run, in the external-tool sandbox.

Generation runs an agent's whole script in a fresh Blender for every look, minutes each.
A session keeps one sandboxed Blender running instead (blender_session.py): edits run
against the scene in memory and looks render in seconds. The edits, kept in order, are
the scene's recipe: `replay_code` turns them into authoring code that ordinary generation
builds, with every check it applies. When Blender dies, an edit hangs or the session was
closed for being idle, the next call starts a fresh Blender and replays the edits first,
so nothing the agent built is lost.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from uuid import uuid4

START_SECONDS = 180
EDIT_SECONDS = 600
LOOK_SECONDS = 900
# An idle Blender is closed to free its memory; the next call replays the edits.
IDLE_SECONDS = 1800
LOG_TAIL = 2000


class SessionStopped(Exception):
    """The run was stopped while Blender worked; the session was closed."""


def replay_code(edits) -> str:
    """Authoring code that runs `edits` in order in one namespace, as the session ran
    them. An edit that raised in the session raises here at the same point, after the
    same partial effects, and is passed over, so the scene comes out the same."""
    return (
        "# A live Blender session's edits, replayed in order as they ran there.\n"
        f"_workshop_edits = {list(edits)!r}\n"
        "for _workshop_index, _workshop_edit in enumerate(_workshop_edits, 1):\n"
        "    try:\n"
        '        exec(compile(_workshop_edit, f"edit {_workshop_index}", "exec"), globals())\n'
        "    except Exception as _workshop_error:\n"
        '        print(f"edit {_workshop_index} raised {type(_workshop_error).__name__}: '
        '{_workshop_error}")\n'
    )


def robot_glb() -> bytes | None:
    """A Go2 standing at the origin, as the photos show one for scale."""
    import mujoco

    from ..desktop.render_model import compile_render_model
    from ..robots import robot_definition
    from ..scene import SceneDefinition, drop_scene
    from .photo_scene import entities_glb

    robot = robot_definition("unitree_go2", "go2_1", (0.0, 0.0, 0.27))
    built = compile_render_model(
        SceneDefinition(entities=(drop_scene().entities[0], robot), next_robot=2)
    )
    data = mujoco.MjData(built.model)
    address = built.roots[robot.id]
    data.qpos[address : address + 7] = (*robot.position, *robot.quaternion)
    for joint in robot.initial_joints:
        data.qpos[built.joints[robot.id][joint.name]] = joint.position
    mujoco.mj_kinematics(built.model, data)
    others = {
        body
        for body in range(built.model.nbody)
        if not built.model.body(body).name.startswith(f"{robot.id}/")
    }
    return entities_glb(built.model, data, others)


class BlenderSession:
    def __init__(self, root, provider, *, seed=42, sun=(0.3, -0.3, -1.0), robot=None):
        self.id = uuid4()
        self.seed = int(seed)
        self.provider = provider
        self.directory = Path(root) / f"session-{self.id}"
        self.sun = tuple(sun)
        self.robot = robot
        self.edits: list[str] = []
        self.looks = 0
        self.restarts = 0
        self._process = None
        self._log = None
        self._count = 0
        self._lock = threading.Lock()
        self._used = time.monotonic()
        self._closed = False
        self._reaper = threading.Thread(target=self._reap, daemon=True, name="workshop-session")
        self._reaper.start()

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def edit(self, code: str, stop=None) -> dict:
        """Run `code` in the live scene; returns what it printed, any error, and a
        summary of the scene. Every edit that ran is kept for the replay."""
        with self._lock:
            note = self._ensure(stop)
            try:
                answer = self._call({"kind": "edit", "code": code}, EDIT_SECONDS, stop)
            except TimeoutError:
                self._stop()
                raise ValueError(
                    f"This edit ran for over {EDIT_SECONDS // 60} minutes and was stopped, so "
                    "it is not part of the scene. The next call restarts Blender and replays "
                    "the earlier edits."
                ) from None
            except RuntimeError as error:
                raise ValueError(
                    f"Blender stopped during this edit, so it is not part of the scene "
                    f"({error}). The next call restarts Blender and replays the earlier edits."
                ) from None
            self.edits.append(code)
            if note:
                answer["note"] = note
            return answer

    def look(self, views=(), cameras=(), quality="quick", stop=None):
        """Render the scene from the named views and cameras; returns the answer and a
        list of (view, JPEG bytes)."""
        from PIL import Image

        with self._lock:
            if not self.edits:
                raise ValueError("The scene is empty: build it with edit_blender_scene first.")
            note = self._ensure(stop)
            command = {
                "kind": "look",
                "views": list(views),
                "cameras": [dict(c) for c in cameras],
                "quality": quality,
            }
            try:
                answer = self._call(command, LOOK_SECONDS, stop)
            except TimeoutError:
                self._stop()
                raise ValueError(
                    f"The look took over {LOOK_SECONDS // 60} minutes and was stopped; the "
                    "scene is kept. Look at fewer views or a lighter scene."
                ) from None
            except RuntimeError as error:
                raise ValueError(
                    f"Blender stopped while rendering ({error}); the scene is kept and the "
                    "next call replays it."
                ) from None
            if "failed" in answer:
                raise ValueError(f"The look failed: {answer['failed']}")
            images = []
            for shot in answer["shots"]:
                file = self.directory / "outbox" / shot["file"]
                buffer = io.BytesIO()
                with Image.open(file) as image:
                    image.convert("RGB").save(buffer, format="JPEG", quality=88)
                file.unlink()
                images.append((shot["view"], buffer.getvalue()))
            self.looks += 1
            if note:
                answer["note"] = note
            return answer, images

    def replay(self) -> str:
        if not self.edits:
            raise ValueError("The scene is empty: build it with edit_blender_scene first.")
        return replay_code(self.edits)

    def close(self):
        """Stop Blender and remove the session's folder; the edits stay in memory."""
        with self._lock:
            self._closed = True
            self._stop()
            shutil.rmtree(self.directory, ignore_errors=True)

    def _ensure(self, stop):
        """A running Blender holding every edit so far; returns a note when it had to be
        started again and the edits replayed."""
        self._used = time.monotonic()
        if self.alive:
            return None
        try:
            self._launch(stop)
            if not self.edits:
                return None
            answer = self._call(
                {"kind": "edit", "code": replay_code(self.edits)}, EDIT_SECONDS * 2, stop
            )
        except (RuntimeError, TimeoutError) as error:
            self._stop()
            raise ValueError(
                f"Blender could not be started for the live scene ({error})."
            ) from None
        self.restarts += 1
        problem = "" if answer.get("ok") else f" The replay failed: {answer.get('error')}"
        count = len(self.edits)
        return f"Blender was started again and the {count} earlier edits replayed.{problem}"

    def _launch(self, stop):
        self._stop()
        shutil.rmtree(self.directory, ignore_errors=True)
        (self.directory / "inbox").mkdir(parents=True)
        (self.directory / "outbox").mkdir()
        (self.directory / "request.json").write_text(
            json.dumps({"seed": self.seed, "sky": "courtyard", "sun": list(self.sun)})
        )
        if self.robot:
            (self.directory / "robot.glb").write_bytes(self.robot)
        command = self.provider.command(self.directory, kind="session")
        self._log = (self.directory / "session.log").open("wb")
        self._process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=self._log, stderr=subprocess.STDOUT
        )
        self._count = 0
        self._wait("ready", START_SECONDS, stop)

    def _call(self, command, seconds, stop):
        self._count += 1
        name = f"{self._count:05d}"
        temporary = self.directory / "inbox" / f"{name}.tmp"
        temporary.write_text(json.dumps(command))
        temporary.replace(self.directory / "inbox" / f"{name}.json")
        answer = self._wait(name, seconds, stop)
        self._used = time.monotonic()
        return answer

    def _wait(self, name, seconds, stop):
        file = self.directory / "outbox" / f"{name}.json"
        deadline = time.monotonic() + seconds
        while not file.exists():
            if self._process.poll() is not None:
                raise RuntimeError(self._tail())
            if stop is not None and stop():
                self._stop()
                raise SessionStopped("Stopped while Blender worked; the scene is kept.")
            if time.monotonic() > deadline:
                raise TimeoutError(name)
            time.sleep(0.05)
        answer = json.loads(file.read_text())
        file.unlink()
        return answer

    def _tail(self):
        try:
            text = (self.directory / "session.log").read_text(errors="replace")
        except OSError:
            text = ""
        lines = [line for line in text.splitlines() if line.strip()]
        return ("exit " + str(self._process.returncode) + ": " + " | ".join(lines[-6:]))[-LOG_TAIL:]

    def _stop(self):
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            try:
                name = f"{self._count + 1:05d}"
                (self.directory / "inbox" / f"{name}.json").write_text('{"kind": "close"}')
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                process.kill()
                process.wait(timeout=10)
        if self._log is not None:
            self._log.close()
            self._log = None

    def _reap(self):
        while not self._closed:
            time.sleep(10)
            if self._closed:
                return
            if self.alive and time.monotonic() - self._used > IDLE_SECONDS:
                if self._lock.acquire(blocking=False):
                    try:
                        if time.monotonic() - self._used > IDLE_SECONDS:
                            self._stop()
                    finally:
                        self._lock.release()
