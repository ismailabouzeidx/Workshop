from __future__ import annotations

import atexit
import json
import os
import re
import select
import subprocess
import threading
from pathlib import Path
from typing import Any

from .models import SceneObject, SceneState


SCENE_COLORS = {"red", "orange", "yellow", "green", "blue", "purple", "white", "gray", "black"}
SCENE_SHAPES = {"cube", "box", "sphere", "cylinder", "capsule"}


class SceneError(RuntimeError):
  """A safe error returned by the bounded scene service."""


class SceneRuntime:
  """Persistent scene controller backed by a long-lived MuJoCo worker."""

  def __init__(
    self,
    *,
    mjlab_root: Path,
    mjlab_python: Path,
    backend: str = "mujoco",
  ) -> None:
    self.mjlab_root = mjlab_root
    self.mjlab_python = mjlab_python
    self.backend = backend
    self.worker_path = Path(__file__).with_name("scene_worker.py")
    configured_g1 = os.getenv("WORKSHOP_G1_XML")
    self.g1_xml = Path(configured_g1).expanduser().resolve() if configured_g1 else (
      self.mjlab_root / "src" / "mjlab" / "asset_zoo" / "robots" / "unitree_g1" / "xmls" / "g1.xml"
    )
    self._process: subprocess.Popen[str] | None = None
    self._lock = threading.RLock()
    self._memory_objects: list[dict[str, Any]] = []
    self._memory_revision = 0
    self._memory_playing = False
    self._memory_viewer = False
    self._memory_time = 0.0
    self._state = SceneState(
      backend="memory" if backend == "memory" else "mujoco",
      available=self.available,
    )
    atexit.register(self.close)

  @property
  def available(self) -> bool:
    if self.backend == "memory":
      return True
    return self.mjlab_python.is_file() and self.g1_xml.is_file() and self.worker_path.is_file()

  @property
  def state(self) -> SceneState:
    return self._state.model_copy(deep=True)

  def inspect_scene(self) -> SceneState:
    self._request("inspect_scene", {})
    return self.state

  def clear_scene(self) -> SceneState:
    self._request("clear_scene", {})
    return self.state

  def spawn_robot(self, name: str, x: float, y: float, z: float, yaw_deg: float) -> SceneObject:
    self._validate_name(name)
    self._validate_position(x, y, z)
    self._validate_yaw(yaw_deg)
    result = self._request(
      "spawn_robot",
      {"name": name, "x": x, "y": y, "z": z, "yaw_deg": yaw_deg},
    )
    return SceneObject.model_validate(result)

  def spawn_primitive(
    self,
    name: str,
    shape: str,
    x: float,
    y: float,
    z: float,
    size_x: float,
    size_y: float,
    size_z: float,
    yaw_deg: float,
    color: str,
    dynamic: bool,
  ) -> SceneObject:
    self._validate_name(name)
    if shape not in SCENE_SHAPES:
      raise SceneError(f"Unsupported primitive shape: {shape}")
    self._validate_color(color)
    self._validate_position(x, y, z)
    self._validate_dimensions(size_x, size_y, size_z)
    self._validate_yaw(yaw_deg)
    result = self._request(
      "spawn_primitive",
      {
        "name": name,
        "shape": shape,
        "x": x,
        "y": y,
        "z": z,
        "size_x": size_x,
        "size_y": size_y,
        "size_z": size_z,
        "yaw_deg": yaw_deg,
        "color": color,
        "dynamic": dynamic,
      },
    )
    return SceneObject.model_validate(result)

  def spawn_stairs(
    self,
    name: str,
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    steps: int,
    step_width: float,
    step_height: float,
    step_depth: float,
    color: str,
  ) -> SceneObject:
    self._validate_name(name)
    self._validate_position(x, y, z)
    self._validate_yaw(yaw_deg)
    self._validate_color(color)
    if not 1 <= steps <= 30:
      raise SceneError("Stairs must contain between 1 and 30 steps.")
    self._validate_dimensions(step_depth, step_width, step_height)
    result = self._request(
      "spawn_stairs",
      {
        "name": name,
        "x": x,
        "y": y,
        "z": z,
        "yaw_deg": yaw_deg,
        "steps": steps,
        "step_width": step_width,
        "step_height": step_height,
        "step_depth": step_depth,
        "color": color,
      },
    )
    return SceneObject.model_validate(result)

  def set_scene_object_pose(
    self,
    object_id: str,
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
  ) -> SceneObject:
    self._validate_id(object_id)
    self._validate_position(x, y, z)
    self._validate_yaw(yaw_deg)
    result = self._request(
      "set_scene_object_pose",
      {"object_id": object_id, "x": x, "y": y, "z": z, "yaw_deg": yaw_deg},
    )
    return SceneObject.model_validate(result)

  def remove_scene_object(self, object_id: str) -> dict[str, Any]:
    self._validate_id(object_id)
    return self._request("remove_scene_object", {"object_id": object_id})

  def open_scene_viewer(self) -> SceneState:
    self._request("open_scene_viewer", {})
    return self.state

  def close_scene_viewer(self) -> SceneState:
    self._request("close_scene_viewer", {})
    return self.state

  def play_scene(self) -> SceneState:
    self._request("play_scene", {})
    return self.state

  def pause_scene(self) -> SceneState:
    self._request("pause_scene", {})
    return self.state

  def step_scene(self, steps: int) -> SceneState:
    if not 1 <= steps <= 1000:
      raise SceneError("Scene step count must be between 1 and 1000.")
    self._request("step_scene", {"steps": steps})
    return self.state

  def reset_scene(self) -> SceneState:
    self._request("reset_scene", {})
    return self.state

  def apply_scene_force(
    self,
    object_id: str,
    force_x: float,
    force_y: float,
    force_z: float,
    duration_s: float,
  ) -> dict[str, Any]:
    self._validate_id(object_id)
    if max(abs(force_x), abs(force_y), abs(force_z)) > 5000:
      raise SceneError("Each force component must be between -5000 and 5000 newtons.")
    if not 0.01 <= duration_s <= 5.0:
      raise SceneError("Force duration must be between 0.01 and 5 seconds.")
    return self._request(
      "apply_scene_force",
      {
        "object_id": object_id,
        "force_x": force_x,
        "force_y": force_y,
        "force_z": force_z,
        "duration_s": duration_s,
      },
    )

  def close(self) -> None:
    with self._lock:
      process = self._process
      self._process = None
      if process is None:
        return
      try:
        if process.stdin:
          process.stdin.close()
        process.wait(timeout=3)
      except Exception:
        process.terminate()
        try:
          process.wait(timeout=2)
        except subprocess.TimeoutExpired:
          process.kill()
          process.wait(timeout=2)

  def _request(self, command: str, arguments: dict[str, Any]) -> Any:
    with self._lock:
      if self.backend == "memory":
        return self._memory_request(command, arguments)
      if not self.available:
        raise SceneError(
          "The native scene viewer requires the mjlab Python environment and Unitree G1 XML asset."
        )
      process = self._ensure_worker()
      assert process.stdin is not None and process.stdout is not None
      payload = json.dumps({"command": command, "arguments": arguments}, separators=(",", ":"))
      try:
        process.stdin.write(payload + "\n")
        process.stdin.flush()
      except (BrokenPipeError, OSError) as error:
        self._process = None
        raise SceneError("The MuJoCo scene service stopped unexpectedly.") from error

      ready, _, _ = select.select([process.stdout], [], [], 30.0)
      if not ready:
        raise SceneError(f"The MuJoCo scene service timed out while running {command}.")
      line = process.stdout.readline()
      if not line:
        code = process.poll()
        self._process = None
        raise SceneError(f"The MuJoCo scene service exited unexpectedly (code {code}).")
      response = json.loads(line)
      self._state = SceneState.model_validate(response["state"])
      if not response.get("ok"):
        raise SceneError(response.get("error", f"Scene command failed: {command}"))
      return response.get("result")

  def _ensure_worker(self) -> subprocess.Popen[str]:
    if self._process is not None and self._process.poll() is None:
      return self._process
    self._process = subprocess.Popen(
      [
        str(self.mjlab_python),
        "-u",
        str(self.worker_path),
        "--g1-xml",
        str(self.g1_xml),
      ],
      cwd=self.mjlab_root,
      stdin=subprocess.PIPE,
      stdout=subprocess.PIPE,
      stderr=subprocess.DEVNULL,
      text=True,
      bufsize=1,
    )
    return self._process

  def _memory_request(self, command: str, arguments: dict[str, Any]) -> Any:
    result: Any
    if command == "inspect_scene":
      result = self._memory_state()
    elif command == "clear_scene":
      self._memory_objects = []
      self._memory_playing = False
      self._memory_time = 0.0
      self._memory_revision += 1
      result = self._memory_state()
    elif command in {"spawn_robot", "spawn_primitive", "spawn_stairs"}:
      kind = {"spawn_robot": "robot", "spawn_primitive": "primitive", "spawn_stairs": "stairs"}[command]
      if kind == "robot" and any(item["kind"] == "robot" for item in self._memory_objects):
        raise SceneError("The MVP scene supports one G1 robot at a time.")
      object_id = self._memory_unique_id(arguments["name"])
      details: dict[str, Any] = {}
      dimensions = None
      if kind == "robot":
        details = {"asset": "unitree_g1_29dof"}
      elif kind == "primitive":
        dimensions = [arguments["size_x"], arguments["size_y"], arguments["size_z"]]
      else:
        details = {key: arguments[key] for key in ("steps", "step_width", "step_height", "step_depth")}
        dimensions = [
          arguments["step_depth"] * arguments["steps"],
          arguments["step_width"],
          arguments["step_height"] * arguments["steps"],
        ]
      item = {
        "id": object_id,
        "name": arguments["name"],
        "kind": kind,
        "position": [arguments["x"], arguments["y"], arguments["z"]],
        "yaw_deg": arguments["yaw_deg"],
        "color": arguments.get("color"),
        "shape": arguments.get("shape"),
        "dimensions": dimensions,
        "dynamic": arguments.get("dynamic", kind == "robot"),
        "details": details,
      }
      self._memory_objects.append(item)
      self._memory_revision += 1
      result = item
    elif command == "set_scene_object_pose":
      item = self._memory_find(arguments["object_id"])
      item["position"] = [arguments["x"], arguments["y"], arguments["z"]]
      item["yaw_deg"] = arguments["yaw_deg"]
      self._memory_revision += 1
      result = item
    elif command == "remove_scene_object":
      item = self._memory_find(arguments["object_id"])
      self._memory_objects.remove(item)
      self._memory_revision += 1
      result = {"removed": item["id"], "state": self._memory_state()}
    elif command == "open_scene_viewer":
      self._memory_viewer = True
      result = self._memory_state()
    elif command == "close_scene_viewer":
      self._memory_viewer = False
      result = self._memory_state()
    elif command == "play_scene":
      self._memory_playing = True
      result = self._memory_state()
    elif command == "pause_scene":
      self._memory_playing = False
      result = self._memory_state()
    elif command == "step_scene":
      self._memory_time += arguments["steps"] * 0.002
      result = self._memory_state()
    elif command == "reset_scene":
      self._memory_playing = False
      self._memory_time = 0.0
      result = self._memory_state()
    elif command == "apply_scene_force":
      self._memory_find(arguments["object_id"])
      result = {
        "object_id": arguments["object_id"],
        "force_n": [arguments["force_x"], arguments["force_y"], arguments["force_z"]],
        "duration_s": arguments["duration_s"],
      }
    else:
      raise SceneError(f"Unknown scene command: {command}")
    self._state = SceneState.model_validate(self._memory_state())
    return result

  def _memory_state(self) -> dict[str, Any]:
    return {
      "backend": "memory",
      "available": True,
      "viewer_running": self._memory_viewer,
      "playing": self._memory_playing,
      "simulation_time_s": round(self._memory_time, 4),
      "revision": self._memory_revision,
      "objects": self._memory_objects,
      "last_error": None,
    }

  def _memory_unique_id(self, name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "object"
    existing = {item["id"] for item in self._memory_objects}
    if base not in existing:
      return base
    index = 2
    while f"{base}_{index}" in existing:
      index += 1
    return f"{base}_{index}"

  def _memory_find(self, object_id: str) -> dict[str, Any]:
    item = next((candidate for candidate in self._memory_objects if candidate["id"] == object_id), None)
    if item is None:
      raise SceneError(f"Scene object not found: {object_id}")
    return item

  @staticmethod
  def _validate_name(name: str) -> None:
    if not 1 <= len(name.strip()) <= 48:
      raise SceneError("Scene object names must contain between 1 and 48 characters.")

  @staticmethod
  def _validate_id(object_id: str) -> None:
    if not re.fullmatch(r"[a-z0-9_]{1,64}", object_id):
      raise SceneError("Scene object IDs may contain only lowercase letters, digits, and underscores.")

  @staticmethod
  def _validate_position(x: float, y: float, z: float) -> None:
    if max(abs(x), abs(y)) > 20 or not -2 <= z <= 20:
      raise SceneError("Scene positions must stay within x/y ±20 m and z between -2 and 20 m.")

  @staticmethod
  def _validate_dimensions(x: float, y: float, z: float) -> None:
    if not all(0.02 <= value <= 10 for value in (x, y, z)):
      raise SceneError("Object dimensions must each be between 0.02 and 10 meters.")

  @staticmethod
  def _validate_yaw(yaw_deg: float) -> None:
    if not -360 <= yaw_deg <= 360:
      raise SceneError("Yaw must be between -360 and 360 degrees.")

  @staticmethod
  def _validate_color(color: str) -> None:
    if color not in SCENE_COLORS:
      raise SceneError(f"Unsupported color: {color}")
