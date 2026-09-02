from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel

from .models import ToolEvent
from .simulator import ToolError, WorkshopRuntime


@dataclass(frozen=True)
class ToolDefinition:
  name: str
  description: str
  parameters: dict[str, Any]
  function: Callable[..., Any]

  def openai_schema(self) -> dict[str, Any]:
    return {
      "type": "function",
      "name": self.name,
      "description": self.description,
      "parameters": self.parameters,
      "strict": True,
    }


def _empty_parameters() -> dict[str, Any]:
  return {"type": "object", "properties": {}, "required": [], "additionalProperties": False}


def _jsonable(value: Any) -> Any:
  if isinstance(value, BaseModel):
    return value.model_dump(mode="json")
  if isinstance(value, list):
    return [_jsonable(item) for item in value]
  if isinstance(value, dict):
    return {key: _jsonable(item) for key, item in value.items()}
  return value


class SimulatorToolRegistry:
  """Allowlisted tool surface shared by the local and OpenAI agents."""

  def __init__(self, runtime: WorkshopRuntime) -> None:
    self.runtime = runtime
    self._trace_lock = threading.RLock()
    self._trace_events: list[ToolEvent] = []
    self._tools = self._build_tools()

  @property
  def definitions(self) -> list[ToolDefinition]:
    return list(self._tools.values())

  @property
  def openai_tools(self) -> list[dict[str, Any]]:
    return [definition.openai_schema() for definition in self.definitions]

  def begin_trace(self) -> None:
    with self._trace_lock:
      self._trace_events = []

  def trace(self) -> list[ToolEvent]:
    with self._trace_lock:
      return list(self._trace_events)

  def execute(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
    definition = self._tools.get(name)
    if definition is None:
      raise ToolError(f"Unknown Workshop tool: {name}")
    arguments = arguments or {}
    event_id = uuid.uuid4().hex
    started = time.perf_counter()
    try:
      self._validate_arguments(definition, arguments)
      result = definition.function(**arguments)
      duration_ms = round((time.perf_counter() - started) * 1000)
      event = ToolEvent(
        id=event_id,
        tool=name,
        status="complete",
        summary=self._summary(name, result),
        duration_ms=duration_ms,
      )
      with self._trace_lock:
        self._trace_events.append(event)
      return _jsonable(result)
    except Exception as error:
      duration_ms = round((time.perf_counter() - started) * 1000)
      event = ToolEvent(
        id=event_id,
        tool=name,
        status="error",
        summary=str(error),
        duration_ms=duration_ms,
      )
      with self._trace_lock:
        self._trace_events.append(event)
      if isinstance(error, ToolError):
        raise
      raise ToolError(f"{name} failed: {error}") from error

  @staticmethod
  def _validate_arguments(definition: ToolDefinition, arguments: dict[str, Any]) -> None:
    schema = definition.parameters
    properties = schema.get("properties", {})
    extra = sorted(set(arguments) - set(properties))
    if extra and schema.get("additionalProperties") is False:
      raise ToolError(
        f"{definition.name} received unexpected argument(s): {', '.join(extra)}. "
        f"Allowed arguments: {', '.join(properties) if properties else 'none'}."
      )
    missing = [key for key in schema.get("required", []) if key not in arguments]
    if missing:
      raise ToolError(f"{definition.name} is missing required argument(s): {', '.join(missing)}.")
    for key, value in arguments.items():
      rule = properties.get(key)
      if not rule:
        continue
      expected = rule.get("type")
      valid = (
        (expected == "string" and isinstance(value, str))
        or (expected == "integer" and isinstance(value, int) and not isinstance(value, bool))
        or (
          expected == "number"
          and isinstance(value, (int, float))
          and not isinstance(value, bool)
        )
        or (expected == "boolean" and isinstance(value, bool))
      )
      if expected and not valid:
        raise ToolError(f"{definition.name}.{key} must be a JSON {expected}.")
      if "enum" in rule and value not in rule["enum"]:
        raise ToolError(
          f"{definition.name}.{key} must be one of: {', '.join(map(str, rule['enum']))}."
        )
      if "minimum" in rule and value < rule["minimum"]:
        raise ToolError(f"{definition.name}.{key} must be at least {rule['minimum']}.")
      if "maximum" in rule and value > rule["maximum"]:
        raise ToolError(f"{definition.name}.{key} must be at most {rule['maximum']}.")

  def execute_json(self, name: str, arguments: dict[str, Any] | None = None) -> str:
    return json.dumps(self.execute(name, arguments), separators=(",", ":"), ensure_ascii=False)

  def _build_tools(self) -> dict[str, ToolDefinition]:
    string_arg = lambda key, description: {
      "type": "object",
      "properties": {key: {"type": "string", "description": description}},
      "required": [key],
      "additionalProperties": False,
    }
    tools = {
      "list_environments": ToolDefinition(
        "list_environments",
        "List the supported MuJoCo/mjlab Unitree G1 evaluation environments.",
        _empty_parameters(),
        self.runtime.list_environments,
      ),
      "load_environment": ToolDefinition(
        "load_environment",
        "Load one environment from list_environments. This changes simulation context only.",
        string_arg("environment_id", "Exact environment ID returned by list_environments."),
        self.runtime.load_environment,
      ),
      "reset_environment": ToolDefinition(
        "reset_environment",
        "Prepare the loaded environment to start the next rollout from a deterministic reset.",
        {
          "type": "object",
          "properties": {"seed": {"type": "integer", "minimum": 0, "maximum": 2147483647}},
          "required": ["seed"],
          "additionalProperties": False,
        },
        self.runtime.reset_environment,
      ),
      "start_simulation": ToolDefinition(
        "start_simulation",
        "Mark the loaded evaluation simulation ready to execute a bounded rollout.",
        _empty_parameters(),
        self.runtime.start_simulation,
      ),
      "stop_simulation": ToolDefinition(
        "stop_simulation",
        "Stop the current evaluation simulation without changing environment or checkpoint files.",
        _empty_parameters(),
        self.runtime.stop_simulation,
      ),
      "inspect_simulation_state": ToolDefinition(
        "inspect_simulation_state",
        "Inspect loaded environment, policy, simulation status, and latest rollout metadata.",
        _empty_parameters(),
        self.runtime.inspect_simulation_state,
      ),
      "list_checkpoints": ToolDefinition(
        "list_checkpoints",
        "List policy checkpoints found only inside the configured allowlisted checkpoint roots.",
        {
          "type": "object",
          "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 250}},
          "required": ["limit"],
          "additionalProperties": False,
        },
        self.runtime.list_checkpoints,
      ),
      "load_checkpoint": ToolDefinition(
        "load_checkpoint",
        "Load a listed policy checkpoint by ID, exact name, run name, or the literal 'latest'.",
        string_arg("checkpoint", "Checkpoint ID/name/run returned by list_checkpoints, or 'latest'."),
        self.runtime.load_checkpoint,
      ),
      "run_rollout": ToolDefinition(
        "run_rollout",
        "Run a bounded evaluation with the loaded environment and checkpoint; optionally save video.",
        {
          "type": "object",
          "properties": {
            "duration_s": {"type": "number", "minimum": 0.5, "maximum": 60.0},
            "render_video": {"type": "boolean"},
            "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647},
          },
          "required": ["duration_s", "render_video", "seed"],
          "additionalProperties": False,
        },
        self.runtime.run_rollout,
      ),
      "retrieve_rollout_result": ToolDefinition(
        "retrieve_rollout_result",
        "Retrieve a completed rollout record by ID or use the literal 'latest'.",
        string_arg("rollout_id", "Rollout ID returned by run_rollout, or 'latest'."),
        self.runtime.retrieve_rollout_result,
      ),
      "get_episode_statistics": ToolDefinition(
        "get_episode_statistics",
        "Retrieve the basic episode statistics for a rollout by ID or the literal 'latest'.",
        string_arg("rollout_id", "Rollout ID returned by run_rollout, or 'latest'."),
        self.runtime.get_episode_statistics,
      ),
    }
    scene = self.runtime.scene
    number = lambda description, minimum, maximum: {
      "type": "number",
      "description": description,
      "minimum": minimum,
      "maximum": maximum,
    }
    tools.update(
      {
        "inspect_scene": ToolDefinition(
          "inspect_scene",
          "Inspect the persistent interactive MuJoCo scene, including objects, viewer, and physics state.",
          _empty_parameters(),
          scene.inspect_scene,
        ),
        "clear_scene": ToolDefinition(
          "clear_scene",
          "Remove every spawned scene object and return to an empty floor. Use only when requested.",
          _empty_parameters(),
          scene.clear_scene,
        ),
        "spawn_robot": ToolDefinition(
          "spawn_robot",
          "Spawn the real Unitree G1 29-DoF model. Position is the robot's ground location; z=0 stands on the floor.",
          {
            "type": "object",
            "properties": {
              "name": {"type": "string", "description": "Short human-readable name, such as g1."},
              "x": number("Forward/back position in meters.", -20, 20),
              "y": number("Left/right position in meters.", -20, 20),
              "z": number("Height of the ground under the feet in meters.", -2, 20),
              "yaw_deg": number("Rotation around the vertical axis in degrees.", -360, 360),
            },
            "required": ["name", "x", "y", "z", "yaw_deg"],
            "additionalProperties": False,
          },
          scene.spawn_robot,
        ),
        "spawn_primitive": ToolDefinition(
          "spawn_primitive",
          "Spawn a colored MuJoCo primitive. Position is its center; dimensions are full sizes in meters.",
          {
            "type": "object",
            "properties": {
              "name": {"type": "string", "description": "Short human-readable object name."},
              "shape": {
                "type": "string",
                "enum": ["cube", "box", "sphere", "cylinder", "capsule"],
                "description": "Primitive shape.",
              },
              "x": number("Center x position in meters; positive x is in front of G1.", -20, 20),
              "y": number("Center y position in meters.", -20, 20),
              "z": number("Center z position in meters; use half the height to place it on the floor.", -2, 20),
              "size_x": number("Full x dimension or diameter in meters.", 0.02, 10),
              "size_y": number("Full y dimension in meters.", 0.02, 10),
              "size_z": number("Full z dimension or cylinder/capsule height in meters.", 0.02, 10),
              "yaw_deg": number("Rotation around the vertical axis in degrees.", -360, 360),
              "color": {
                "type": "string",
                "enum": ["red", "orange", "yellow", "green", "blue", "purple", "white", "gray", "black"],
              },
              "dynamic": {"type": "boolean", "description": "Whether gravity and forces move the object."},
            },
            "required": [
              "name", "shape", "x", "y", "z", "size_x", "size_y", "size_z",
              "yaw_deg", "color", "dynamic"
            ],
            "additionalProperties": False,
          },
          scene.spawn_primitive,
        ),
        "spawn_stairs": ToolDefinition(
          "spawn_stairs",
          "Spawn a static ascending staircase. It rises in its local positive-x direction from the given ground position.",
          {
            "type": "object",
            "properties": {
              "name": {"type": "string", "description": "Short human-readable staircase name."},
              "x": number("Start x position in meters.", -20, 20),
              "y": number("Center y position in meters.", -20, 20),
              "z": number("Ground z position in meters.", -2, 20),
              "yaw_deg": number("Direction of ascent in degrees.", -360, 360),
              "steps": {"type": "integer", "minimum": 1, "maximum": 30},
              "step_width": number("Staircase width in meters.", 0.2, 10),
              "step_height": number("Rise per step in meters.", 0.02, 1),
              "step_depth": number("Run per step in meters.", 0.05, 2),
              "color": {
                "type": "string",
                "enum": ["red", "orange", "yellow", "green", "blue", "purple", "white", "gray", "black"],
              },
            },
            "required": [
              "name", "x", "y", "z", "yaw_deg", "steps", "step_width",
              "step_height", "step_depth", "color"
            ],
            "additionalProperties": False,
          },
          scene.spawn_stairs,
        ),
        "set_scene_object_pose": ToolDefinition(
          "set_scene_object_pose",
          "Move or rotate an existing scene object by exact ID. Structural edits reset simulation time.",
          {
            "type": "object",
            "properties": {
              "object_id": {"type": "string", "description": "Exact ID returned by inspect_scene or a spawn tool."},
              "x": number("New x position in meters.", -20, 20),
              "y": number("New y position in meters.", -20, 20),
              "z": number("New z position in meters.", -2, 20),
              "yaw_deg": number("New vertical-axis rotation in degrees.", -360, 360),
            },
            "required": ["object_id", "x", "y", "z", "yaw_deg"],
            "additionalProperties": False,
          },
          scene.set_scene_object_pose,
        ),
        "remove_scene_object": ToolDefinition(
          "remove_scene_object",
          "Remove one scene object by the exact ID returned by inspect_scene.",
          string_arg("object_id", "Exact scene object ID."),
          scene.remove_scene_object,
        ),
        "open_scene_viewer": ToolDefinition(
          "open_scene_viewer",
          "Open the native interactive MuJoCo window for the current scene. Build the requested scene first, then open it.",
          _empty_parameters(),
          scene.open_scene_viewer,
        ),
        "close_scene_viewer": ToolDefinition(
          "close_scene_viewer",
          "Close the native MuJoCo scene window without deleting scene objects.",
          _empty_parameters(),
          scene.close_scene_viewer,
        ),
        "play_scene": ToolDefinition(
          "play_scene",
          "Start continuous scene physics. Do this only when the user asks to play or simulate.",
          _empty_parameters(),
          scene.play_scene,
        ),
        "pause_scene": ToolDefinition(
          "pause_scene",
          "Pause continuous scene physics while preserving current body state.",
          _empty_parameters(),
          scene.pause_scene,
        ),
        "step_scene": ToolDefinition(
          "step_scene",
          "Advance scene physics by a bounded number of 2 ms steps while leaving continuous play unchanged.",
          {
            "type": "object",
            "properties": {"steps": {"type": "integer", "minimum": 1, "maximum": 1000}},
            "required": ["steps"],
            "additionalProperties": False,
          },
          scene.step_scene,
        ),
        "reset_scene": ToolDefinition(
          "reset_scene",
          "Reset physics to the current scene's authored object poses and pause it.",
          _empty_parameters(),
          scene.reset_scene,
        ),
        "apply_scene_force": ToolDefinition(
          "apply_scene_force",
          "Apply a bounded world-space force to a dynamic scene object for a short duration.",
          {
            "type": "object",
            "properties": {
              "object_id": {"type": "string", "description": "Exact scene object ID."},
              "force_x": number("World x force in newtons.", -5000, 5000),
              "force_y": number("World y force in newtons.", -5000, 5000),
              "force_z": number("World z force in newtons.", -5000, 5000),
              "duration_s": number("Force duration in seconds.", 0.01, 5),
            },
            "required": ["object_id", "force_x", "force_y", "force_z", "duration_s"],
            "additionalProperties": False,
          },
          scene.apply_scene_force,
        ),
      }
    )
    return tools

  @staticmethod
  def _summary(name: str, result: Any) -> str:
    value = _jsonable(result)
    if name == "list_environments":
      return f"Found {len(value)} supported G1 environments."
    if name == "list_checkpoints":
      return f"Found {len(value)} allowlisted policy checkpoints."
    if name == "load_environment":
      return f"Loaded {value['id']}."
    if name == "load_checkpoint":
      return f"Loaded {value['name']} from {value['run_name']}."
    if name == "run_rollout":
      return f"Completed rollout {value['id'][:8]} ({value['stats']['duration_s']:.1f} s)."
    if name == "get_episode_statistics":
      return f"Retrieved {value['steps']} simulation steps and {value['falls']} falls."
    if name == "retrieve_rollout_result":
      return f"Retrieved rollout {value['id'][:8]}."
    if name == "inspect_simulation_state":
      return f"Simulation is {value['simulation_status']}."
    if name == "inspect_scene":
      return f"Scene contains {len(value['objects'])} object(s); viewer is {'open' if value['viewer_running'] else 'closed'}."
    if name in {"spawn_robot", "spawn_primitive", "spawn_stairs"}:
      return f"Spawned {value['kind']} {value['id']} at {value['position']}."
    if name == "set_scene_object_pose":
      return f"Moved {value['id']} to {value['position']}."
    if name == "remove_scene_object":
      return f"Removed scene object {value['removed']}."
    if name in {"open_scene_viewer", "close_scene_viewer"}:
      return f"Native viewer is {'open' if value['viewer_running'] else 'closed'}."
    if name in {"play_scene", "pause_scene", "step_scene", "reset_scene", "clear_scene"}:
      return (
        f"Scene is {'playing' if value['playing'] else 'paused'} at "
        f"{value['simulation_time_s']:.3f} s with {len(value['objects'])} object(s)."
      )
    if name == "apply_scene_force":
      return f"Applied force to {value['object_id']} for {value['duration_s']:.2f} s."
    if isinstance(value, dict) and "status" in value:
      return f"Simulation status: {value['status']}."
    return f"{name} completed."
