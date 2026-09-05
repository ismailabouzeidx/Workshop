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


def _string_argument(key: str, description: str) -> dict[str, Any]:
  return {
    "type": "object",
    "properties": {key: {"type": "string", "description": description}},
    "required": [key],
    "additionalProperties": False,
  }


def _jsonable(value: Any) -> Any:
  if isinstance(value, BaseModel):
    return value.model_dump(mode="json")
  if isinstance(value, list):
    return [_jsonable(item) for item in value]
  if isinstance(value, dict):
    return {key: _jsonable(item) for key, item in value.items()}
  return value


class SimulatorToolRegistry:
  """Typed mjlab workspace surface shared by the local and OpenAI agents."""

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
    return {
      "list_mjlab_tasks": ToolDefinition(
        "list_mjlab_tasks",
        "List registered mjlab Unitree G1 tasks with their manager graph and RSL-RL defaults.",
        _empty_parameters(),
        self.runtime.list_mjlab_tasks,
      ),
      "select_mjlab_task": ToolDefinition(
        "select_mjlab_task",
        "Select a registered mjlab task as the workspace, evaluation, and future training context.",
        _string_argument("task_id", "Exact task ID returned by list_mjlab_tasks."),
        self.runtime.select_mjlab_task,
      ),
      "inspect_mjlab_workspace": ToolDefinition(
        "inspect_mjlab_workspace",
        "Inspect the selected mjlab task, manager-based environment, training draft, and readiness.",
        _empty_parameters(),
        self.runtime.inspect_mjlab_workspace,
      ),
      "configure_training_draft": ToolDefinition(
        "configure_training_draft",
        "Configure a safe in-memory RSL-RL training draft for the selected mjlab task. This does not launch training.",
        {
          "type": "object",
          "properties": {
            "num_envs": {"type": "integer", "minimum": 1, "maximum": 16384},
            "max_iterations": {"type": "integer", "minimum": 1, "maximum": 1000000},
            "learning_rate": {"type": "number", "minimum": 0.000001, "maximum": 1.0},
            "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647},
            "video": {"type": "boolean"},
            "run_name": {
              "type": "string",
              "description": "Short run name using letters, numbers, dots, dashes, or underscores.",
            },
          },
          "required": [
            "num_envs",
            "max_iterations",
            "learning_rate",
            "seed",
            "video",
            "run_name",
          ],
          "additionalProperties": False,
        },
        self.runtime.configure_training_draft,
      ),
      "validate_training_draft": ToolDefinition(
        "validate_training_draft",
        "Validate the selected task and training draft and produce the exact mjlab CLI command. This does not launch training.",
        _empty_parameters(),
        self.runtime.validate_training_draft,
      ),
      "list_policy_checkpoints": ToolDefinition(
        "list_policy_checkpoints",
        "List RSL-RL policy checkpoints inside the configured allowlisted mjlab log roots.",
        {
          "type": "object",
          "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 250}},
          "required": ["limit"],
          "additionalProperties": False,
        },
        self.runtime.list_checkpoints,
      ),
      "load_policy_checkpoint": ToolDefinition(
        "load_policy_checkpoint",
        "Load a compatible listed policy checkpoint by ID, name, run name, or 'latest'.",
        _string_argument("checkpoint", "Checkpoint ID/name/run, or the literal 'latest'."),
        self.runtime.load_checkpoint,
      ),
      "reset_mjlab_environment": ToolDefinition(
        "reset_mjlab_environment",
        "Prepare the selected mjlab environment for a deterministic evaluation rollout.",
        {
          "type": "object",
          "properties": {"seed": {"type": "integer", "minimum": 0, "maximum": 2147483647}},
          "required": ["seed"],
          "additionalProperties": False,
        },
        self.runtime.reset_environment,
      ),
      "start_mjlab_simulation": ToolDefinition(
        "start_mjlab_simulation",
        "Mark the selected mjlab environment ready to execute one bounded policy rollout.",
        _empty_parameters(),
        self.runtime.start_simulation,
      ),
      "stop_mjlab_simulation": ToolDefinition(
        "stop_mjlab_simulation",
        "Stop evaluation while preserving the selected task and policy.",
        _empty_parameters(),
        self.runtime.stop_simulation,
      ),
      "inspect_simulation_state": ToolDefinition(
        "inspect_simulation_state",
        "Inspect selected task, policy, simulation status, and latest rollout metadata.",
        _empty_parameters(),
        self.runtime.inspect_simulation_state,
      ),
      "run_policy_rollout": ToolDefinition(
        "run_policy_rollout",
        "Run a bounded mjlab/RSL-RL evaluation with the selected task and compatible checkpoint.",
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
        "Retrieve a completed mjlab rollout record by ID or use 'latest'.",
        _string_argument("rollout_id", "Rollout ID returned by run_policy_rollout, or 'latest'."),
        self.runtime.retrieve_rollout_result,
      ),
      "get_episode_statistics": ToolDefinition(
        "get_episode_statistics",
        "Retrieve reward, tracking, stability, and fall statistics for a rollout.",
        _string_argument("rollout_id", "Rollout ID returned by run_policy_rollout, or 'latest'."),
        self.runtime.get_episode_statistics,
      ),
    }

  @staticmethod
  def _summary(name: str, result: Any) -> str:
    value = _jsonable(result)
    if name == "list_mjlab_tasks":
      return f"Found {len(value)} registered Unitree G1 tasks."
    if name == "select_mjlab_task":
      return f"Selected {value['id']}."
    if name == "inspect_mjlab_workspace":
      task = value.get("task")
      return f"Workspace task is {task['id']}." if task else "No mjlab task is selected."
    if name == "configure_training_draft":
      return f"Draft set to {value['num_envs']} worlds for {value['max_iterations']} iterations."
    if name == "validate_training_draft":
      return f"Training draft is {'ready' if value['ready'] else 'blocked'} for {value['task_id']}."
    if name == "list_policy_checkpoints":
      return f"Found {len(value)} allowlisted policy checkpoints."
    if name == "load_policy_checkpoint":
      return f"Loaded {value['name']} from {value['run_name']}."
    if name == "run_policy_rollout":
      return f"Completed rollout {value['id'][:8]} ({value['stats']['duration_s']:.1f} s)."
    if name == "get_episode_statistics":
      return f"Retrieved {value['steps']} policy steps and {value['falls']} falls."
    if name == "retrieve_rollout_result":
      return f"Retrieved rollout {value['id'][:8]}."
    if name == "inspect_simulation_state":
      return f"Simulation is {value['simulation_status']}."
    if isinstance(value, dict) and "status" in value:
      return f"Simulation status: {value['status']}."
    return f"{name} completed."
