from __future__ import annotations

import json
import os
from collections.abc import Callable
from importlib.util import find_spec
from typing import Any

from .simulator import ToolError, WorkshopRuntime
from .tools import SimulatorToolRegistry


SYSTEM_INSTRUCTIONS = """You are Workshop, an autonomous MuJoCo scene engineer and robot-policy evaluator.

The user gives you a goal. You decide what to inspect, which tools to call, what order to call them
in, whether a result is sufficient, and when the goal is complete. There is no prescribed workflow.
Base each decision on the user's goal, current state, and actual tool output.

Operating boundaries:
- Use only the supplied structured tools. You have no terminal, filesystem, training, code-editing,
  reward-tuning, or unrestricted execution access.
- Match actions exactly to the user's requested scope. For inspect, explain, or status goals, use
  read-only tools only. Call run_rollout only when the user explicitly asks to evaluate a policy.
- Scene construction and policy evaluation are separate modes. For requests such as spawning,
  moving, removing, or simulating objects, use scene tools and do not load policy environments or
  checkpoints. For policy evaluation requests, use evaluation tools and do not rewrite the scene.

Interactive scene conventions:
- The scene is persistent across requests. Use inspect_scene when the request depends on what is
  already present or refers to an existing object.
- Coordinates are meters in MuJoCo world space: +x is forward, +y is left, and +z is up. A robot
  z position is its ground level. A primitive position is its center, so an object sitting on the
  floor needs z equal to half its height.
- Build all requested objects before opening the native viewer. If the viewer is closed after the
  requested edits, open it so the user can interact with the result.
- Leave physics paused unless the user explicitly asks to play, simulate, step, push, or apply a
  force. Structural scene edits reset simulation time.
- Never clear a scene, remove an object, start physics, or apply a force unless requested.

Policy evaluation conventions:
- Before a rollout, use the tools to establish a valid environment, compatible checkpoint, reset,
  and running simulation. These are simulator preconditions, not a mandatory plan for every goal.
- After a rollout, retrieve the evidence needed for the report and stop the simulation.
- Treat tool errors as observations: inspect or choose a different safe action instead of blindly
  repeating the same failed call.
- Never repeat a successful tool call with identical arguments. Stop as soon as the user's goal is
  answered; do not expand the task on your own.
- Never claim to have run, loaded, measured, or visually observed something unless tool evidence
  supports it. The current MVP diagnosis is metric-based even when a saved video is available.
- Never launch training or claim a configuration was changed.
- Respect the execution budget included with the user's goal. Stop when the goal is answered, the
  evidence is sufficient, or the budget is exhausted.
- Leave the simulation stopped after completing rollout work.

In the final response, state what changed or what was measured, name important scene object IDs or
metrics, and identify limitations or unresolved errors. Do not dump raw JSON or expose hidden
reasoning; provide a concise human-readable report.
"""


class AgentConfigurationError(ToolError):
  """Raised when the LLM-only agent is missing required runtime configuration."""


def _bounded_env_int(name: str, default: int, minimum: int, maximum: int) -> int:
  raw = os.getenv(name)
  if raw is None:
    return default
  try:
    value = int(raw)
  except ValueError as error:
    raise AgentConfigurationError(f"{name} must be an integer.") from error
  if not minimum <= value <= maximum:
    raise AgentConfigurationError(f"{name} must be between {minimum} and {maximum}.")
  return value


class WorkshopAgent:
  """LLM-controlled loop over bounded interactive-scene and evaluation tools.

  Production uses either a local Transformers model or the OpenAI Responses API.
  Tests may inject a response creator that behaves like the API, keeping
  deterministic orchestration out of the runtime application.
  """

  def __init__(
    self,
    runtime: WorkshopRuntime,
    tools: SimulatorToolRegistry,
    *,
    response_create: Callable[..., Any] | None = None,
    model_name: str | None = None,
  ) -> None:
    self.runtime = runtime
    self.tools = tools
    requested_provider = os.getenv("WORKSHOP_AGENT_PROVIDER", "local").lower()
    if response_create is not None:
      requested_provider = "eval"
    if requested_provider not in {"local", "openai", "eval"}:
      raise AgentConfigurationError(
        "WORKSHOP_AGENT_PROVIDER must be 'local' or 'openai'."
      )
    self.backend_name = "openai" if requested_provider in {"openai", "eval"} else "local"
    self.model_name = model_name or (
      os.getenv("WORKSHOP_OPENAI_MODEL", "gpt-5.6")
      if self.backend_name == "openai"
      else os.getenv("WORKSHOP_LOCAL_MODEL", "unsloth/Qwen3-1.7B-bnb-4bit")
    )
    self.reasoning_effort = os.getenv("WORKSHOP_OPENAI_REASONING_EFFORT", "medium")
    self.max_model_turns = _bounded_env_int("WORKSHOP_AGENT_MAX_MODEL_TURNS", 20, 1, 64)
    self.max_tool_calls = _bounded_env_int("WORKSHOP_AGENT_MAX_TOOL_CALLS", 24, 1, 128)
    self.max_rollouts = _bounded_env_int("WORKSHOP_AGENT_MAX_ROLLOUTS", 3, 1, 12)
    self._response_create = response_create
    self._client: Any | None = None

  @property
  def configured(self) -> bool:
    if self._response_create is not None:
      return True
    if self.backend_name == "local":
      return find_spec("torch") is not None and find_spec("transformers") is not None
    return bool(os.getenv("OPENAI_API_KEY"))

  def chat(self, prompt: str) -> str:
    self.tools.begin_trace()
    if not self.configured:
      if self.backend_name == "local":
        raise AgentConfigurationError(
          "The local LLM requires the 'torch' and 'transformers' packages. "
          "Install Workshop's local-model dependencies; there is no scripted fallback."
        )
      raise AgentConfigurationError(
        "The OpenAI provider requires OPENAI_API_KEY. Configure the key, then restart the API; "
        "there is no scripted fallback."
      )
    return self._run_agent_loop(prompt)

  def _create_response(self, **kwargs: Any) -> Any:
    if self._response_create is not None:
      return self._response_create(**kwargs)
    if self._client is None:
      if self.backend_name == "local":
        from .local_model import LocalTransformersResponses

        self._client = LocalTransformersResponses(self.model_name)
      else:
        from openai import OpenAI

        self._client = OpenAI()
    if self.backend_name == "local":
      return self._client.create(**kwargs)
    return self._client.responses.create(**kwargs)

  def _run_agent_loop(self, prompt: str) -> str:
    input_items: list[Any] = [
      {
        "role": "user",
        "content": (
          f"Goal:\n{prompt}\n\n"
          "Execution budget enforced by the application:\n"
          f"- at most {self.max_tool_calls} simulator tool calls\n"
          f"- at most {self.max_rollouts} rollouts\n"
          "Choose actions dynamically and finish with an evidence-backed answer."
        ),
      }
    ]
    tool_calls_used = 0
    rollouts_used = 0
    last_successful_fingerprint: str | None = None
    final_only = False

    for _ in range(self.max_model_turns):
      response = self._create_response(
        model=self.model_name,
        instructions=SYSTEM_INSTRUCTIONS,
        input=input_items,
        tools=self.tools.openai_tools,
        tool_choice="none" if final_only else "auto",
        parallel_tool_calls=False,
        reasoning={"effort": self.reasoning_effort},
        max_output_tokens=2_000,
        store=False,
      )
      input_items.extend(response.output)
      calls = [item for item in response.output if item.type == "function_call"]
      if not calls:
        text = response.output_text.strip()
        return text or "The goal ended without a model-generated report."

      for call in calls:
        tool_calls_used += 1
        if tool_calls_used > self.max_tool_calls:
          output = self._budget_error(
            f"Tool-call budget exhausted ({self.max_tool_calls}). Summarize the available evidence."
          )
          final_only = True
        elif call.name == "run_rollout" and rollouts_used >= self.max_rollouts:
          output = json.dumps(
            {
              "error": f"Rollout budget exhausted ({self.max_rollouts}).",
              "recoverable": False,
              "instruction": (
                "Do not request another rollout. You may inspect existing results, stop the "
                "simulation, and return the final report."
              ),
            },
            separators=(",", ":"),
          )
        else:
          try:
            arguments = json.loads(call.arguments)
            fingerprint = f"{call.name}:{json.dumps(arguments, sort_keys=True, separators=(',', ':'))}"
            if fingerprint == last_successful_fingerprint:
              output = json.dumps(
                {
                  "error": "This identical tool call already succeeded in this request.",
                  "recoverable": True,
                  "instruction": "Use the result already in context or choose a different action.",
                },
                separators=(",", ":"),
              )
            else:
              if self.backend_name == "local" and hasattr(self._client, "prepare_for_tool"):
                self._client.prepare_for_tool(call.name)
              output = self.tools.execute_json(call.name, arguments)
              last_successful_fingerprint = fingerprint
              if call.name == "run_rollout":
                rollouts_used += 1
          except (json.JSONDecodeError, ToolError) as error:
            output = json.dumps(
              {
                "error": str(error),
                "recoverable": True,
                "instruction": "Use this observation to choose a different safe action.",
              },
              separators=(",", ":"),
            )
        input_items.append(
          {"type": "function_call_output", "call_id": call.call_id, "output": output}
        )

      if tool_calls_used >= self.max_tool_calls:
        final_only = True

    raise ToolError(
      f"The model did not finish within {self.max_model_turns} response turns. "
      "No scripted workflow was substituted."
    )

  @staticmethod
  def _budget_error(message: str) -> str:
    return json.dumps(
      {"error": message, "recoverable": False, "instruction": "Return the final report now."},
      separators=(",", ":"),
    )
