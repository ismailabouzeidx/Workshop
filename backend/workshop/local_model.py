from __future__ import annotations

import gc
import json
import os
import re
import uuid
from dataclasses import dataclass, field
from typing import Any


_THINK_PATTERN = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.DOTALL)


@dataclass
class LocalFunctionCall:
  name: str
  arguments: str
  call_id: str
  type: str = field(default="function_call", init=False)


@dataclass
class LocalResponse:
  output: list[LocalFunctionCall]
  output_text: str


class LocalTransformersResponses:
  """Small Responses-compatible adapter backed by a local Qwen model."""

  def __init__(self, model_name: str) -> None:
    self.model_name = model_name
    requested_device = os.getenv("WORKSHOP_LOCAL_DEVICE", "auto")
    if requested_device == "auto":
      import torch

      self.device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
      self.device = requested_device
    self.max_new_tokens = self._bounded_tokens()
    self._model: Any | None = None
    self._tokenizer: Any | None = None
    self._model_device = "cpu"

  def create(
    self,
    *,
    instructions: str,
    input: list[Any],
    tools: list[dict[str, Any]],
    tool_choice: str,
    **_: Any,
  ) -> LocalResponse:
    self._load()
    self._ensure_generation_device()
    messages = self._to_messages(instructions, input)
    chat_tools = self._to_chat_tools(tools) if tool_choice != "none" else None
    if tool_choice == "none":
      messages.append(
        {
          "role": "user",
          "content": "Do not call another tool. Return the final evidence-backed report now.",
        }
      )

    template_kwargs: dict[str, Any] = {
      "add_generation_prompt": True,
      "enable_thinking": False,
      "return_tensors": "pt",
      "return_dict": True,
    }
    if chat_tools:
      template_kwargs["tools"] = chat_tools
    model_inputs = self._tokenizer.apply_chat_template(messages, **template_kwargs).to(self.device)

    import torch

    with torch.inference_mode():
      generated = self._model.generate(
        **model_inputs,
        max_new_tokens=self.max_new_tokens,
        do_sample=False,
        pad_token_id=self._tokenizer.eos_token_id,
      )
    output_ids = generated[0][model_inputs["input_ids"].shape[-1]:]
    raw_text = self._tokenizer.decode(output_ids, skip_special_tokens=True).strip()
    # `parallel_tool_calls=False` means the model must observe each tool result
    # before making its next decision. Small local models sometimes emit a whole
    # speculative chain anyway; execute only the first call from that turn.
    calls = [] if tool_choice == "none" else self._parse_tool_calls(raw_text)[:1]
    clean_text = _THINK_PATTERN.sub("", raw_text)
    clean_text = _TOOL_CALL_PATTERN.sub("", clean_text).strip()
    return LocalResponse(output=calls, output_text=clean_text)

  def prepare_for_tool(self, tool_name: str) -> None:
    """Release VRAM before mjlab starts a GPU rollout."""
    if tool_name != "run_policy_rollout" or self._model is None or not self.device.startswith("cuda"):
      return
    import torch

    # A local agent and mjlab share the same GPU. Unloading is more reliable than
    # trying to move an Accelerate-dispatched 4-bit model in place, and reloads
    # are fast because the weights remain in the local Hugging Face cache.
    self._model = None
    self._model_device = "cpu"
    gc.collect()
    torch.cuda.empty_cache()

  def _load(self) -> None:
    if self._model is not None:
      return
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if self._tokenizer is None:
      self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)

    self._model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype="auto")
    self._model.eval()

  def _ensure_generation_device(self) -> None:
    if self._model_device == self.device:
      return
    self._model.to(self.device)
    self._model_device = self.device

  @staticmethod
  def _to_chat_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
      {
        "type": "function",
        "function": {
          "name": tool["name"],
          "description": tool["description"],
          "parameters": tool["parameters"],
        },
      }
      for tool in tools
    ]

  @staticmethod
  def _to_messages(instructions: str, items: list[Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": instructions}]
    call_names: dict[str, str] = {}
    index = 0
    while index < len(items):
      item = items[index]
      if isinstance(item, dict) and item.get("role") in {"user", "assistant"}:
        messages.append({"role": item["role"], "content": item.get("content", "")})
        index += 1
        continue
      if getattr(item, "type", None) == "function_call":
        tool_calls = []
        while index < len(items) and getattr(items[index], "type", None) == "function_call":
          call = items[index]
          try:
            arguments = json.loads(call.arguments)
          except json.JSONDecodeError:
            arguments = call.arguments
          call_names[call.call_id] = call.name
          tool_calls.append(
            {
              "id": call.call_id,
              "type": "function",
              "function": {"name": call.name, "arguments": arguments},
            }
          )
          index += 1
        messages.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
        continue
      if isinstance(item, dict) and item.get("type") == "function_call_output":
        call_id = item["call_id"]
        messages.append(
          {
            "role": "tool",
            "name": call_names.get(call_id, "tool"),
            "tool_call_id": call_id,
            "content": item.get("output", ""),
          }
        )
        index += 1
        continue
      index += 1
    return messages

  @staticmethod
  def _parse_tool_calls(text: str) -> list[LocalFunctionCall]:
    calls: list[LocalFunctionCall] = []
    for block in _TOOL_CALL_PATTERN.findall(text):
      try:
        payload = json.loads(block)
        name = payload["name"]
        arguments = payload.get("arguments", {})
        if not isinstance(arguments, str):
          arguments = json.dumps(arguments, separators=(",", ":"))
        calls.append(
          LocalFunctionCall(
            name=name,
            arguments=arguments,
            call_id=f"local-call-{uuid.uuid4().hex}",
          )
        )
      except (json.JSONDecodeError, KeyError, TypeError):
        continue
    return calls

  @staticmethod
  def _bounded_tokens() -> int:
    raw = os.getenv("WORKSHOP_LOCAL_MAX_NEW_TOKENS", "384")
    try:
      value = int(raw)
    except ValueError as error:
      raise ValueError("WORKSHOP_LOCAL_MAX_NEW_TOKENS must be an integer.") from error
    if not 64 <= value <= 2_048:
      raise ValueError("WORKSHOP_LOCAL_MAX_NEW_TOKENS must be between 64 and 2048.")
    return value
