from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from workshop.agent import AgentConfigurationError, WorkshopAgent
from workshop.local_model import LocalTransformersResponses
from workshop.simulator import ToolError, WorkshopRuntime
from workshop.tools import SimulatorToolRegistry


def make_demo(tmp_path):
  runtime = WorkshopRuntime(backend_mode="demo", data_dir=tmp_path)
  tools = SimulatorToolRegistry(runtime)
  return runtime, tools


class EvalResponses:
  """Deterministic model double for evaluation; never used by the application."""

  def __init__(self, calls, final_text="Evaluation complete from model-selected evidence."):
    self.calls = list(calls)
    self.final_text = final_text
    self.requests = []
    self.index = 0

  def create(self, **request):
    self.requests.append(request)
    if request["tool_choice"] == "none" or self.index >= len(self.calls):
      return SimpleNamespace(output=[], output_text=self.final_text)
    name, arguments = self.calls[self.index]
    self.index += 1
    item = SimpleNamespace(
      type="function_call",
      name=name,
      arguments=json.dumps(arguments),
      call_id=f"eval-call-{self.index}",
    )
    return SimpleNamespace(output=[item], output_text="")


def test_tool_surface_is_bounded_to_scenes_and_evaluation(tmp_path):
  _, tools = make_demo(tmp_path)
  names = {definition.name for definition in tools.definitions}
  assert names == {
    "apply_scene_force",
    "clear_scene",
    "close_scene_viewer",
    "list_environments",
    "load_environment",
    "reset_environment",
    "start_simulation",
    "stop_simulation",
    "inspect_simulation_state",
    "list_checkpoints",
    "load_checkpoint",
    "run_rollout",
    "retrieve_rollout_result",
    "get_episode_statistics",
    "inspect_scene",
    "open_scene_viewer",
    "pause_scene",
    "play_scene",
    "remove_scene_object",
    "reset_scene",
    "set_scene_object_pose",
    "spawn_primitive",
    "spawn_robot",
    "spawn_stairs",
    "step_scene",
  }
  assert not any("train" in name or "config" in name or "code" in name for name in names)


def test_memory_scene_round_trip(tmp_path):
  runtime, _ = make_demo(tmp_path)
  scene = runtime.scene

  robot = scene.spawn_robot("g1", 0, 0, 0, 0)
  cube = scene.spawn_primitive("red cube", "cube", 1, 0, 0.15, 0.3, 0.3, 0.3, 0, "red", True)
  stairs = scene.spawn_stairs("stairs", 1.5, 0, 0, 0, 5, 1.2, 0.15, 0.25, "gray")
  opened = scene.open_scene_viewer()
  stepped = scene.step_scene(10)

  assert robot.id == "g1"
  assert cube.id == "red_cube"
  assert stairs.details["steps"] == 5
  assert opened.viewer_running
  assert stepped.simulation_time_s == pytest.approx(0.02)
  assert len(scene.inspect_scene().objects) == 3

  scene.remove_scene_object("red_cube")
  assert [item.id for item in scene.inspect_scene().objects] == ["g1", "stairs"]
  assert scene.clear_scene().objects == []


def test_tool_registry_enforces_json_schema_for_local_models(tmp_path):
  _, tools = make_demo(tmp_path)

  with pytest.raises(ToolError, match="unexpected argument.*environment_id"):
    tools.execute("list_environments", {"environment_id": "flat_velocity"})
  with pytest.raises(ToolError, match="must be a JSON integer"):
    tools.execute("list_checkpoints", {"limit": "12"})


def test_demo_runtime_rollout_round_trip(tmp_path):
  runtime, _ = make_demo(tmp_path)
  environment = runtime.load_environment("Mjlab-Velocity-Flat-Unitree-G1")
  checkpoint = runtime.load_checkpoint("latest")
  runtime.reset_environment(seed=7)
  runtime.start_simulation()
  rollout = runtime.run_rollout(duration_s=0.5, render_video=False, seed=7)

  assert environment.robot == "Unitree G1"
  assert checkpoint.id == "demo_g1_policy_v1"
  assert rollout.status == "complete"
  assert rollout.stats.duration_s == 0.5
  assert rollout.stats.falls == 0
  assert rollout.video_url is None
  assert runtime.retrieve_rollout_result(rollout.id).id == rollout.id
  assert runtime.get_episode_statistics("latest").steps == 25
  assert (tmp_path / "rollouts" / rollout.id / "result.json").is_file()


def test_agent_executes_the_models_tool_choices(tmp_path):
  runtime, tools = make_demo(tmp_path)
  model = EvalResponses(
    [
      ("inspect_simulation_state", {}),
      ("list_checkpoints", {"limit": 12}),
      ("list_environments", {}),
      ("load_environment", {"environment_id": "Mjlab-Velocity-Flat-Unitree-G1"}),
      ("load_checkpoint", {"checkpoint": "demo_g1_policy_v1"}),
      ("reset_environment", {"seed": 7}),
      ("start_simulation", {}),
      ("run_rollout", {"duration_s": 0.5, "render_video": False, "seed": 7}),
      ("get_episode_statistics", {"rollout_id": "latest"}),
      ("stop_simulation", {}),
    ],
    final_text="The model selected the rollout and found zero falls.",
  )
  agent = WorkshopAgent(
    runtime,
    tools,
    response_create=model.create,
    model_name="workshop-eval-model",
  )

  reply = agent.chat("Run the latest G1 policy for 0.5 seconds and tell me what happened")
  names = [event.tool for event in tools.trace()]

  assert names == [
    "inspect_simulation_state",
    "list_checkpoints",
    "list_environments",
    "load_environment",
    "load_checkpoint",
    "reset_environment",
    "start_simulation",
    "run_rollout",
    "get_episode_statistics",
    "stop_simulation",
  ]
  assert reply == "The model selected the rollout and found zero falls."
  assert model.requests[0]["model"] == "workshop-eval-model"
  assert model.requests[0]["tool_choice"] == "auto"
  assert "Choose actions dynamically" in model.requests[0]["input"][0]["content"]
  assert runtime.state(agent.backend_name).simulation_status == "ready"


def test_agent_executes_model_selected_scene_construction(tmp_path):
  runtime, tools = make_demo(tmp_path)
  model = EvalResponses(
    [
      ("inspect_scene", {}),
      ("spawn_robot", {"name": "g1", "x": 0, "y": 0, "z": 0, "yaw_deg": 0}),
      (
        "spawn_primitive",
        {
          "name": "red cube",
          "shape": "cube",
          "x": 1,
          "y": 0,
          "z": 0.15,
          "size_x": 0.3,
          "size_y": 0.3,
          "size_z": 0.3,
          "yaw_deg": 0,
          "color": "red",
          "dynamic": True,
        },
      ),
      ("open_scene_viewer", {}),
    ],
    final_text="Spawned G1 and red_cube, then opened the viewer.",
  )
  agent = WorkshopAgent(runtime, tools, response_create=model.create, model_name="eval-model")

  reply = agent.chat("Spawn a G1 and a red cube one meter in front of it")

  assert reply.startswith("Spawned G1")
  assert [event.tool for event in tools.trace()] == [
    "inspect_scene",
    "spawn_robot",
    "spawn_primitive",
    "open_scene_viewer",
  ]
  scene = runtime.scene.state
  assert [item.id for item in scene.objects] == ["g1", "red_cube"]
  assert scene.viewer_running
  assert runtime.state().environment_id is None


def test_agent_has_no_scripted_fallback_without_api_key(tmp_path, monkeypatch):
  monkeypatch.setenv("WORKSHOP_AGENT_PROVIDER", "openai")
  monkeypatch.delenv("OPENAI_API_KEY", raising=False)
  runtime, tools = make_demo(tmp_path)
  agent = WorkshopAgent(runtime, tools)

  assert agent.backend_name == "openai"
  assert not agent.configured
  with pytest.raises(AgentConfigurationError, match="no scripted fallback"):
    agent.chat("List environments")
  assert tools.trace() == []


def test_local_provider_is_the_default_free_agent(tmp_path, monkeypatch):
  monkeypatch.delenv("WORKSHOP_AGENT_PROVIDER", raising=False)
  runtime, tools = make_demo(tmp_path)
  agent = WorkshopAgent(runtime, tools)

  assert agent.backend_name == "local"
  assert agent.model_name == "unsloth/Qwen3-1.7B-bnb-4bit"
  assert agent.configured


def test_local_qwen_tool_call_parser():
  calls = LocalTransformersResponses._parse_tool_calls(
    '<tool_call>{"name":"list_checkpoints","arguments":{"limit":12}}</tool_call>'
  )

  assert len(calls) == 1
  assert calls[0].name == "list_checkpoints"
  assert json.loads(calls[0].arguments) == {"limit": 12}


def test_application_budget_forces_the_model_to_finish(tmp_path, monkeypatch):
  monkeypatch.setenv("WORKSHOP_AGENT_MAX_TOOL_CALLS", "1")
  runtime, tools = make_demo(tmp_path)
  model = EvalResponses(
    [
      ("inspect_simulation_state", {}),
      ("list_environments", {}),
    ],
    final_text="I stopped because the application budget was reached.",
  )
  agent = WorkshopAgent(runtime, tools, response_create=model.create, model_name="eval-model")

  reply = agent.chat("Inspect the lab")

  assert reply == "I stopped because the application budget was reached."
  assert [event.tool for event in tools.trace()] == ["inspect_simulation_state"]
  assert model.requests[-1]["tool_choice"] == "none"


def test_identical_successful_tool_call_is_not_executed_twice(tmp_path):
  runtime, tools = make_demo(tmp_path)
  model = EvalResponses(
    [
      ("inspect_simulation_state", {}),
      ("inspect_simulation_state", {}),
    ],
    final_text="I used the existing state result.",
  )
  agent = WorkshopAgent(runtime, tools, response_create=model.create, model_name="eval-model")

  reply = agent.chat("Inspect the lab once")

  assert reply == "I used the existing state result."
  assert [event.tool for event in tools.trace()] == ["inspect_simulation_state"]


def test_rollout_budget_blocks_extra_rollout_but_allows_cleanup(tmp_path, monkeypatch):
  monkeypatch.setenv("WORKSHOP_AGENT_MAX_ROLLOUTS", "1")
  runtime, tools = make_demo(tmp_path)
  model = EvalResponses(
    [
      ("load_environment", {"environment_id": "Mjlab-Velocity-Flat-Unitree-G1"}),
      ("load_checkpoint", {"checkpoint": "latest"}),
      ("reset_environment", {"seed": 3}),
      ("start_simulation", {}),
      ("run_rollout", {"duration_s": 0.5, "render_video": False, "seed": 3}),
      ("run_rollout", {"duration_s": 0.5, "render_video": False, "seed": 4}),
      ("get_episode_statistics", {"rollout_id": "latest"}),
      ("stop_simulation", {}),
    ],
    final_text="One rollout was allowed; the second was blocked and the simulator was stopped.",
  )
  agent = WorkshopAgent(runtime, tools, response_create=model.create, model_name="eval-model")

  reply = agent.chat("Try two rollouts")
  names = [event.tool for event in tools.trace()]

  assert reply.startswith("One rollout was allowed")
  assert names.count("run_rollout") == 1
  assert names[-2:] == ["get_episode_statistics", "stop_simulation"]
  assert model.requests[-1]["tool_choice"] == "auto"


def test_unknown_checkpoint_is_rejected(tmp_path):
  runtime, _ = make_demo(tmp_path)
  runtime.load_environment("Mjlab-Velocity-Flat-Unitree-G1")
  try:
    runtime.load_checkpoint("/tmp/untrusted-policy.pt")
  except ToolError as error:
    assert "allowlisted" in str(error)
  else:
    raise AssertionError("Unlisted checkpoint path should be rejected")
