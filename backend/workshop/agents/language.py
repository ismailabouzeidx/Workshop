"""LangChain policy and validated tool adapters to the existing environment."""

import asyncio
import time
from contextlib import suppress

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict

from ..actions import CancelAction, MoveJoints
from ..contracts import Command
from ..training.models import JobRequest, TrainingRequest
from .models import DiscoverRequest, SimulateRequest, Stage, ToolDiscovery
from .runtime import RunCancelled
from .tools import (
    ALL_TOOL_CONTRACTS,
    ASSET_CONTRACTS,
    EXTENSION_CONTRACTS,
    LANGUAGE_CONTRACTS,
    TOOL_CONTRACTS,
    TOOL_GROUPS,
    TRAINING_CONTRACTS,
)

SYSTEM_PROMPT = """You operate a robotics simulation through Workshop's harness.
First discover_tools. Observe before interactive movements. Use only discovered capabilities.
The harness already binds the selected entity instance. An instance such as go2_1 is
not a spawnable asset name. To answer which robots can be spawned, call list_robots
in the robots group and use its returned asset IDs and titles. Discovery describes
tools, not the installed robot catalog. Never present the selected instance as that catalog.
observe and list_training_runs take exactly {}: never add robot or entity_id arguments.
discover_tools({}) loads core tools. Use discover_tools with group='world', 'robots',
'cameras', 'training' or 'assets' to load a focused group. Only that group is bound at once.
Discovery can be repeated. Inspect its schemas before acting. Do not invent tools or fields.
World edits require the returned scene_version. They reset all objects to saved poses.
Use returned version/episode for the next operation. spawn_robot selects the new robot.
select_robot can bind an existing entity_id; select 'world' before removing your selected robot.
start_training accepts task, environment, algorithm, rollout_steps, minibatch_size,
learning_rate, iterations, num_envs and seed. The robot is bound by selection, not an argument.
Use list_training_tasks and validate_training before a new robot/environment/task combination.
Only PPO is supported. task='stairs' needs stairs terrain; no silent flat-ground substitute.
To inspect previous training, call list_training_runs({}) first to obtain actual job UUIDs.
training_status and cancel_training require a UUID returned by start_training or
list_training_runs. Never invent job IDs. observe reads the editor, not saved training evidence.
Translate the user's task into tool calls; do not substitute a fixed workflow.
Read named joints, held targets, source limits, units and scene/episode identity from tools.
Use simulate when settling or advancing dynamics is needed. Physics pauses between tool calls.
move_joints accepts absolute radians, validates limits, waits for measured completion, and pauses.
Use conservative small joint changes. Observe and report physical evidence, including failures.
Make one tool call per turn. Never invent tools, contacts, motions, or task success.
If discovered, start_training trains the selected Go2 or Go1 with mjlab/RSL-RL PPO.
It copies scene terrain and static obstacles; other robots/movable props/cameras are excluded
in the receipt. Use defaults unless the user requests another configuration.
Training runs independently. Start it, read training_status once, then report its job ID and
actual state. Do not poll repeatedly or simulate waiting. The native Training tab monitors it.
After starting training, observe and simulate cannot show its progress: they inspect the editor.
Read training_status at most once and finish this model turn. Do not wait for learning to finish.
Never claim walking learned until evaluation.passed is true. Finished jobs can still fail that gate.
The assets group supports genuine Blender authoring. Write authoring_code using bpy,
seed and seeded random. authoring_code ONLY builds Blender mesh objects. Workshop tools
such as validate_environment and load_environment are separate JSON tool calls afterwards;
they are NOT Python functions available inside Blender. Never call them in authoring_code.
Use the provided seed, never replace it with a fixed training seed. Generate solids and a floor.
Choose spawn_points
with free space around robot roots (typical z=.55 above a z=0 floor). Use seed to vary
physical geometry for distinct training/evaluation layouts. After generation returns ready,
validate_environment for each seed, then load_environment with current scene_version.
Loading replaces static props/terrain, preserving robots at the validated spawn points.
Generation is an external job, never a physics action. Failed generation is not a created world.
No shell/network/host files are available to authoring code. Do not claim collision-aware planning.
RGB-D cameras can be created/captured using the cameras group; a text-only model cannot
see their pixels. Continuous demonstration recording, grasping, IK and motion planning
are not implemented. Camera and scene tools do not imply those capabilities.
If the task needs an unavailable capability, explain that limitation and stop.
End with a concise result grounded in tool observations. Your statement is a model response,
not an independent certification that the user's entire task succeeded.
"""


class EmptyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LanguageTools:
    def __init__(self, runtime):
        self.runtime = runtime
        self.discovered = False
        self.started_training = False
        self.read_training_status = False
        self.group = "core"

    def available_names(self):
        if not self.discovered:
            return {"discover_tools"}
        if self.started_training:
            # Starting a background job hands off ownership. This model turn
            # can inspect the receipt once, then finish; later prompts can
            # inspect/cancel existing jobs. Never poll the editor to wait for RL.
            return set() if self.read_training_status else {"training_status"}
        if self.group != "core":
            return {"discover_tools", "observe", *(t.name for t in self.group_contracts())}
        caps = self.runtime.environment.capabilities(self.runtime.selected_id)
        return {
            "discover_tools",
            "simulate",
            *caps.tools,
            *(t.name for t in self.training_contracts()),
        }

    def group_contracts(self):
        contracts = TOOL_GROUPS.get(self.group, ())
        snapshot = self.runtime.environment.observe()
        if self.group == "assets":
            if self.runtime.environments is None:
                return ()
            if not self.runtime.environments.available()[0]:
                return tuple(t for t in contracts if t.name != "generate_environment")
        if self.group == "cameras" and not snapshot.device.startswith("cuda:"):
            return tuple(t for t in contracts if t.name == "list_cameras")
        if self.group == "training":
            entity = next(
                (e for e in snapshot.scene.entities if e.id == self.runtime.selected_id), None
            )
            if not entity or entity.asset_id not in ("unitree_go1", "unitree_go2"):
                return tuple(t for t in contracts if t.name == "list_training_tasks")
            return (
                tuple(
                    t for t in contracts if t.name in ("list_training_tasks", "validate_training")
                )
                + self.training_contracts()
            )
        return contracts

    def training_contracts(self):
        snapshot = self.runtime.environment.observe()
        entity = next(
            (e for e in snapshot.scene.entities if e.id == self.runtime.selected_id),
            None,
        )
        return (
            TRAINING_CONTRACTS
            if (
                self.runtime.training is not None
                and entity
                and entity.asset_id in ("unitree_go2", "unitree_go1")
                and snapshot.backend == "mjlab"
                and snapshot.device.startswith("cuda:")
            )
            else ()
        )

    def _append(self, name, arguments):
        with self.runtime._lock:
            record = self.runtime._run
            stage = Stage(
                key=f"tool-{len(record.stages) + 1}",
                title=name,
                status="running",
                arguments=arguments,
            )
            self.runtime._run = record.model_copy(update={"stages": (*record.stages, stage)})
        return stage.key

    async def invoke(self, name, arguments):
        key = self._append(name, arguments)
        return await asyncio.to_thread(self._invoke_recorded, name, arguments, key)

    def _invoke_recorded(self, name, arguments, key):
        # An accepted scene compile completes even if the graph is cancelled.
        # Record its actual receipt on this worker before the async await can
        # discard the result, so Stop cannot erase a completed world mutation.
        try:
            result = self._invoke(name, arguments, key)
            action = result.get("action") if name == "move_joints" else None
            status = action["status"] if action else "succeeded"
            self.runtime._stage(key, status=status, result=result)
            return result
        except Exception as error:
            self.runtime._stage(
                key,
                status="cancelled" if isinstance(error, RunCancelled) else "failed",
                message=str(error),
            )
            raise

    def _invoke(self, name, arguments, key):
        snapshot = self.runtime._observe()
        if name not in self.available_names():
            raise ValueError("Tool is not discovered or supported by this robot.")
        if name == "discover_tools":
            request = DiscoverRequest.model_validate(arguments)
            self.group = request.group
            caps = self.runtime.environment.capabilities(self.runtime.selected_id)
            contracts = (
                (
                    tuple(t for t in TOOL_CONTRACTS if t.name in caps.tools)
                    + LANGUAGE_CONTRACTS
                    + self.training_contracts()
                )
                if self.group == "core"
                else (
                    tuple(
                        t
                        for t in (*TOOL_CONTRACTS, *LANGUAGE_CONTRACTS)
                        if t.name in ("observe", "discover_tools")
                    )
                    + self.group_contracts()
                )
            )
            self.discovered = True
            self.runtime._stage(
                key, message=f"{len(contracts)} tools · {len(caps.joints)} joint limits"
            )
            return ToolDiscovery.model_validate(
                {
                    "entity_id": caps.entity_id,
                    "scene_id": snapshot.scene.id,
                    "scene_version": snapshot.scene.version,
                    "episode": snapshot.episode,
                    "groups": ("core", "world", "robots", "cameras", "training")
                    + (("assets",) if self.runtime.environments is not None else ()),
                    "units": "meters; Z-up; quaternion wxyz; joints rad and rad/s",
                    "capabilities": caps.model_dump(mode="json"),
                    "tools": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "input_schema": t.input_schema(),
                        }
                        for t in contracts
                    ],
                    "movement_adapter": "Waits for measured completion, then pauses physics. "
                    "Returns a snapshot; the trace retains completion measurements.",
                }
            ).model_dump(mode="json")
        if name in {t.name for t in ASSET_CONTRACTS}:
            from .asset_tools import invoke_assets

            result = invoke_assets(self.runtime, name, arguments)
            if name == "generate_environment" and result["status"] != "ready":
                self.runtime._stage(key, status="failed", result=result)
                raise RuntimeError(result["message"])
            return result
        if name in {t.name for t in EXTENSION_CONTRACTS}:
            from .world_tools import invoke_extension

            return invoke_extension(self.runtime, name, arguments)
        if name in {t.name for t in TRAINING_CONTRACTS}:
            record = self.runtime.snapshot()
            if name == "start_training":
                request = TrainingRequest.model_validate(arguments)
                job = self.runtime.training.start(
                    request, snapshot, self.runtime.selected_id, record.id
                )
                self.runtime._owned_training = job.id
                self.started_training = True
            elif name == "list_training_runs":
                EmptyRequest.model_validate(arguments)
                jobs = [
                    j.model_dump(
                        mode="json",
                        exclude={
                            "training_scene": {"entities": {"__all__": {"mesh"}}},
                            "evaluation_scene": {"entities": {"__all__": {"mesh"}}},
                        },
                    )
                    for j in self.runtime.training.jobs()
                    if j.scene_id == snapshot.scene.id and j.entity_id == self.runtime.selected_id
                ]
                return {"jobs": jobs}
            else:
                request = JobRequest.model_validate(arguments)
                job = self.runtime.training.get(request.job_id)
                if job.scene_id != snapshot.scene.id or job.entity_id != self.runtime.selected_id:
                    raise ValueError("Training job belongs to another selected robot or world.")
                if name == "cancel_training":
                    job = self.runtime.training.cancel(job.id)
                if name == "training_status" and self.started_training:
                    self.read_training_status = True
            self.runtime._stage(
                key, message=f"{job.status} · iteration {job.iteration}/{job.request.iterations}"
            )
            return job.model_dump(
                mode="json",
                exclude={
                    "training_scene": {"entities": {"__all__": {"mesh"}}},
                    "evaluation_scene": {"entities": {"__all__": {"mesh"}}},
                },
            )
        if name == "observe":
            EmptyRequest.model_validate(arguments)
        elif name == "simulate":
            request = SimulateRequest.model_validate(arguments)
            if snapshot.action and snapshot.action.active:
                raise ValueError("Finish or cancel the active movement first.")
            start = self.runtime._submit(Command.PLAY)
            self.runtime._wait(lambda s: s.time >= start.time + request.seconds)
            snapshot = self.runtime._submit(Command.PAUSE)
        elif name == "move_joints":
            request = MoveJoints.model_validate(arguments)
            self.runtime._validate_identity(snapshot, request)
            if request.entity_id != self.runtime.selected_id:
                raise ValueError("This run can move only its selected robot.")
            accepted = self.runtime._submit(request)
            self.runtime._owned_action = accepted.action.id
            self.runtime._stage(key, action=accepted.action)
            self.runtime._submit(Command.PLAY)

            def completed(state):
                action = state.action
                if action is None or action.id != self.runtime._owned_action:
                    raise RuntimeError("Another client replaced the task's movement.")
                self.runtime._stage(key, action=action)
                return not action.active

            finished = self.runtime._wait(completed, timeout=40)
            self.runtime._stage(
                key, action=finished.action, observation=self.runtime._evidence(finished)
            )
            snapshot = self.runtime._submit(Command.PAUSE)
        elif name == "cancel_action":
            request = CancelAction.model_validate(arguments)
            if request.action_id != self.runtime._owned_action:
                raise ValueError("This task can cancel only its own movement.")
            snapshot = self.runtime._submit(request)
        else:
            raise ValueError("No implementation for this tool.")
        if name != "move_joints":
            self.runtime._stage(key, observation=self.runtime._evidence(snapshot))
        self.runtime._stage(
            key,
            message=(snapshot.action.message if name == "move_joints" else None)
            or f"Step {snapshot.steps} · {snapshot.time:.3f} s",
        )
        from .asset_tools import compact_snapshot

        return compact_snapshot(snapshot)

    def bindings(self):
        return [self._binding(contract) for contract in ALL_TOOL_CONTRACTS]

    def _binding(self, contract):
        async def call(**arguments):
            return await self.invoke(contract.name, arguments)

        description = contract.description
        if contract.name == "move_joints":
            description += " This language adapter waits for physical completion and pauses."
        return StructuredTool.from_function(
            coroutine=call,
            name=contract.name,
            description=description,
            args_schema=contract.input_schema(),
        )


class CapabilityGate(AgentMiddleware):
    """Filter bindings after discovery and reject unsupported or parallel operations."""

    def __init__(self, toolkit):
        self.toolkit = toolkit

    async def awrap_model_call(self, request, handler):
        self.toolkit.runtime._observe()
        failed = next(
            (
                s
                for s in self.toolkit.runtime.snapshot().stages
                if s.status == "failed" and s.result is None
            ),
            None,
        )
        if failed:
            raise RuntimeError(failed.message)
        allowed = self.toolkit.available_names()
        tools = [tool for tool in request.tools if tool.name in allowed]
        return await handler(request.override(tools=tools))

    async def aafter_model(self, state, runtime):
        self.toolkit.runtime._observe()
        calls = getattr(state["messages"][-1], "tool_calls", ())
        if len(calls) > 1:
            raise ValueError(
                "Model returned parallel tools. This environment requires one at a time."
            )
        if any(call["name"] not in self.toolkit.available_names() for call in calls):
            raise ValueError("Model requested an undiscovered or unsupported tool.")


async def execute_language(runtime):
    toolkit = LanguageTools(runtime)
    model = runtime._model_factory() if runtime._model_factory else runtime._connection.build()
    graph = create_agent(
        model=model,
        tools=toolkit.bindings(),
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            CapabilityGate(toolkit),
            ModelCallLimitMiddleware(run_limit=24, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=32, exit_behavior="error"),
        ],
        # No checkpoints or retries: accepted physical operations must not replay.
    )
    request = runtime.snapshot().request
    task = asyncio.create_task(
        graph.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Selected entity instance: {request.entity_id}\n"
                        f"Task: {request.prompt}",
                    }
                ]
            },
            config={"recursion_limit": 160},
        )
    )
    deadline = time.monotonic() + 900
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.05)
            runtime._observe()
            if time.monotonic() >= deadline:
                raise TimeoutError("Language task exceeded its 900 second wall-clock limit.")
        result = await task
        runtime._observe()
        response = result["messages"][-1].text[:8000]
        with runtime._lock:
            runtime._run = runtime._run.model_copy(update={"model_response": response})
        count = sum(
            s.action is not None and s.action.status == "succeeded"
            for s in runtime.snapshot().stages
        )
        failures = sum(
            s.action is not None and s.action.status != "succeeded"
            for s in runtime.snapshot().stages
        )
        if runtime._owned_training is not None:
            job = runtime.training.get(runtime._owned_training)
            return (
                f"{len(runtime.snapshot().stages)} tool calls · "
                f"Submitted training {str(job.id)[:8]}. Follow the Training tab."
            )
        return (
            f"{len(runtime.snapshot().stages)} tool calls · {count} physical movements verified."
            + (
                f" {failures} movement{'s' if failures != 1 else ''} did not succeed."
                if failures
                else ""
            )
        )
    except Exception as error:
        import httpx
        from ollama import ResponseError
        from openrouter.errors import OpenRouterError, ResponseValidationError

        if isinstance(error, ResponseValidationError):
            raise RuntimeError(
                "OpenRouter returned an invalid response. Try another model."
            ) from None
        if isinstance(error, OpenRouterError):
            raise RuntimeError(
                f"OpenRouter request failed (HTTP {error.status_code}). "
                "Check the API key, credit balance, model ID and tool support in Model setup."
            ) from None

        if isinstance(error, (ResponseError, httpx.HTTPError, ConnectionError)):
            raise RuntimeError(
                f"{runtime._connection.label} connection failed ({type(error).__name__}). "
                "Check Model setup and server availability, then retry."
            ) from None
        raise
    finally:
        if not task.done():
            runtime._cancel.set()
            task.cancel()
        # A cancellation/episode change can race with the graph finishing. Always
        # retrieve its result so failed tool tasks cannot leak an unhandled error.
        with suppress(asyncio.CancelledError, Exception):
            await task
        client = getattr(model, "_async_client", None)
        if client:
            await client.close()
        client = getattr(model, "_client", None)
        if client:
            client.close()
