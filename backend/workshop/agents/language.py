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
from .models import SimulateRequest, Stage, ToolDiscovery
from .runtime import RunCancelled
from .tools import LANGUAGE_CONTRACTS, TOOL_CONTRACTS, TRAINING_CONTRACTS

SYSTEM_PROMPT = """You operate a robotics simulation through Workshop's harness.
First discover_tools. Observe before interactive movements. Use only discovered capabilities.
The harness already binds the selected robot. discover_tools, observe and list_training_runs
take exactly {}: never add robot or entity_id arguments to these tools.
start_training takes only iterations, num_envs and seed; never add robot or task arguments.
To inspect previous training, call list_training_runs({}) first to obtain actual job UUIDs.
training_status and cancel_training require a UUID returned by start_training or
list_training_runs. Never invent job IDs. observe reads the editor, not saved training evidence.
Translate the user's task into tool calls; do not substitute a fixed workflow.
Read named joints, held targets, source limits, units and scene/episode identity from tools.
Use simulate when settling or advancing dynamics is needed. Physics pauses between tool calls.
move_joints accepts absolute radians, validates limits, waits for measured completion, and pauses.
Use conservative small joint changes. Observe and report physical evidence, including failures.
Make one tool call per turn. Never invent tools, contacts, motions, or task success.
If discovered, start_training trains a Go2 walking policy with mjlab PPO using the harness's
configured joint-position action space. Use defaults unless the user requests another budget.
Training runs independently. Start it, read training_status once, then report its job ID and
actual state. Do not poll repeatedly or simulate waiting. The native Training tab monitors it.
After starting training, observe and simulate cannot show its progress: they inspect the editor.
Read training_status at most once and finish this model turn. Do not wait for learning to finish.
Never claim walking learned until evaluation.passed is true. Finished jobs can still fail that gate.
Grasping, IK, collision-aware planning and camera recording are not implemented.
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

    def available_names(self):
        if not self.discovered:
            return {"discover_tools"}
        if self.started_training:
            # Starting a background job hands off ownership. This model turn
            # can inspect the receipt once, then finish; later prompts can
            # inspect/cancel existing jobs. Never poll the editor to wait for RL.
            return set() if self.read_training_status else {"training_status"}
        caps = self.runtime.environment.capabilities(self.runtime.snapshot().request.entity_id)
        return {
            "discover_tools",
            "simulate",
            *caps.tools,
            *(t.name for t in self.training_contracts()),
        }

    def training_contracts(self):
        snapshot = self.runtime.environment.observe()
        entity = next(
            (
                e
                for e in snapshot.scene.entities
                if e.id == self.runtime.snapshot().request.entity_id
            ),
            None,
        )
        return (
            TRAINING_CONTRACTS
            if (
                self.runtime.training is not None
                and entity
                and entity.asset_id == "unitree_go2"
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
        try:
            result = await asyncio.to_thread(self._invoke, name, arguments, key)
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
            EmptyRequest.model_validate(arguments)
            caps = self.runtime.environment.capabilities(self.runtime.snapshot().request.entity_id)
            contracts = (
                tuple(t for t in TOOL_CONTRACTS if t.name in caps.tools)
                + LANGUAGE_CONTRACTS
                + self.training_contracts()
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
        if name in {t.name for t in TRAINING_CONTRACTS}:
            record = self.runtime.snapshot()
            if name == "start_training":
                request = TrainingRequest.model_validate(arguments)
                job = self.runtime.training.start(
                    request, snapshot, record.request.entity_id, record.id
                )
                self.runtime._owned_training = job.id
                self.started_training = True
            elif name == "list_training_runs":
                EmptyRequest.model_validate(arguments)
                jobs = [
                    j.model_dump(mode="json")
                    for j in self.runtime.training.jobs()
                    if j.scene_id == snapshot.scene.id and j.entity_id == record.request.entity_id
                ]
                return {"jobs": jobs}
            else:
                request = JobRequest.model_validate(arguments)
                job = self.runtime.training.get(request.job_id)
                if job.scene_id != snapshot.scene.id or job.entity_id != record.request.entity_id:
                    raise ValueError("Training job belongs to another selected robot or world.")
                if name == "cancel_training":
                    job = self.runtime.training.cancel(job.id)
                if name == "training_status" and self.started_training:
                    self.read_training_status = True
            self.runtime._stage(
                key, message=f"{job.status} · iteration {job.iteration}/{job.request.iterations}"
            )
            return job.model_dump(mode="json")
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
            if request.entity_id != self.runtime.snapshot().request.entity_id:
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
        return snapshot.model_dump(mode="json")

    def bindings(self):
        return [
            self._binding(contract)
            for contract in (*LANGUAGE_CONTRACTS, *TOOL_CONTRACTS, *self.training_contracts())
        ]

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
            ModelCallLimitMiddleware(run_limit=16, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=20, exit_behavior="error"),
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
                        "content": f"Selected robot: {request.entity_id}\nTask: {request.prompt}",
                    }
                ]
            },
            config={"recursion_limit": 100},
        )
    )
    deadline = time.monotonic() + 300
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.05)
            runtime._observe()
            if time.monotonic() >= deadline:
                raise TimeoutError("Language task exceeded its 300 second wall-clock limit.")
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

        if isinstance(error, (ResponseError, httpx.HTTPError, ConnectionError)):
            raise RuntimeError(
                f"Ollama connection failed ({type(error).__name__}). "
                "Start Ollama, pull the selected model, and retry."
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
