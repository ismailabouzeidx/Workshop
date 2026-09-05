from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .agent import AgentConfigurationError, WorkshopAgent
from .models import ChatRequest, ChatResponse, ToolRequest, ToolResponse
from .simulator import ToolError, WorkshopRuntime
from .tools import SimulatorToolRegistry


runtime = WorkshopRuntime()
tool_registry = SimulatorToolRegistry(runtime)
agent = WorkshopAgent(runtime, tool_registry)
operation_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
  yield
  runtime.close()


app = FastAPI(
  title="Workshop API",
  version="0.4.0",
  description="Agent tools for mjlab task design, training preparation, and policy evaluation.",
  lifespan=lifespan,
)
app.add_middleware(
  CORSMiddleware,
  allow_origins=[
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    os.getenv("WORKSHOP_FRONTEND_ORIGIN", "http://localhost:3000"),
  ],
  allow_credentials=False,
  allow_methods=["GET", "POST"],
  allow_headers=["Content-Type"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
  return {
    "status": "ok",
    "version": "0.4.0",
    "workspace_mode": "mjlab",
    "simulator_backend": runtime.backend,
    "mjlab_available": runtime.mjlab_available,
    "agent_backend": agent.backend_name,
    "agent_model": agent.model_name,
    "agent_configured": agent.configured,
  }


@app.get("/api/state")
def state() -> dict[str, Any]:
  return runtime.state(
    agent.backend_name,
    agent.model_name,
    agent.configured,
  ).model_dump(mode="json")


@app.get("/api/tools")
def list_tools() -> list[dict[str, Any]]:
  return [
    {
      "name": definition.name,
      "description": definition.description,
      "parameters": definition.parameters,
    }
    for definition in tool_registry.definitions
  ]


@app.get("/api/mjlab/tasks")
def mjlab_tasks() -> list[dict[str, Any]]:
  try:
    return [task.model_dump(mode="json") for task in runtime.list_mjlab_tasks()]
  except ToolError as error:
    raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/api/mjlab/workspace")
def mjlab_workspace() -> dict[str, Any]:
  return runtime.inspect_mjlab_workspace().model_dump(mode="json")


@app.post("/api/tools/{tool_name}", response_model=ToolResponse)
async def invoke_tool(tool_name: str, request: ToolRequest) -> ToolResponse:
  async with operation_lock:
    tool_registry.begin_trace()
    try:
      result = await asyncio.to_thread(tool_registry.execute, tool_name, request.arguments)
    except ToolError as error:
      raise HTTPException(status_code=400, detail=str(error)) from error
    event = tool_registry.trace()[-1]
    return ToolResponse(result=result, event=event)


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
  async with operation_lock:
    try:
      message = await asyncio.to_thread(agent.chat, request.message)
    except AgentConfigurationError as error:
      raise HTTPException(status_code=503, detail=str(error)) from error
    except ToolError as error:
      raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
      raise HTTPException(status_code=502, detail=f"Agent request failed: {error}") from error
    events = tool_registry.trace()
    next_state = runtime.state(agent.backend_name, agent.model_name, agent.configured)
    ran_rollout = any(
      event.tool == "run_policy_rollout" and event.status == "complete" for event in events
    )
    return ChatResponse(
      message=message,
      tools=events,
      rollout=next_state.latest_rollout if ran_rollout else None,
      state=next_state,
    )


@app.get("/api/rollouts/{rollout_id}")
def get_rollout(rollout_id: str) -> dict[str, Any]:
  try:
    return runtime.retrieve_rollout_result(rollout_id).model_dump(mode="json")
  except ToolError as error:
    raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/api/rollouts/{rollout_id}/video")
def get_rollout_video(rollout_id: str) -> FileResponse:
  try:
    path = runtime.get_video_path(rollout_id)
  except ToolError as error:
    raise HTTPException(status_code=404, detail=str(error)) from error
  return FileResponse(
    path,
    media_type="video/mp4",
    filename=f"workshop-{rollout_id}.mp4",
    content_disposition_type="inline",
  )
