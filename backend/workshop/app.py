"""Small HTTP and WebSocket boundary around the shared simulation session."""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict

from .actions import CancelAction, MoveJoints
from .contracts import Command, Operation, RemoveRobot, SpawnRobot
from .robots import RobotAsset, robot_catalog
from .runtime_install import default_device
from .scene import Snapshot
from .session import SimulationSession


class ControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: Command


def create_app(session_factory=SimulationSession) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.session = session_factory(device=default_device())
        try:
            yield
        finally:
            await asyncio.to_thread(app.state.session.close)

    app = FastAPI(title="Workshop", version="0.1.0", lifespan=lifespan)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "backend": "mjlab"}

    @app.get("/api/simulation", response_model=Snapshot)
    def simulation():
        return app.state.session.snapshot()

    async def execute(operation: Operation):
        try:
            return await asyncio.shield(asyncio.wrap_future(app.state.session.submit(operation)))
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.post("/api/simulation/control", response_model=Snapshot)
    async def control(request: ControlRequest):
        return await execute(request.command)

    @app.get("/api/robots", response_model=tuple[RobotAsset, ...])
    def catalog():
        return robot_catalog()

    @app.post("/api/actions/joints", response_model=Snapshot)
    async def move_joints(request: MoveJoints):
        return await execute(request)

    @app.post("/api/actions/cancel", response_model=Snapshot)
    async def cancel_action(request: CancelAction):
        return await execute(request)

    @app.post("/api/scene/spawn", response_model=Snapshot)
    async def spawn(request: SpawnRobot):
        return await execute(request)

    @app.post("/api/scene/remove", response_model=Snapshot)
    async def remove(request: RemoveRobot):
        return await execute(request)

    @app.websocket("/api/simulation/stream")
    async def stream(websocket: WebSocket):
        await websocket.accept()
        revision = -1
        try:
            while True:
                snapshot = app.state.session.snapshot()
                if snapshot.revision != revision:
                    await websocket.send_json(snapshot.model_dump(mode="json"))
                    revision = snapshot.revision
                # Heartbeats also detect clients that disconnect while paused.
                else:
                    await websocket.send_json({"type": "heartbeat"})
                await asyncio.sleep(1 / 30)
        except WebSocketDisconnect:
            pass

    return app


app = create_app()
