"""One simulation owner, a command queue, and immutable published snapshots."""

import queue
import threading
import time
from concurrent.futures import Future
from typing import Literal

from .engine import MjlabEngine
from .scene import Snapshot, drop_scene

Command = Literal["play", "pause", "reset", "step"]


class SimulationSession:
    def __init__(self, device: str = "cuda:0", engine_factory=MjlabEngine):
        self._factory = engine_factory
        self._snapshot = Snapshot(device=device, entities=drop_scene())
        self._lock = threading.Lock()
        self._commands: queue.Queue[tuple[str, Future]] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="workshop-physics", daemon=True)
        self._closed = False
        self._thread.start()

    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snapshot

    def submit(self, command: Command) -> Future:
        future: Future = Future()
        with self._lock:
            if self._closed:
                future.set_exception(RuntimeError("Simulation session is closed."))
            else:
                self._commands.put((command, future))
        return future

    def _publish(self, **changes) -> Snapshot:
        with self._lock:
            self._snapshot = self._snapshot.model_copy(
                update={
                    **changes,
                    "revision": self._snapshot.revision + 1,
                }
            )
            return self._snapshot

    def _run(self) -> None:
        engine = None
        running = False
        steps = 0
        dt = self._snapshot.timestep
        deadline = time.monotonic()
        next_frame = deadline

        def publish(status="paused", error=None):
            return self._publish(
                status=status,
                error=error,
                steps=steps,
                time=steps * dt,
                entities=engine.snapshot() if engine else drop_scene(),
            )

        try:
            while True:
                future = None
                try:
                    timeout = max(0, deadline - time.monotonic()) if running else None
                    try:
                        command, future = self._commands.get(timeout=timeout)
                    except queue.Empty:
                        command = "tick"

                    if command == "close":
                        future.set_result(None)
                        break
                    if command == "step" and running:
                        future.set_exception(ValueError("Pause the simulation before stepping."))
                        continue
                    if command in ("play", "step") and engine is None:
                        self._publish(status="initializing", error=None)
                        engine = self._factory(drop_scene(), self._snapshot.device, dt)
                    if command == "play":
                        running = True
                        deadline = time.monotonic() + dt
                    elif command == "pause":
                        running = False
                    elif command == "reset":
                        running = False
                        steps = 0
                        if engine:
                            engine.reset()
                    elif command == "step":
                        engine.step()
                        steps += 1
                    elif command == "tick":
                        engine.step()
                        steps += 1
                        deadline += dt
                        # Bound catch-up work when the device cannot keep up.
                        if time.monotonic() - deadline > 8 * dt:
                            deadline = time.monotonic() + dt

                    now = time.monotonic()
                    if future or now >= next_frame:
                        snapshot = publish("running" if running else "paused")
                        next_frame = now + 1 / 30
                        if future:
                            future.set_result(snapshot)
                except Exception as error:
                    running = False
                    # A failed engine is discarded; a later play can retry initialization.
                    if engine:
                        engine.close()
                        engine = None
                    steps = 0
                    snapshot = publish("error", str(error))
                    if future and not future.done():
                        future.set_exception(RuntimeError(snapshot.error))
        finally:
            if engine:
                engine.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._commands.put(("close", Future()))
        self._thread.join(timeout=15)
