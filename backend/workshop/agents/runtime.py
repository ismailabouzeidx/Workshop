"""LangGraph workflow lifecycle; every tool uses the injected environment."""

import threading
import time
from collections import deque
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..actions import CancelAction, JointTarget, MoveJoints
from ..collection.models import CollectionCommand, CollectionReport
from ..contracts import CameraFrame, Command, Operation, SceneEdit, SpawnRobot
from ..scene import Snapshot
from ..walking import WalkGo2
from . import acceptance
from .environment import Environment
from .models import (
    FINISHED_STAGES,
    AgentRun,
    LanguageRequest,
    ModelCall,
    Observation,
    PendingQuestion,
    RunRecord,
    RunRequest,
    RunStatus,
    TaskIdentity,
)
from .provider import ModelConnection

JOINT = "FR_hip_joint"
# How long a question waits for the person before the agent continues with assumptions.
ANSWER_SECONDS = 1800
# The tail of a streaming reply and of its reasoning a run keeps for the Agent panel; the
# answer itself is kept whole in model_response once the reply is done.
LIVE_CHARACTERS = 8000
# The tail of a whole run's reasoning its record keeps.
THINKING_CHARACTERS = 20000
# An outside agent's notes kept in its run's reply: the latest, as much as a saved turn holds.
NOTES_CHARACTERS = 8000
# Ended runs kept for a view that polls `snapshot` and may miss one replaced by the next.
ENDED_RUNS = 8


class RunCancelled(Exception):
    pass


class EnvironmentChanged(ValueError):
    """Another client changed the bound world; the run cannot continue in it."""


def describe_error(error: Exception) -> str:
    """Readable text for people and models, without Pydantic's documentation URLs."""
    from pydantic import ValidationError

    if isinstance(error, ValidationError):
        return "; ".join(
            (".".join(str(p) for p in e["loc"]) + ": " if e["loc"] else "")
            + (
                "not an argument of this tool; remove it"
                if e["type"] == "extra_forbidden"
                else e["msg"].removeprefix("Value error, ")
            )
            for e in error.errors(include_url=False)
        )
    return str(error)


class WorkflowState(TypedDict, total=False):
    starting_target: float


class AgentRuntime:
    """One task owns the environment; policy scheduling belongs to LangGraph.

    The reference profile and language policy share validation and lifecycle.
    The worker waits off the GUI and physics threads. It never steps an engine.
    """

    def __init__(
        self, environment: Environment, *, model_factory=None, training=None, environments=None
    ):
        self.environment = environment
        self.training = training
        self.environments = environments
        self._lock = threading.Lock()
        self._lifecycle = threading.Lock()
        self._context = threading.RLock()
        self._editing = False
        self._identity = None
        self._last_observation = None
        self._closed = False
        self._cancel = threading.Event()
        self._user_cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._run: AgentRun | None = None
        self._ended: deque[AgentRun] = deque(maxlen=ENDED_RUNS)
        self._owned_action = None
        self._owned_training = None
        self._owned_environment = None
        self._generations = 0
        self._revisions = 0
        self._fetches = 0
        self._answered = None
        self._answer = None
        self._waited = 0.0
        self._waiting = 0
        self._wait_began = 0.0
        self._started = time.monotonic()
        self.keep_playing = False
        # Where questions go when no Agent panel shows them: an MCP server over stdio puts
        # them to the connected agent's own user. None asks in the panel.
        self.relay_question = None
        # Training jobs this run started: when each started and, once seen, ended.
        self._trained: dict = {}
        # The person's own objects and whether they approved this request's training
        # (approval.py).
        self._preexisting: frozenset[str] = frozenset()
        self._training_approved = False
        self._training_budget = 0.0
        self._budget: float | None = None
        self._spent = 0.0
        # Spend at the start of each generation; the deltas are what a draft cycle cost.
        self._cycle_marks: list[float] = []
        # None probes the connected model; tests and setup may force it.
        self.vision: bool | None = None
        self._vision = False
        self._model_factory = model_factory
        self._connection = None
        self.connection: ModelConnection | None = None
        self.conversation: tuple[dict[str, str], ...] = ()
        # The outside agent whose run `host` opened, until `release` ends it.
        self._client: str | None = None
        # The live Blender scene (external.session.BlenderSession).
        self._session = None
        self._session_client: str | None = None
        # Folder where each finished run is saved as <run id>.json (RunRecord); None keeps
        # runs in memory only. A project sets its .workshop/runs.
        self.records: Path | None = None
        # Experiment memory (recall_runs over the saved run records); off for a comparison.
        self.memory = True
        # Why the last finished run could not be saved; empty when it was.
        self.record_error = ""

    def snapshot(self) -> AgentRun | None:
        with self._lock:
            return self._run

    def ended(self) -> tuple[AgentRun, ...]:
        """The last few runs that ended before the current one opened, oldest first: an
        outside agent moving on to a new request replaces its run within one call."""
        with self._lock:
            return tuple(self._ended)

    @property
    def working(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def hosted(self) -> bool:
        """Whether an outside agent's run (`host`) is open on this runtime."""
        record = self.snapshot()
        return self._client is not None and record is not None and record.active

    def start(self, request: RunRequest | LanguageRequest) -> AgentRun:
        with self._lifecycle:
            if self._closed:
                raise ValueError("Agent runtime is closed.")
            return self._start(request)

    def _start(self, request: RunRequest | LanguageRequest) -> AgentRun:
        record = self._open(request)
        self._thread = threading.Thread(target=self._execute, name="workshop-agent", daemon=True)
        self._thread.start()
        return record

    def host(self, request: LanguageRequest, *, client: str, prompt_known=True) -> AgentRun:
        """Open a run whose tools another agent drives, through LanguageTools.

        No worker thread and no model of its own: the connected agent (over MCP) decides
        each call, and the run's record of stages shows what it did. `release` ends it.
        Without `prompt_known` the request's prompt only says the agent connected, until
        `relay` gives the person's own words.
        """
        with self._lifecycle:
            if self._closed:
                raise ValueError("Agent runtime is closed.")
            return self._open(request, hosted_by=client, prompt_known=prompt_known)

    def relay(self, request: str = "", message: str = "", *, final=False) -> AgentRun:
        """What an outside agent tells the person in its open run: the request it works on,
        in their words, and a note on its work, added to the run's reply."""
        with self._lock:
            run = self._run
            if run is None or not run.active or run.client is None:
                raise ValueError("No outside agent's run is open.")
            update = {}
            if request:
                update["request"] = type(run.request).model_validate(
                    {**run.request.model_dump(), "prompt": request}
                )
                update["prompt_known"] = True
            if message:
                notes = message if final else f"{run.model_response or ''}\n\n{message}".strip()
                while len(notes) > NOTES_CHARACTERS and "\n\n" in notes:
                    notes = notes.split("\n\n", 1)[1]
                update["model_response"] = notes[-NOTES_CHARACTERS:]
            self._run = run.model_copy(update=update)
            return self._run

    def release(self, status: RunStatus = "completed", message: str = "") -> AgentRun | None:
        """End a hosted run, clean up its owned movement and close its record."""
        with self._lifecycle:
            record = self.snapshot()
            if record is None or not record.active or self.working:
                return record
            cleanup_error = self._cleanup()
            if cleanup_error:
                status, message = "failed", f"{message} {cleanup_error}".strip()
            return self._finish(status, message)

    def _finish(self, status: RunStatus, message: str) -> AgentRun:
        working = self.working_seconds()
        now = datetime.now(UTC)
        try:
            final_state = self.environment.observe()
        except Exception:
            final_state = None
        with self._lock:
            stages = tuple(
                s.model_copy(update={"status": status, "message": message, "finished_at": now})
                if s.status == "running"
                else s
                for s in self._run.stages
            )
            # Judged from measurements alone, so the summary under the answer says whether
            # its movements can be taken as they are, whatever the model wrote.
            ended = self._run.model_copy(update={"stages": stages})
            verdict = acceptance.judge(ended, final_state)
            self._run = self._run.model_copy(
                update={
                    "status": status,
                    "message": f"{message} {verdict.line}".strip() if verdict else message,
                    "stages": stages,
                    "finished_at": now,
                    "working_seconds": round(working, 3),
                    "live_reply": "",
                    "live_thinking": "",
                    "acceptance": verdict,
                    # Shown beside the status, which says only how the run ended (F3).
                    "outcome": acceptance.outcome(ended, verdict),
                }
            )
            record = self._run
        self._save(record, final_state)
        return record

    def _save(self, record: AgentRun, final_state: Snapshot | None) -> None:
        """Write the finished run and the world it left; a failure never fails the run."""
        self.record_error = ""
        if self.records is None:
            return
        try:
            self.records.mkdir(parents=True, exist_ok=True)
            path = self.records / f"{record.id}.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(
                RunRecord(run=record, final_state=final_state).model_dump_json(indent=2),
                encoding="utf-8",
            )
            temporary.replace(path)
        except OSError as error:
            self.record_error = f"Could not save the run record: {error}"

    def _open(
        self, request: RunRequest | LanguageRequest, *, hosted_by=None, prompt_known=True
    ) -> AgentRun:
        request = type(request).model_validate(request.model_dump())
        if self.working:
            raise ValueError("A task is already running.")
        if self._run is not None and self._run.active:
            raise ValueError("Another agent is connected to this runtime.")
        snapshot = self.environment.observe()
        self._validate_identity(snapshot, request)
        language = isinstance(request, LanguageRequest)
        active_playback = language and snapshot.status == "running"
        if not snapshot.ready or (snapshot.status != "paused" and not active_playback):
            raise ValueError("Prepare and pause the environment before starting a task.")
        if snapshot.action is not None and snapshot.action.active:
            raise ValueError("Finish or cancel the current movement first.")
        capabilities = self.environment.capabilities(request.entity_id)
        if isinstance(request, RunRequest) and (
            "move_joints" not in capabilities.tools
            or not any(
                j.name == JOINT and j.lower <= request.target <= j.upper
                for j in capabilities.joints
            )
        ):
            raise ValueError("This robot does not support the Go2 joint-check profile.")
        self._connection = (
            self.connection or ModelConnection.from_environment() if language else None
        )
        if language and self._model_factory is None and hosted_by is None:
            # A hosted run's connection serves only the critic, which checks the key.
            self._connection.validate()
        self._cancel.clear()
        self._user_cancel.clear()
        self._owned_action = None
        self._owned_training = None
        self._owned_environment = None
        self._generations = 0
        self._revisions = 0
        self._fetches = 0
        self._answered = None
        self._answer = None
        self._waited = 0.0
        self._waiting = 0
        self._trained = {}
        self._preexisting = frozenset(entity.id for entity in snapshot.scene.entities)
        self._training_approved = False
        self._training_budget = request.training_hours * 3600 if language else 0.0
        self._budget = request.budget_usd if language else None
        self._spent = 0.0
        self._cycle_marks = []
        self.keep_playing = active_playback
        # Each run's working time starts when it opens; the language loop restarts it
        # once its graph is built.
        self._started = time.monotonic()
        if self._session is not None and (hosted_by is None or hosted_by != self._session_client):
            # A live scene belongs to the agent that built it; the same agent coming back
            # after a quiet spell keeps it.
            self.close_session()
        # A hosting agent sees the pictures itself; the built-in loop probes its model.
        self._vision = hosted_by is not None
        self._client = hosted_by
        self._identity = TaskIdentity.model_validate(
            request.model_dump(include={"scene_id", "scene_version", "episode", "entity_id"})
        )
        self._last_observation = snapshot
        with self._lock:
            if self._run is not None:
                self._ended.append(self._run)
            self._run = AgentRun(
                request=request,
                current_identity=self._identity,
                backend=snapshot.backend,
                device=snapshot.device,
                timestep=snapshot.timestep,
                capabilities=capabilities,
                **(
                    {
                        "profile": "language",
                        "stages": (),
                        "model": hosted_by or self._connection.model or "Injected test model",
                        "context": tuple(self.conversation),
                        "client": hosted_by,
                        "prompt_known": prompt_known,
                    }
                    if language
                    else {}
                ),
            )
            record = self._run
        return record

    def ask(self, request) -> str | None:
        """Show a question in the Agent panel and wait for the person's answer.

        Returns None when nobody answers in time. Waiting does not count against the
        run's wall-clock limit; Stop cancels the run as usual.
        """
        if self.relay_question is not None:
            with self.waiting():
                return self.relay_question(request)
        answered = threading.Event()
        with self._lock:
            self._answer, self._answered = None, answered
            question = PendingQuestion(text=request.question, options=request.options)
            self._run = self._run.model_copy(update={"question": question})
        started = time.monotonic()
        try:
            with self.waiting():
                while not answered.wait(0.1):
                    if self._cancel.is_set():
                        raise RunCancelled("Cancelled while waiting for an answer.")
                    if time.monotonic() - started > ANSWER_SECONDS:
                        return None
                return self._answer
        finally:
            with self._lock:
                self._answered = None
                self._run = self._run.model_copy(update={"question": None})

    def answer(self, text: str) -> None:
        """The person's reply to the agent's pending question."""
        text = text.strip()
        if not text:
            raise ValueError("Type an answer or choose one of the options.")
        with self._lock:
            if self._answered is None:
                raise ValueError("The agent is not waiting for an answer.")
            self._answer = text[:1000]
            self._answered.set()

    def adopt_training(self, job_id) -> None:
        """Count a job this run started against its training budget; Stop cancels it."""
        self._owned_training = job_id
        self._trained.setdefault(job_id, [time.monotonic(), None])

    def training_spent(self) -> float:
        """Seconds this run's training jobs have taken, noting the end of any that
        have finished since last asked."""
        now = time.monotonic()
        for job_id, times in self._trained.items():
            if times[1] is None and not self.training.get(job_id).active:
                times[1] = now
        return sum((end or now) - start for start, end in self._trained.values())

    def training_left(self) -> float:
        """Seconds of the request's training budget not yet spent."""
        return max(0.0, self._training_budget - self.training_spent())

    def training_budget(self) -> dict:
        left = self.training_left()
        return {
            "hours": float(f"{self._training_budget / 3600:.3g}"),
            "used_minutes": round((self._training_budget - left) / 60, 1),
            "remaining_minutes": round(left / 60, 1),
            "attempts": len(self._trained),
        }

    def active_training(self):
        """The job this run started that is still training, if any."""
        job_id = self._owned_training
        if job_id is not None and self.training.get(job_id).active:
            return job_id
        return None

    def wait_training(self, job_id, minutes=None, progress=None):
        """Wait while a job trains: until it finishes, `minutes` pass, the request's
        training budget runs out (the job is then cancelled) or the person stops the run.
        Waiting does not count against the run's wall-clock limit. Returns the job and,
        when the budget ended the wait, why."""
        until = None if minutes is None else time.monotonic() + minutes * 60
        with self.waiting():
            while True:
                job = self.training.get(job_id)
                if not job.active:
                    self.training_spent()
                    return job, None
                if self._cancel.is_set():
                    raise RunCancelled("Cancelled while waiting for training.")
                if job_id in self._trained and self.training_left() <= 0:
                    self.training.cancel(job_id)
                    self.training_spent()
                    return self.training.get(job_id), (
                        "The request's training budget ran out, so the job was cancelled "
                        "before it finished."
                    )
                if until is not None and time.monotonic() >= until:
                    return job, None
                if progress is not None:
                    progress(job)
                self._cancel.wait(1.0)

    def blender_session(self):
        """This run's live Blender scene, opened on first use."""
        if self._session is None:
            if self.environments is None:
                raise ValueError("No external asset service is attached to this project.")
            self._session = self.environments.open_session()
            self._session_client = self._client
        return self._session

    def close_session(self) -> None:
        session, self._session = self._session, None
        self._session_client = None
        if session is not None:
            session.close()

    def cancel(self) -> None:
        self._user_cancel.set()
        self._cancel.set()

    def close(self) -> None:
        with self._lifecycle:
            self._closed = True
            self.cancel()
            worker = self._thread
        if worker is not None:
            worker.join(timeout=2)
        self.close_session()

    def reply_started(self) -> None:
        """A model reply begins: the last one's streamed words give way to it, and its
        reasoning will follow the run's earlier reasoning after a blank line."""
        with self._lock:
            if self._run is not None and self._run.active:
                thinking = self._run.thinking
                if thinking and not thinking.endswith("\n\n"):
                    thinking += "\n\n"
                self._run = self._run.model_copy(
                    update={"live_reply": "", "live_thinking": "", "thinking": thinking}
                )

    def reply_streamed(self, text: str = "", thinking: str = "") -> None:
        """Add the newest words of the reply being written, and of its reasoning, for the
        Agent panel to show as they arrive."""
        if not (text or thinking):
            return
        with self._lock:
            if self._run is None or not self._run.active:
                return
            self._run = self._run.model_copy(
                update={
                    "live_reply": (self._run.live_reply + text)[-LIVE_CHARACTERS:],
                    "live_thinking": (self._run.live_thinking + thinking)[-LIVE_CHARACTERS:],
                    "thinking": (self._run.thinking + thinking)[-THINKING_CHARACTERS:],
                }
            )

    def charge(self, message, *, started=None, role="agent", retry=False, error=None) -> float:
        """Add a model reply's reported cost (OpenRouter's usage.cost) to this run's spend,
        and the call itself to the run's trace. `message` is None when the request failed
        with `error`; `started` is when the request was sent."""
        metadata = getattr(message, "response_metadata", None) or {}
        try:
            cost = max(float(metadata.get("cost") or 0.0), 0.0)
        except (TypeError, ValueError):
            cost = 0.0
        usage = getattr(message, "usage_metadata", None) or {}
        reason = metadata.get("finish_reason") or metadata.get("done_reason")
        finished = datetime.now(UTC)
        call = ModelCall(
            role=role,
            started_at=started or finished,
            finished_at=finished,
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cached_tokens=int((usage.get("input_token_details") or {}).get("cache_read") or 0),
            reasoning_tokens=int((usage.get("output_token_details") or {}).get("reasoning") or 0),
            cost_usd=cost,
            tool_calls=tuple(c["name"] for c in getattr(message, "tool_calls", None) or ()),
            finish_reason=str(reason) if reason else None,
            retry=retry,
            error=error[:1000] if error else None,
        )
        with self._lock:
            self._spent += cost
            if self._run is not None:
                self._run = self._run.model_copy(
                    update={
                        "spent_usd": round(self._spent, 6),
                        "model_calls": (*self._run.model_calls, call),
                    }
                )
        return cost

    @contextmanager
    def waiting(self):
        """Time inside is not the run's own: waiting for answers, training or Blender. It
        stops counting as it starts, so a long wait cannot run the clock out midway."""
        with self._lock:
            if not self._waiting:
                self._wait_began = time.monotonic()
            self._waiting += 1
        try:
            yield
        finally:
            with self._lock:
                self._waiting -= 1
                if not self._waiting:
                    self._waited += time.monotonic() - self._wait_began

    def working_seconds(self) -> float:
        """The run's own time so far, without its waits, including one under way."""
        with self._lock:
            now = time.monotonic()
            under_way = now - self._wait_began if self._waiting else 0.0
            return now - self._started - self._waited - under_way

    @property
    def exhausted(self) -> bool:
        return self._budget is not None and self._spent >= self._budget

    def last_call_cost(self) -> float:
        """What the run's latest agent model call cost; 0 before the first."""
        with self._lock:
            calls = self._run.model_calls if self._run is not None else ()
        return next((call.cost_usd for call in reversed(calls) if call.role == "agent"), 0.0)

    def leaves_no_room(self) -> bool:
        """The budget would not cover another tool round and then the final answer, each
        assumed to cost what the last call did (the context only grows, so calls rarely get
        cheaper). The budget is checked before a call, not after it (Failure Matrix F13)."""
        last = self.last_call_cost()
        return self._budget is not None and last > 0 and self._spent + 2 * last > self._budget

    def budget(self) -> dict | None:
        """What the task may still spend, for tool results; None without a budget."""
        if self._budget is None:
            return None
        return {
            "limit_usd": round(self._budget, 2),
            "spent_usd": round(self._spent, 4),
            "left_usd": round(max(self._budget - self._spent, 0.0), 4),
        }

    def mark_generation(self) -> None:
        self._cycle_marks.append(self._spent)

    def generation_fits(self, *, completed: bool = False) -> tuple[float, float] | None:
        """How many generation cycles the spend left covers, and what one costs.

        A cycle is the model time between two generations: writing the scene, then
        looking, critiquing and revising. Before a generation starts the cycle just
        finished is measured; with `completed` (right after one started) the previous
        cycle is, since the new one has cost nothing yet. None without a budget, and
        None while no cost has been reported (a local model has none to report).
        """
        if self._budget is None:
            return None
        points = [0.0, *self._cycle_marks, self._spent]
        deltas = [b - a for a, b in zip(points[:-1], points[1:], strict=True)]
        if completed and len(deltas) > 1:
            deltas = deltas[:-1]
        cycle = deltas[-1]
        if cycle <= 0:
            return None
        return max(self._budget - self._spent, 0.0) / cycle, cycle

    @staticmethod
    def _validate_identity(snapshot: Snapshot, request: TaskIdentity) -> None:
        if (
            str(request.scene_id) != snapshot.scene.id
            or request.scene_version != snapshot.scene.version
            or request.episode != snapshot.episode
        ):
            raise EnvironmentChanged(
                "Environment changed. Start a new task in the current episode."
            )

    def _observe(self) -> Snapshot:
        if self._cancel.is_set():
            raise RunCancelled("Task stopped. The last commanded pose is held.")
        with self._context:
            if self._editing:
                return self._last_observation
            snapshot = self.environment.observe()
            self._validate_identity(snapshot, self._identity)
            self._last_observation = snapshot
        if snapshot.error or not snapshot.ready:
            raise RuntimeError(snapshot.error or "Environment is no longer ready.")
        return snapshot

    def _evidence(self, snapshot: Snapshot) -> Observation:
        robot = next((e for e in snapshot.entities if e.id == self._identity.entity_id), None)
        return Observation(
            step=snapshot.steps, time=snapshot.time, contacts=snapshot.contacts, robot=robot
        )

    @property
    def selected_id(self):
        return self._identity.entity_id

    def _adopt(self, snapshot, entity_id=None):
        identity = TaskIdentity(
            scene_id=snapshot.scene.id,
            scene_version=snapshot.scene.version,
            episode=snapshot.episode,
            entity_id=entity_id or self.selected_id,
        )
        self._identity, self._last_observation = identity, snapshot
        with self._lock:
            self._run = self._run.model_copy(
                update={
                    "current_identity": identity,
                    "capabilities": self.environment.capabilities(identity.entity_id),
                }
            )

    def _edit(self, operation: SceneEdit):
        # During our accepted transaction, readiness and scene identity can
        # change. Only its successful result authorizes rebinding this run.
        with self._context:
            self._observe()
            self._editing = True
        try:
            future = self.environment.submit(operation)
            try:
                snapshot = future.result(timeout=120)
            except FutureTimeout:
                future.cancel()
                raise TimeoutError("Scene transaction exceeded its 120 second limit.") from None
            with self._context:
                entity_id = (
                    snapshot.scene.entities[-1].id if isinstance(operation, SpawnRobot) else None
                )
                self._adopt(snapshot, entity_id)
            return snapshot
        finally:
            with self._context:
                self._editing = False

    def _stage(self, key: str, **changes) -> None:
        now = datetime.now(UTC)

        def updated(stage):
            stamped = dict(changes)
            status = changes.get("status")
            if status in ("running", *FINISHED_STAGES) and stage.started_at is None:
                stamped["started_at"] = now
            if status in FINISHED_STAGES and stage.finished_at is None:
                stamped["finished_at"] = now
            return stage.model_copy(update=stamped)

        with self._lock:
            self._run = self._run.model_copy(
                update={
                    "stages": tuple(updated(s) if s.key == key else s for s in self._run.stages)
                }
            )

    def _submit(self, operation: Operation) -> Snapshot | CameraFrame | CollectionReport:
        self._observe()
        future = self.environment.submit(operation)
        deadline = time.monotonic() + 10
        while True:
            try:
                # Do not abandon an accepted tool on cancellation. Capture its
                # action ID first so cleanup cancels exactly our own movement.
                return future.result(timeout=0.05)
            except FutureTimeout:
                if time.monotonic() >= deadline:
                    if not future.cancel() and isinstance(operation, (CollectionCommand, WalkGo2)):
                        # A cold sensor, writer flush or policy load may take longer.
                        # Capture the receipt so cancellation targets the accepted operation.
                        continue
                    raise TimeoutError("Environment command did not finish within 10 seconds.")

    def _wait(self, predicate, timeout=30) -> Snapshot:
        deadline = time.monotonic() + timeout
        while True:
            snapshot = self._observe()
            if predicate(snapshot):
                return snapshot
            if time.monotonic() >= deadline:
                raise TimeoutError("No progress from physics. Check the environment and retry.")
            self._cancel.wait(0.02)

    def _move(self, key: str, target: float) -> None:
        request = self._run.request
        accepted = self._submit(
            MoveJoints(
                entity_id=request.entity_id,
                scene_id=request.scene_id,
                scene_version=request.scene_version,
                episode=request.episode,
                targets=(JointTarget(name=JOINT, position=target),),
            )
        )
        self._owned_action = accepted.action.id
        self._stage(key, action=accepted.action, message=f"{JOINT} → {target:.3f} rad")

        def completed(snapshot):
            action = snapshot.action
            if action is None:
                return False
            previous = next(s.action for s in self.snapshot().stages if s.key == key)
            if action.id == self._owned_action and action.status != previous.status:
                self._stage(key, action=action)
            return action.id != self._owned_action or not action.active

        finished = self._wait(completed)
        if finished.action.id != self._owned_action:
            raise RuntimeError("Another client replaced the task's movement.")
        self._stage(key, action=finished.action, observation=self._evidence(finished))
        if finished.action.status != "succeeded":
            raise RuntimeError(finished.action.message or "Movement did not succeed.")

    def _graph(self):
        def observe(state):
            robot = self._evidence(self._observe()).robot
            target = next(j.position for j in robot.targets if j.name == JOINT)
            self._stage("observe", message="Named joint control available · radians · Z-up")
            return {"starting_target": target}

        def settle(state):
            start = self._submit(Command.PLAY)
            self._wait(lambda s: s.time >= start.time + 2)
            self._stage("settle", message="2 seconds of physical simulation")
            return {}

        def reach(state):
            self._move("reach", self._run.request.target)
            return {}

        def return_pose(state):
            self._move("return", state["starting_target"])
            return {}

        def verify(state):
            snapshot = self._submit(Command.PAUSE)
            record = self.snapshot()
            for key, target in (
                ("reach", record.request.target),
                ("return", state["starting_target"]),
            ):
                stage = next(s for s in record.stages if s.key == key)
                joint = next(j for j in stage.observation.robot.joints if j.name == JOINT)
                if abs(joint.position - target) > 0.03 or abs(joint.velocity) > 0.1:
                    raise RuntimeError("Measured joint position or velocity missed the goal.")
            self._stage(
                "verify",
                message="Both goals reached within 0.030 rad; physics paused",
                observation=self._evidence(snapshot),
            )
            return {}

        graph = StateGraph(WorkflowState)
        previous = START
        for key, tool in (
            ("observe", observe),
            ("settle", settle),
            ("reach", reach),
            ("return", return_pose),
            ("verify", verify),
        ):

            def node(state, key=key, tool=tool):
                self._observe()
                self._stage(key, status="running")
                result = tool(state)
                self._observe()
                if key in ("reach", "return"):
                    self._stage(key, status="succeeded")
                else:
                    self._stage(
                        key, status="succeeded", observation=self._evidence(self._observe())
                    )
                return result

            graph.add_node(key, node)
            graph.add_edge(previous, key)
            previous = key
        graph.add_edge(previous, END)
        return graph.compile()

    def _cleanup(self) -> str | None:
        try:
            snapshot = self.environment.observe()
            self._validate_identity(snapshot, self._identity)
        except EnvironmentChanged:
            # The person changed the scene or episode: the run already ended saying so, and
            # nothing of its own is left to stop in a world that is theirs again.
            return None
        except Exception as error:
            return f"Cleanup: {error}"
        try:
            if (
                snapshot.action is not None
                and snapshot.action.active
                and snapshot.action.id == self._owned_action
            ):
                stopped = self.environment.submit(
                    CancelAction(action_id=self._owned_action)
                ).result(timeout=1)
                for stage in self.snapshot().stages:
                    if stage.action is not None and stage.action.id == self._owned_action:
                        self._stage(
                            stage.key, action=stopped.action, observation=self._evidence(stopped)
                        )
            if snapshot.status == "running" and not self.keep_playing:
                self.environment.submit(Command.PAUSE).result(timeout=1)
        except Exception as error:
            return f"Cleanup: {error}"
        return None

    def _execute(self) -> None:
        status, message = "succeeded", "Joint check completed. Both physical goals verified."
        try:
            # No checkpointer: physical tools must never be replayed implicitly.
            # Disable remote tracing for this local native workflow explicitly.
            from langsmith import tracing_context

            with tracing_context(enabled=False):
                if isinstance(self._run.request, LanguageRequest):
                    import asyncio

                    from .language import execute_language

                    message = asyncio.run(execute_language(self))
                    # A model's final statement is not proof of task success: "completed"
                    # says only that the loop ended. _finish adds the measured outcome.
                    status = "completed"
                else:
                    for _ in self._graph().stream({}, stream_mode="updates"):
                        pass
        except RunCancelled as error:
            status, message = "cancelled", str(error)
        except Exception as error:
            status, message = "failed", describe_error(error)
        finally:
            if self._user_cancel.is_set() and self._owned_training is not None:
                self.training.cancel(self._owned_training)
            if self._cancel.is_set() and self._owned_environment is not None:
                self.environments.cancel(self._owned_environment)
            # The built-in agent's live scene ends with its run.
            self.close_session()
            cleanup_error = self._cleanup()
            if cleanup_error:
                status, message = "failed", f"{message} {cleanup_error}"
            self._finish(status, message)
