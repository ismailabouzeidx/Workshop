"""LangGraph workflow lifecycle; every tool uses the injected environment."""

import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..actions import CancelAction, JointTarget, MoveJoints
from ..collection.models import CollectionCommand, CollectionReport
from ..contracts import CameraFrame, Command, Operation, SceneEdit, SpawnRobot
from ..scene import Snapshot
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
from .provider import ModelConnection, PriceList

JOINT = "FR_hip_joint"
# How long a question waits for the person before the agent continues with assumptions.
ANSWER_SECONDS = 1800
# Output tokens the budget keeps for a final answer: DeepSeek V4.1 Flash's final answers in
# the saved runs had 476 at the median and 920 at the 95th percentile (299 runs).
FINAL_ANSWER_TOKENS = 1000


@dataclass(frozen=True)
class Outgoing:
    """What one model call sends, counted with LangChain's count_tokens_approximately."""

    # The system prompt, the messages and the bound tools' schemas.
    tokens: int
    # The system prompt and the messages only: what a final answer sends again.
    context: int
    tools: frozenset[str]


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
        # None reads the model's listed prices (provider.PriceList); tests may set them.
        self.prices: PriceList | None = None
        self._prices: PriceList | None = None
        # The last agent call: what it sent, and what the provider reported for it.
        self._sent: tuple[Outgoing, ModelCall] | None = None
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

    def host(self, request: LanguageRequest, *, client: str) -> AgentRun:
        """Open a run whose tools another agent drives, through LanguageTools.

        No worker thread and no model of its own: the connected agent (over MCP) decides
        each call, and the run's record of stages shows what it did. `release` ends it.
        """
        with self._lifecycle:
            if self._closed:
                raise ValueError("Agent runtime is closed.")
            return self._open(request, hosted_by=client)

    def release(self, status: RunStatus = "completed", message: str = "") -> AgentRun | None:
        """End a hosted run: stop its own movement, pause the world and close its record."""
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

    def _open(self, request: RunRequest | LanguageRequest, *, hosted_by=None) -> AgentRun:
        request = type(request).model_validate(request.model_dump())
        if self.working:
            raise ValueError("A task is already running.")
        if self._run is not None and self._run.active:
            raise ValueError("Another agent is connected to this runtime.")
        snapshot = self.environment.observe()
        self._validate_identity(snapshot, request)
        if not snapshot.ready or snapshot.status != "paused":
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
        language = isinstance(request, LanguageRequest)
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
        self._sent = None
        self._cycle_marks = []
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

    def charge(
        self,
        message,
        *,
        started=None,
        role="agent",
        retry=False,
        error=None,
        sent: Outgoing | None = None,
        predicted: float | None = None,
    ) -> float:
        """Add a model reply's reported cost (OpenRouter's usage.cost) to this run's spend,
        and the call itself to the run's trace. `message` is None when the request failed
        with `error`; `started` is when the request was sent; `sent` is what the request
        carried and `predicted` what the budget guard expected it to cost."""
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
            estimated_tokens=sent.tokens if sent is not None else None,
            predicted_usd=round(predicted, 6) if predicted is not None else None,
            provider=str(metadata["provider"]) if metadata.get("provider") else None,
        )
        with self._lock:
            self._spent += cost
            if role == "agent" and message is not None and sent is not None:
                self._sent = (sent, call)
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

    def predict(self, outgoing: Outgoing) -> tuple[float, float] | None:
        """What the next call, and then a final answer, would cost in USD, from what the call
        sends and what the provider that served the last call lists; None before the first
        reply, or when that provider is not named or not listed (Failure Matrix F13).

        OpenRouter keeps a run on one provider while its prompt cache holds, so the last
        call's provider is the likeliest next one. The input this call adds to the last call's
        prompt is priced at its uncached rate, and what the last call sent at its cache rate. A
        different set of bound tools changes the prompt near its start (right after the system
        prompt on DeepSeek, at the start on Claude), so none of it is taken as cached. When an
        earlier call of this run cost more than its provider's prices say, all are scaled up by
        that ratio.
        """
        with self._lock:
            sent = self._sent
            calls = self._run.model_calls if self._run is not None else ()
        if self._prices is None or sent is None:
            return None
        last, call = sent
        # Provider tokens per estimated token, as the last call measured them. Never below 1:
        # the estimate counts JSON (tool schemas and results) short.
        scale = max(1.0, call.input_tokens / last.tokens) if last.tokens else 1.0
        if outgoing.tools == last.tools:
            cached = call.input_tokens
            tokens = cached + max(outgoing.tokens - last.tokens, 0) * scale
        else:
            cached, tokens = 0, outgoing.tokens * scale
        # A final answer after this call carries its reply and tool result too: assume they
        # add what the last round added.
        growth = max(outgoing.context - last.context, 0) * scale
        rates = self._prices.rates(tokens, call.provider)
        after = self._prices.rates(tokens + growth, call.provider)
        if rates is None or after is None:
            return None
        factor = max(
            [1.0]
            + [
                c.cost_usd / listed
                for c in calls
                if c.role == "agent" and c.cost_usd > 0 and (listed := self._listed(c)) > 0
            ]
        )
        call_cost = (
            rates.input * (tokens - cached)
            + rates.cached * cached
            + rates.output * call.output_tokens
            + rates.call
        )
        # The final answer reads this call's prompt from the cache, as a tool round does.
        answer = (
            after.input * growth
            + after.cached * tokens
            + after.output * FINAL_ANSWER_TOKENS
            + after.call
        )
        return call_cost * factor, answer * factor

    def _listed(self, call: ModelCall) -> float:
        """What a reported call would have cost at its provider's listed prices; 0 when the
        provider is not listed."""
        rates = self._prices.rates(call.input_tokens, call.provider)
        if rates is None:
            return 0.0
        return (
            rates.input * (call.input_tokens - call.cached_tokens)
            + rates.cached * call.cached_tokens
            + rates.output * call.output_tokens
            + rates.call
        )

    def leaves_no_room(self, outgoing: Outgoing | None = None) -> bool:
        """The budget would not cover the next call, which sends `outgoing`, and then the
        final answer (Failure Matrix F13). It is checked before a call, not after it. Before the
        first reply, and without the last provider's listed prices (Ollama, an injected model,
        an unnamed or unlisted provider), each is assumed to cost what the last call did.
        """
        if self._budget is None:
            return False
        predicted = self.predict(outgoing) if outgoing is not None else None
        if predicted is None:
            last = self.last_call_cost()
            return last > 0 and self._spent + 2 * last > self._budget
        return self._spent + sum(predicted) > self._budget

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
                    if not future.cancel() and isinstance(operation, CollectionCommand):
                        # A cold sensor compile or final writer flush may take longer.
                        # Return the receipt for a recording the owner already accepted.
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
            if snapshot.status == "running":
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
