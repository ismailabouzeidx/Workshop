"""LangChain policy and validated tool adapters to the existing environment."""

import asyncio
import re
import time
from contextlib import suppress
from pathlib import Path
from uuid import UUID

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ModelResponse,
    ToolCallLimitMiddleware,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict

from ..actions import CancelAction, MoveJoints
from ..contracts import Command
from ..training import bodies
from ..training.models import JobRequest, TrainingRequest
from ..training.report import report, variety
from .models import AskUser, DiscoverRequest, SimulateRequest, Stage, ToolDiscovery, TrainingWait
from .runtime import EnvironmentChanged, RunCancelled, describe_error
from .tools import (
    ALL_TOOL_CONTRACTS,
    ASSET_CONTRACTS,
    EXTENSION_CONTRACTS,
    LANGUAGE_CONTRACTS,
    TOOL_CONTRACTS,
    TOOL_GROUPS,
    TRAINING_CONTRACTS,
)

# The built-in loop's own rules: discovery groups, ask_user, "Rejected:" results.
LOOP_RULES = """\
You operate a robotics simulation through Workshop's harness.
Earlier conversation is context, not evidence of the current world. Discover and inspect
the current scene before acting; never replay past tool calls or assume old IDs are current.
Do only what the user asks. For a greeting, small talk, or a question you can answer without
the simulation, reply in text and call no tools. Never change the scene, robots, cameras or
training unless the user asked for that change.
Missing details: when a request leaves out something that changes the result and that you
cannot read from the scene (for example "add a camera" without where it goes or what it
looks at, or which of several robots to use), call ask_user with one short question and up
to four concrete options before acting. Ask at most two questions per task and never ask
about what observe can tell you. Choose minor details yourself instead of asking.
Whenever you chose anything the user did not specify, end your final answer with a section
"Assumptions:" listing each choice on its own line (for example the camera's position and
field of view). Omit the section only when you assumed nothing.
Before using other tools, call discover_tools. Observe before interactive movements.
Use only discovered capabilities.
A tool result starting with "Rejected:" changed nothing. Read its reason, then correct the
arguments and retry, or explain why the request cannot be done. Do not repeat a rejected call.
"""
# What any agent driving these tools should know, as the loop is told it.
ROBOTS_GUIDE = """\
The harness already binds the selected entity instance. An instance such as go2_1 is
not a spawnable asset name. To answer which robots can be spawned, call list_robots
in the robots group and use its returned asset IDs and titles. Discovery describes
tools, not the installed robot catalog. Never present the selected instance as that catalog.
To find additional robots, search_robots by name, maker or type in the robots group.
Offer suitable returned description IDs to download_robot. That tool asks the person to
choose in the UI and downloads only their selection. Do not ask_user separately for this
selection, invent approval, or assume an unanswered question permits a download.
Use its installed asset_id for spawn_robot only if the user requested spawning.
A catalog entry is not proof of compatibility. Unsupported controllers/fixed bases are
rejected. A download adds no controller or trained policy; a downloaded quadruped can train
the quadruped tasks (list_training_tasks lists trainable robots and what each task needs).
"""
# How the loop loads and reads its tool groups.
DISCOVERY_RULES = """\
observe and list_training_runs take exactly {}: never add robot or entity_id arguments.
discover_tools({}) loads core tools. Use discover_tools with group='world', 'robots',
'cameras', 'training' or 'assets' to load a focused group. Only that group is bound at once.
Discovery can be repeated. Inspect its schemas before acting. Do not invent tools or fields.
"""
WORLD_GUIDE = """\
World edits require the returned scene_version. They reset all objects to saved poses.
add_object needs a new id that no existing entity uses; observe lists the existing IDs.
Use returned version/episode for the next operation. spawn_robot selects the new robot.
select_robot can bind an existing entity_id; select 'world' before removing your selected robot.
"""
TRAINING_GUIDE = """\
start_training accepts task or spec, environment, algorithm, rollout_steps, minibatch_size,
learning_rate, iterations, num_envs and seed. The robot is bound by selection, not an argument.
Use list_training_tasks and validate_training before a new robot/environment/task combination.
When no built-in task fits, write spec={'extends': '<closest task>', ...changes}: read
describe_training_task and list_training_terms for exact names, then call validate_training and
preflight_training, and fix every reported problem before start_training.
A built-in task fits only if its passes_when matches what the user asked. Otherwise extend it so
the evaluation measures and requires the request itself: a goal 4 m ahead with posts 1.2 m apart
is 'object.ball.pos.x > 4 and abs(object.ball.pos.y) < 0.6' over 'ever', since a ball past the
line but wide of the posts did not score. Expression positions are measured from where the robot
starts, as task objects are placed: x = 4 is 4 m straight ahead of the robot's start.
Only PPO is supported. task='stairs' needs stairs terrain and task='hurdles' hurdles terrain,
for example environment={'kind': 'hurdles', 'hurdle_height': 0.12}; no silent flat substitute.
For getting over obstacles use task='hurdles': it raises the bars during training by itself.
Pick hurdle_height for what the user asked: low bars are stepped over, only tall ones jumped.
Training variety is the user's to choose, never yours: randomize only what the user asked
for, with the ranges they gave; when they ask for variety without saying how much, ask_user.
Do not add or widen it to fix an attempt unless the user agrees. It has three places:
- each episode: events in a custom spec, such as dr.geom_friction, dr.body_mass,
dr.body_com_offset or dr.pd_gains at startup or reset, mdp.push_by_setting_velocity at an
interval, or a wider pose_range in mdp.reset_root_state_uniform (list_training_terms
kind='event' gives their parameters);
- each terrain patch: environment={'kind': 'stairs', 'patches': 16, 'step_height_range':
[0.08, 0.18]} spreads robots over 16 patches drawn from the range (also step_width_range,
roughness_range, hurdle_height_range); evaluation tests one patch at step_height itself, and
an mdp.randomize_terrain reset event moves robots to another patch each episode;
- each world: world_variants=N trains across N validated train variants of a generated world.
A job's 'variety' lists everything its training varies; tell the user what it is.
A custom spec's 'curriculum' makes training easier at first: mjlab terms (list_training_terms
kind='curriculum') change settings at fixed training steps, and {'success': ..., 'stages': [...]}
moves on as the policy earns it. 'success' is an expression true for an episode that
succeeded, read on its final state; 'stages' go from easiest to hardest, each setting rewards
(weight or params), terminations and events (params) by name, such as an event's pose_range
that starts a ball nearer its goal; once 'advance' (0.8) of recent episodes succeed, the next
stage trains. After the last stage the task's own settings train, and evaluation tests those.
To inspect previous training, call list_training_runs({}) first to obtain actual job UUIDs.
training_status and cancel_training require a UUID returned by start_training or
list_training_runs. Never invent job IDs. observe reads the editor, not saved training evidence.
"""
CONDUCT_GUIDE = """\
Translate the user's task into tool calls; do not substitute a fixed workflow.
Read named joints, held targets, source limits, units and scene/episode identity from tools.
Use simulate when settling or advancing dynamics is needed. Physics pauses between tool calls.
move_joints accepts absolute radians, validates limits, waits for measured completion, and pauses.
Use conservative small joint changes. Observe and report physical evidence, including failures.
Make one tool call per turn, except lookups that change nothing in the scene (discover_tools,
observe, browse_assets, search_assets, fetch_asset, list_* and the like), which may run side
by side. Never invent
tools, contacts, motions, or task success.
"""
ATTEMPTS_GUIDE = """\
If discovered, start_training trains the selected robot with mjlab/RSL-RL PPO.
It copies scene terrain and static obstacles; other robots/movable props/cameras are excluded
in the receipt. Teaching a skill is done only when its evaluation passes, so work in attempts:
1. Before training, make the requirements test exactly what the user asked.
2. Start training, then call wait_for_training. Waiting does not use up the run's time.
3. Read the report, and look at the frames of its test rollout when they come with it: judge
the motion by eye against what the user asked. A robot spinning in place, sliding, crawling or
hopping on one leg is not done even when the gate passed: change what it exploits as for a
failure, and say what you saw. Passed and it moves as asked: report it with the job ID. Not
passed: find out why from the evidence: which requirements failed and how far they moved
from the start policy; which terminations ended the test episodes, when, and what the robots
touched besides their feet;
which reward terms dominate and whether any pays for standing still; whether reward, episode
length and curriculum were still rising at the end; whether unstable_physics ended episodes
(then fix the world's geometry, not rewards).
4. Change what the evidence points to, a few things at a time, say why, and train again.
Terminations also decide survival in the evaluation: loosen one only when what the robots
touched shows it misjudges a fall, never just so episodes end less, and say so at the end.
Add a curriculum when the start policy almost never meets the main requirement. When curves were
still rising, or after changing only rewards, terminations, events or curricula, continue the
last job's policy with continue_from instead of starting over. Check an idea early by waiting
some minutes and reading the curves and the frames of the robot in training before committing
the whole attempt; cancel an attempt whose robot is plainly doing something else. Eight test
episodes judge in steps of 1/8, so 6/8 against 7/8 can be chance: before trusting a small
difference, test with more (evaluation.environments, up to 64).
5. Stop when it passes, when the request's training budget is spent, or when attempts stop
improving; then report each attempt, what it showed and the best result.
The budget limits the GPU time of all attempts; each training result shows what remains, and the
last report's seconds_per_iteration sizes the next attempt. Use other defaults unless asked.
observe and simulate inspect the editor, not training; the Training tab also shows each job.
Never claim a task learned until evaluation.passed is true. Finished jobs can still fail that gate.
"""
SCENES_GUIDE = """\
The assets group builds environments in Blender the way a set designer works:
1. Brief. From the request decide the place: footprint in meters, style, time of day, the zones
it needs, and a shopping list of 25-60 objects in layers: architecture (floor, walls with real
openings, ceiling or sky), large pieces (furniture, vehicles, machines, trees), what sits on
every surface (tables, shelves, benches), floor clutter, wall items, light fixtures, plants.
The brief goes into the build's description.
2. Shop. browse_assets({}) lists the catalog's sections; browse_assets(category) lists every
model filed there with its real size; search_assets with queries searches the whole list at
once. Choose a real model for every object that is not architecture; fetch_asset them all in
one call. Choose a sky (hdris) and textures for floors and walls (list_materials, or textures).
3. Build live. edit_blender_scene runs Blender Python in a live scene that stays open for the
run; each edit keeps what the earlier ones built. Work in steps: first the ground or the
architecture with its textures (use_material(..., variation=0.3) on a large ground hides its
repeats), real lights (a SUN plus AREA or POINT fixtures indoors),
use_sky, and an Empty named workshop_spawn about 0.55 m above open floor with 2 m clear along
+X; then the models in groups with use_model(id, location, rotation) at their real size
(on=<object> stands one on another). A model whose catalog width spans several plants or
rocks holds them side by side in one file: model_parts(id) splits it into one root per part
at the origin (needles and leaves visual only), and place_copy(part, location, rotation,
scale) places more copies that share its meshes. Outdoor ground need not be flat:
terrain(size, relief, feature, roughness, flat=[(x, y, radius)], material=...) sculpts hills
that the robot walks exactly as they look (any large sculpted or displaced ground is read
the same way); level a flat spot under the spawn, keep the robot's way under about 25°,
and stand models on the slope with use_model(..., on=ground) or place_copy(..., on=ground);
ground_at(x, y, on=ground) reads its height and rest_on(obj, ground) lowers anything until its
base meets the ground. Everything is static unless given a mass: the things a robot should
push or knock over (crates, balls, chairs, stools, logs) take mass=<kilograms> in use_model,
place_copy or box, or movable(obj, kg) on anything else, and become bodies of their own that
fall, slide and are pushed in the editor; keep them light enough to move (a Go2 weighs 15
kg) and at most 16. room(size, height, openings=[(wall,
offset, width, height, sill)], floor_material=..., wall_material=...) builds a rectangular
room with doorways and windows as solid wall pieces; box(name, size, center) makes any slab
or block; bounds_of(obj) measures anything. Print measurements instead of guessing: each
edit returns what it printed and the scene's objects, triangles, bounds and placed models.
Use seed and random only to vary positions between seeds.
4. Look. look_at_blender_scene renders quick Cycles views with the scene's own light and a Go2
for scale, from the robot's eye, a corner, a wide view or cameras you place, in seconds. Judge
each as a photograph of a real place: missing requested things, bare surfaces and walls, flat
colors where a texture belongs, wrong scale, floating or buried objects, sparse, evenly spaced
or clumped placement, a blocked path, the scene's edge or empty space in view. Fix it with
small edits and look again; looks are cheap, so look after every few edits and from new angles.
5. Draft. build_blender_scene(draft=true) builds the live scene as a job in about a minute: a
layout report (floating, sunk, overlapping and stray objects, the heaviest assets) and Cycles
photos of the first seed. Then call critique_environment: a blind critic scores the photos
against the request, 1-10, and lists fixes. Fix them in the live scene and draft again (8 jobs
per run) until the critic accepts (8 or more) or two drafts stop improving.
6. Finish. build_blender_scene(draft=false, look='baked') (Cycles bakes the lights into the
surfaces; minutes per seed), validate_environment each seed, then load_environment with the
current scene_version. Loading replaces props/terrain (movable objects start where they were
built) and keeps robots at the validated spawn points.
generate_environment builds one whole authoring_code script as a job instead of a live scene;
each of its revisions resends the whole script.
All helpers come from `from workshop_blender import room, box, bounds_of, use_material,
use_model, model_parts, place_copy, use_sky, terrain, ground_at, rest_on, movable`.
Edits and authoring code ONLY build the Blender scene: Workshop tools are separate JSON tool
calls, not Python functions inside Blender, and Blender has no shell, network or host files.
A failed job's message holds the Blender error: fix the scene and build again.
train_seeds and evaluation_seeds must not share any value; leave evaluation_seeds empty unless
the user asks for held-out evaluation or training. Generation is an external job, never a
physics action, and a failed generation is not a created world. Do not claim collision-aware
planning.
"""
CAMERAS_GUIDE = """\
RGB-D cameras can be created/captured using the cameras group; a text-only model cannot
see their pixels. An image-capable model is shown each capture: confirm the camera sees what
the user asked for, and move it if not. Continuous demonstration recording, grasping, IK and
motion planning are not implemented. Camera and scene tools do not imply those capabilities.
If the task needs an unavailable capability, explain that limitation and stop.
"""
# How the loop ends a turn.
CLOSING_RULES = """\
End with a concise result grounded in tool observations. Your statement is a model response,
not an independent certification that the user's entire task succeeded.
A run has limited working time: your replies and tool calls count, waiting for downloads,
training, Blender or the person's answers does not. When told little remains, finish what
matters most; when it is up, tools stop and you report in text.
"""
SYSTEM_PROMPT = (
    LOOP_RULES
    + ROBOTS_GUIDE
    + DISCOVERY_RULES
    + WORLD_GUIDE
    + TRAINING_GUIDE
    + CONDUCT_GUIDE
    + ATTEMPTS_GUIDE
    + SCENES_GUIDE
    + CAMERAS_GUIDE
    + CLOSING_RULES
)
# The shared method for an outside agent that drives the same tools over MCP, in the
# loop's own words; its mechanics (groups, ask_user, "Rejected:" results) are left out.
DOMAIN_GUIDE = (
    ROBOTS_GUIDE,
    WORLD_GUIDE,
    TRAINING_GUIDE,
    CONDUCT_GUIDE,
    ATTEMPTS_GUIDE,
    SCENES_GUIDE,
    CAMERAS_GUIDE,
)


def job_record(job):
    """A training job for the model: its task spec by ID and digest rather than in full,
    and saved scenes without mesh data."""
    record = job.model_dump(
        mode="json",
        exclude={
            "spec": True,
            "training_scene": {"entities": {"__all__": {"mesh"}}},
            "evaluation_scene": {"entities": {"__all__": {"mesh"}}},
            "variant_scenes": True,
        },
    )
    record["spec_id"] = job.spec.id if job.spec else None
    record["variety"] = variety(job)
    return record


def run_line(job):
    """A training job in brief, for a list of many: a full record of each filled a
    model's context with scenes and metrics it had not asked for."""
    return {
        "job_id": str(job.id),
        "task": job.spec.id if job.spec else job.task,
        "status": job.status,
        "iteration": job.iteration,
        "iterations": job.request.iterations,
        "passed": None if job.evaluation is None else job.evaluation.passed,
        "continued_from": None
        if job.request.continue_from is None
        else str(job.request.continue_from),
        "created_at": job.created_at.isoformat(timespec="seconds"),
    }


def progress(job):
    """A job's state in a line, with its verdict once evaluated."""
    line = f"{job.status} · iteration {job.iteration}/{job.request.iterations}"
    if job.evaluation is not None:
        line += " · passed" if job.evaluation.passed else " · did not pass"
    return line


class EmptyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


# Rejected calls are returned to the model so it can correct them. A model that
# keeps sending invalid calls ends the run instead of spending its whole budget.
# Any other call that succeeds is progress and starts the count again, so a long
# task can recover from mistakes; rediscovering or observing gets nowhere by itself.
MAX_REJECTIONS = 5
NO_PROGRESS = ("discover_tools", "observe")
# Reads whose answer cannot change until something else happens: asking again at once
# is refused, since a model once listed its training runs fourteen times in a row.
REREADS = (
    "observe",
    "list_training_runs",
    "list_training_tasks",
    "describe_training_task",
    "list_training_terms",
)
# Per run. Setting up a world and then a custom training task takes about 30 calls,
# and each training attempt allows more, to read its report and prepare the next;
# each environment generation allows a look, a critique and the next draft.
MODEL_CALLS = 48
TOOL_CALLS = 64
CALLS_PER_ATTEMPT = 24
CALLS_PER_GENERATION = 6
# A look at the live Blender scene earns the edits that answer it.
CALLS_PER_LOOK = 6
# Tools that need Blender, and the ones that only make sense for a model that sees images.
BLENDER_TOOLS = (
    "generate_environment",
    "edit_blender_scene",
    "look_at_blender_scene",
    "build_blender_scene",
)
SEEING_TOOLS = ("preview_environment", "critique_environment", "look_at_blender_scene")
# Lookups that change nothing may run side by side; physical and world-changing
# tools run one at a time.
READ_ONLY = frozenset(
    {
        "discover_tools",
        "observe",
        "browse_assets",
        "search_assets",
        "fetch_asset",
        "list_materials",
        "list_external_tools",
        "list_environments",
        "environment_status",
        "list_robots",
        "search_robots",
        "list_cameras",
        "list_training_tasks",
        "describe_training_task",
        "list_training_terms",
        "list_training_runs",
        "training_report",
    }
)
# The framework's own limits only back these up, above anything attempts can earn.
CALL_CEILING = 600
# Thinking tokens a retried reply may use, of its 32,000, after one that thought until the
# limit and never answered (DeepSeek V4.1 Flash does, now and then).
RETHINK = 16000
# A run's own working time (runtime.working_seconds). In its last WRAP_UP_SECONDS each
# model call hears what remains; at the end tools stop and the model reports in text, and
# only a report that runs CLOSING_SECONDS past the end is cut off.
RUN_SECONDS = 3600
WRAP_UP_SECONDS = 600
CLOSING_SECONDS = 300


# A tool call written into the reply text instead of the tool interface never runs.
TOOL_NAMES = "|".join(t.name for t in ALL_TOOL_CONTRACTS)
TEXT_TOOL_CALL = re.compile(rf'"name"\s*:\s*"(?:{TOOL_NAMES})"')
# A reply whose last line says what it will do next, with no tool call behind it.
ANNOUNCEMENT = re.compile(
    r"^\s*(?:Now|Next|First|Then|Let me|Let's|I'll|I will|I am going to|I'm going to)\b",
    re.IGNORECASE,
)


def trace_reply(response):
    """Append each model reply to WORKSHOP_AGENT_TRACE as JSON lines, for diagnosing a
    model that writes tool calls as text or stops short; off unless the path is set."""
    import json
    import os

    path = os.environ.get("WORKSHOP_AGENT_TRACE", "").strip()
    if not path:
        return
    message = response.result[-1] if isinstance(response, ModelResponse) else response
    if not isinstance(message, AIMessage):
        return
    calls = [
        {
            "name": call["name"],
            "args": {
                key: (
                    f"<{len(value)} chars>"
                    if isinstance(value, str) and len(value) > 200
                    else value
                )
                for key, value in call["args"].items()
            },
        }
        for call in message.tool_calls
    ]
    with open(path, "a") as log:
        log.write(
            json.dumps(
                {
                    "text": message.text[:4000],
                    "tool_calls": calls,
                    "finish": (message.response_metadata or {}).get("finish_reason"),
                }
            )
            + "\n"
        )


class ToolRejected(Exception):
    """The tool refused its arguments before any effect on the world."""


class LanguageTools:
    def __init__(self, runtime):
        self.runtime = runtime
        self.discovered = False
        self.group = "core"
        self.rejections = 0
        # Pictures for an image-capable model's next call, and the job they preview.
        self.pending_message = None
        # Seconds per iteration of this run's last measured attempt, and its environments.
        self.pace = None

    def available_names(self):
        if not self.discovered:
            # Asking about missing details needs no world knowledge.
            return {"discover_tools", "ask_user"}
        if self.runtime.active_training() is not None:
            # While this run's job trains, the model can wait on it, read it or stop
            # it; once it has finished, the next attempt can be prepared.
            return {"wait_for_training", "training_report", "training_status", "cancel_training"}
        if self.group != "core":
            return {
                "discover_tools",
                "observe",
                "ask_user",
                *(t.name for t in self.group_contracts()),
            }
        caps = self.runtime.environment.capabilities(self.runtime.selected_id)
        return {
            "discover_tools",
            "simulate",
            "ask_user",
            *caps.tools,
            *(t.name for t in self.training_contracts()),
        }

    def unavailable(self, name):
        if self.discovered and (job := self.runtime.active_training()) is not None:
            return (
                f"Training job {job} is running. Until it finishes, only wait_for_training, "
                "training_report, training_status and cancel_training are available."
            )
        groups = [g for g, tools in TOOL_GROUPS.items() if name in {t.name for t in tools}]
        if name in {t.name for t in (*TOOL_CONTRACTS, *LANGUAGE_CONTRACTS, *TRAINING_CONTRACTS)}:
            groups.insert(0, "core")
        if not groups:
            return f"There is no tool named {name}."
        if self.discovered and self.group in groups:
            return f"{name} is unsupported for the selected entity, device or setup."
        load = (
            "discover_tools({})" if groups[0] == "core" else f"discover_tools(group='{groups[0]}')"
        )
        return f"{name} is not loaded. Call {load} first."

    def group_contracts(self):
        contracts = TOOL_GROUPS.get(self.group, ())
        snapshot = self.runtime.environment.observe()
        if self.group == "assets":
            if self.runtime.environments is None:
                return ()
            if not self.runtime._vision:
                contracts = tuple(t for t in contracts if t.name not in SEEING_TOOLS)
            if not self.runtime.environments.available()[0]:
                return tuple(t for t in contracts if t.name not in BLENDER_TOOLS)
        if self.group == "cameras" and not snapshot.device.startswith("cuda:"):
            return tuple(t for t in contracts if t.name == "list_cameras")
        if self.group == "training":
            entity = next(
                (e for e in snapshot.scene.entities if e.id == self.runtime.selected_id), None
            )
            reading = ("list_training_tasks", "describe_training_task", "list_training_terms")
            if not entity or not bodies.trainable(entity.asset_id):
                return tuple(t for t in contracts if t.name in reading)
            training = self.training_contracts()
            # Preflight builds the task on the GPU, as training would.
            setup = ("validate_training", *(("preflight_training",) if training else ()))
            return tuple(t for t in contracts if t.name in (*reading, *setup)) + training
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
                and bodies.trainable(entity.asset_id)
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
            budget = self.runtime.budget()
            if budget is not None and isinstance(result, dict):
                result["budget"] = budget
            action = result.get("action") if name == "move_joints" else None
            status = action["status"] if action else "succeeded"
            changes = {}
            if name in ("generate_environment", "build_blender_scene") and (
                result["status"] != "ready"
            ):
                # Returned to the model, which may submit corrected authoring code.
                status, changes = "failed", {"message": result["message"]}
            elif name == "edit_blender_scene" and not result["ok"]:
                # The edit raised in the scene; the model reads the error and fixes it.
                error = (result["error"] or "").strip().splitlines()
                status, changes = "failed", {"message": (error[-1] if error else "Edit failed")}
            self.runtime._stage(key, status=status, result=result, **changes)
            return result
        except Exception as error:
            # Validation errors are raised before any effect. A changed world,
            # cancellation or an execution failure still ends the run.
            rejected = isinstance(error, ValueError) and not isinstance(error, EnvironmentChanged)
            message = describe_error(error)
            self.runtime._stage(
                key,
                status="cancelled"
                if isinstance(error, RunCancelled)
                else "rejected"
                if rejected
                else "failed",
                message=message,
            )
            if rejected:
                raise ToolRejected(message) from error
            raise

    def affordable(self, request):
        """Refuse a training attempt the request's remaining budget cannot cover, judged
        by the pace of this run's last attempt."""
        left = self.runtime.training_left()
        if left <= 0:
            budget = self.runtime.training_budget()
            raise ValueError(
                f"This request's training budget of {budget['hours']:g} h is used up by "
                f"{budget['attempts']} attempts. Report what they showed."
            )
        if self.pace is not None:
            seconds, environments = self.pace
            each = seconds * request.num_envs / environments
            if request.iterations * each > left:
                raise ValueError(
                    f"{request.iterations} iterations would take about "
                    f"{request.iterations * each / 60:.0f} min at the last attempt's pace, and "
                    f"{left / 60:.0f} min of the training budget remain. Ask for at most "
                    f"{int(left / each)} iterations, or fewer environments."
                )

    def job_report(self, job, key, note=None):
        """A job's report for the model, with the request's training budget, and for an
        image-capable model the frames of its test rollout on its next call."""
        found = report(job)
        if found["progress"]["seconds_per_iteration"] and job.id in self.runtime._trained:
            self.pace = (found["progress"]["seconds_per_iteration"], job.request.num_envs)
        found["budget"] = self.runtime.training_budget()
        if note:
            found["note"] = note
        if self.runtime._vision and job.status == "succeeded" and self.queue_rollout(job):
            found["rollout"] = "Frames of the test rollout follow as images."
        elif self.runtime._vision and job.status == "training" and self.queue_progress(job):
            found["rollout"] = "Frames of the robot in training follow as images."
        self.runtime._stage(key, message=progress(job))
        return found

    def queue_rollout(self, job):
        """Queue the frames of a finished job's evaluation video; False when it has none."""
        from ..training.video import CLOSE_UP_SECONDS, NAME, contact_sheet

        seconds = job.spec.evaluation.seconds if job.spec else 20.0
        video = Path(job.directory) / NAME
        sheet = contact_sheet(video, seconds)
        if sheet is None:
            return False
        # The middle second, where a gait or a rhythm of jumps has settled.
        close = contact_sheet(video, CLOSE_UP_SECONDS, start=seconds / 2)
        self.pending_message = (rollout_message(job, seconds, sheet, close), None)
        return True

    def queue_progress(self, job):
        """Queue frames of a running job's robot; False until it has published motion."""
        drawn = self.runtime.training.progress_frames(job.id)
        if drawn is None:
            return False
        sheet, close, iteration = drawn
        self.pending_message = (progress_message(job, iteration, sheet, close), None)
        return True

    def queue_previews(self, name, result):
        """Show ready variants to an image-capable model on its next call: Cycles photos
        when the job has them, else the editor's previews."""
        if name in ("generate_environment", "build_blender_scene") and (
            result.get("status") == "ready"
        ):
            job_id, seed, look = result["id"], result["request"]["train_seeds"][0], "photo"
        elif name == "preview_environment":
            job_id, seed, look = result["job_id"], result["seed"], result["look"]
        else:
            return
        service = self.runtime.environments
        variant = next(v for v in service.get(UUID(job_id)).variants if v.seed == seed)
        if look == "photo" and not variant.photos:
            look = "editor"
        shots = variant.photos if look == "photo" else variant.previews
        read = service.photo if look == "photo" else service.preview
        try:
            images = [(p.view, read(UUID(job_id), seed, p.view)) for p in shots]
        except (ValueError, OSError) as error:
            # The job itself succeeded; only its pictures cannot be shown.
            result["previews"] = f"Images unavailable: {error}"
            return
        if images:
            self.pending_message = (preview_message(job_id, seed, look, images), UUID(job_id))
            result["previews"] = (
                ("Cycles photos" if look == "photo" else "Editor previews")
                + " follow as the next message."
                + (f" {variant.photo_note}" if look == "editor" and variant.photo_note else "")
            )

    def queue_capture(self, result):
        """Show an image-capable model what the camera it captured actually sees."""
        try:
            data = Path(result["rgb_path"]).read_bytes()
        except (KeyError, OSError) as error:
            result["image"] = f"Image unavailable: {error}"
            return
        self.pending_message = (capture_message(result["metadata"], data), None)
        result["image"] = "The RGB image follows as the next message."

    def reject(self, name, arguments, reason):
        """Record a call that never ran and return its reason to the model."""
        key = self._append(name, arguments)
        self.runtime._stage(key, status="rejected", message=reason)
        return self.count_rejection(reason)

    def count_rejection(self, reason):
        self.rejections += 1
        if self.rejections >= MAX_REJECTIONS:
            raise RuntimeError(
                f"Stopped after {self.rejections} rejected tool calls without progress. {reason}"
            )
        return f"Rejected: {reason} Nothing changed."

    def _invoke(self, name, arguments, key):
        snapshot = self.runtime._observe()
        if name not in self.available_names():
            raise ValueError(self.unavailable(name))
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
                        if t.name in ("observe", "discover_tools", "ask_user")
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
        if name == "ask_user":
            request = AskUser.model_validate(arguments)
            answer = self.runtime.ask(request)
            self.runtime._stage(key, message=f"Answered: {answer}" if answer else "No answer")
            return {
                "answer": answer
                if answer
                else "No answer came. Continue with sensible choices and list them as "
                "assumptions, or stop if the task cannot be done without the answer."
            }
        if name in {t.name for t in ASSET_CONTRACTS}:
            from .asset_tools import invoke_assets

            result = invoke_assets(self.runtime, name, arguments)
            looked = result.pop("_images", None) if isinstance(result, dict) else None
            if looked is not None:
                if self.runtime._vision:
                    self.pending_message = (look_message(looked), None)
            elif self.runtime._vision:
                self.queue_previews(name, result)
            return result
        if name in {t.name for t in EXTENSION_CONTRACTS}:
            from .world_tools import invoke_extension

            result = invoke_extension(self.runtime, name, arguments)
            if name == "capture_camera" and self.runtime._vision:
                self.queue_capture(result)
            return result
        if name in {t.name for t in TRAINING_CONTRACTS}:
            record = self.runtime.snapshot()
            if name == "start_training":
                request = TrainingRequest.model_validate(arguments)
                self.affordable(request)
                job = self.runtime.training.start(
                    request, snapshot, self.runtime.selected_id, record.id
                )
                self.runtime.adopt_training(job.id)
            elif name == "list_training_runs":
                EmptyRequest.model_validate(arguments)
                jobs = [
                    run_line(j)
                    for j in self.runtime.training.jobs()
                    if j.scene_id == snapshot.scene.id and j.entity_id == self.runtime.selected_id
                ]
                return {"jobs": jobs, "details": "training_report reads one job in full."}
            else:
                model = TrainingWait if name == "wait_for_training" else JobRequest
                request = model.model_validate(arguments)
                job = self.runtime.training.get(request.job_id)
                if job.scene_id != snapshot.scene.id or job.entity_id != self.runtime.selected_id:
                    raise ValueError("Training job belongs to another selected robot or world.")
                if name == "cancel_training":
                    job = self.runtime.training.cancel(job.id)
                if name == "wait_for_training":
                    job, note = self.runtime.wait_training(
                        job.id,
                        request.minutes,
                        lambda j: self.runtime._stage(key, message=f"Waiting · {progress(j)}"),
                    )
                    return self.job_report(job, key, note)
                if name == "training_report":
                    return self.job_report(job, key)
            self.runtime._stage(key, message=progress(job))
            result = job_record(job)
            result["budget"] = self.runtime.training_budget()
            return result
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
            try:
                self.runtime._validate_identity(snapshot, request)
            except EnvironmentChanged:
                raise ValueError(
                    "move_joints identity does not match the world. Use scene_id "
                    f"{snapshot.scene.id}, scene_version {snapshot.scene.version} "
                    f"and episode {snapshot.episode}."
                ) from None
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


def preview_message(job_id, seed, look, images):
    import base64

    blocks = [
        {
            "type": "text",
            "text": (
                f"Cycles photos of job {job_id}, seed {seed}, rendered with the scene's own "
                "lights and materials (what it can look like; the editor shows a baked "
                "approximation): "
                if look == "photo"
                else f"Rendered previews of job {job_id}, seed {seed}, drawn exactly as "
                "Workshop shows them: "
            )
            + ", then ".join(PREVIEW_CAPTIONS[view] for view, _ in images)
            + ".",
        }
    ]
    for _, data in images:
        url = "data:image/jpeg;base64," + base64.b64encode(data).decode()
        blocks.append({"type": "image_url", "image_url": {"url": url}})
    return HumanMessage(content=blocks)


def jpeg_block(data):
    import base64

    return {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()},
    }


def close_up_note(which):
    return (
        f" Then twelve frames of {which} second at about 12 per second, the time within it "
        "in each corner, to see how it moves: which feet touch down, when, and how it lands."
    )


def rollout_message(job, seconds, overview, close=None):
    """A finished job's test rollout, for the model to judge the motion by eye."""
    task = job.spec.title if job.spec else job.task
    tests = job.spec.evaluation.environments if job.spec else 8
    text = (
        f"The test rollout of job {job.id} ({task}): twelve frames of the first of {tests} "
        f"test robots over {seconds:.0f} s, left to right and top to bottom, the time in each "
        "corner." + (close_up_note("its middle") if close else "")
    )
    text += (
        " Judge the motion by eye against what was asked: numbers can pass while a robot "
        "spins in place, slides, crawls or hops on one leg."
    )
    images = [jpeg_block(overview), *([jpeg_block(close)] if close else [])]
    return HumanMessage(content=[{"type": "text", "text": text}, *images])


def progress_message(job, iteration, overview, close=None):
    """A running job's robot, for the model to judge whether training is on course."""
    from ..training.video import RECENT_SECONDS

    text = (
        f"The robot in training, job {job.id} at iteration {iteration} of "
        f"{job.request.iterations}: frames of training environment 0 over its last "
        f"{RECENT_SECONDS:.0f} s of simulated time, left to right and top to bottom. It "
        "explores with the policy's noise; the episode in each corner changes when it "
        "resets." + (close_up_note("its latest") if close else "")
    )
    text += (
        " Judge whether it is learning the motion asked for: when it is reaching the numbers "
        "another way, such as spinning in place, sliding or crawling, cancel the job and "
        "change the task now rather than waiting for the gate."
    )
    images = [jpeg_block(overview), *([jpeg_block(close)] if close else [])]
    return HumanMessage(content=[{"type": "text", "text": text}, *images])


def look_message(images):
    """Views of the live Blender scene, for the model that asked for them."""
    import base64

    names = ", ".join(LOOK_CAPTIONS.get(view, f"your {view}") for view, _ in images)
    blocks = [
        {
            "type": "text",
            "text": "Cycles renders of the live Blender scene with its own lights, a Go2 "
            f"standing at the first spawn for scale: {names}.",
        }
    ]
    for _, data in images:
        url = "data:image/jpeg;base64," + base64.b64encode(data).decode()
        blocks.append({"type": "image_url", "image_url": {"url": url}})
    return HumanMessage(content=blocks)


LOOK_CAPTIONS = {
    "robot": "the robot's eye at the first spawn, looking along +X",
    "corner": "a person's eye from the far corner",
    "wide": "a wide view of the whole scene",
}


def capture_message(metadata, data):
    import base64

    return HumanMessage(
        content=[
            {
                "type": "text",
                "text": f"The RGB image camera {metadata['camera_id']} captured "
                f"({metadata['width']}x{metadata['height']}, step {metadata['step']}). Check "
                "that it shows what the user asked for; if the view is blocked or aimed wrong, "
                "remove the camera and add it again in a better place.",
            },
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()},
            },
        ]
    )


PREVIEW_CAPTIONS = {
    "overview": "an overview with a Go2 at the first spawn point for scale",
    "robot": "the view from the first spawn point along +X, where the robot faces",
    "corner": "a person's eye from the corner across the room, with the Go2 at its spawn",
    "wide": "a cutaway from above with ceilings and roofs removed, showing the whole layout",
}


def shorten_earlier_code(messages):
    """Keep only the newest authoring_code in full; earlier attempts are long and stale."""
    attempts = [
        index
        for index, message in enumerate(messages)
        if isinstance(message, AIMessage)
        and any(call["name"] == "generate_environment" for call in message.tool_calls)
    ]
    messages = list(messages)
    for index in attempts[:-1]:
        calls = [
            {
                **call,
                "args": {
                    **call["args"],
                    "authoring_code": f"<{len(call['args'].get('authoring_code', ''))} characters "
                    "of an earlier attempt omitted>",
                },
            }
            if call["name"] == "generate_environment"
            else call
            for call in messages[index].tool_calls
        ]
        messages[index] = messages[index].model_copy(update={"tool_calls": calls})
    return messages


def budget_guidance(runtime):
    """System prompt lines for a task with a spend budget; empty without one."""
    budget = runtime.budget()
    if budget is None:
        return ""
    return (
        f"\nSpend budget: this task may use ${budget['limit_usd']:.2f} of model time, as the "
        "provider reports each call's cost. Every tool result carries budget.spent_usd and "
        "budget.left_usd. Plan to finish inside it: generate_environment reports what the "
        "last cycle cost and refuses a draft the budget could not follow with a final build; "
        "the final build is draft=false with look='baked', validated and loaded. Once the "
        "budget is used up you can only answer in text, so leave the scene loaded before that."
    )


class CapabilityGate(AgentMiddleware):
    """Filter bindings after discovery and reject unsupported or parallel operations."""

    def __init__(self, toolkit):
        self.toolkit = toolkit
        self.parallel = False
        self.model_calls = 0
        self.tool_calls = 0
        self.last = None
        self.continued = False
        self.closing = False

    def allowance(self, base):
        runtime = self.toolkit.runtime
        return (
            base
            + CALLS_PER_ATTEMPT * len(runtime._trained)
            + CALLS_PER_GENERATION * runtime._generations
            + CALLS_PER_LOOK * runtime._looks
        )

    async def awrap_model_call(self, request, handler):
        for kind, used, base in (
            ("Model", self.model_calls, MODEL_CALLS),
            ("Tool", self.tool_calls, TOOL_CALLS),
        ):
            if used >= (limit := self.allowance(base)):
                raise RuntimeError(f"{kind} call limits exceeded: run limit ({limit}/{limit}).")
        self.model_calls += 1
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
        messages = shorten_earlier_code(request.messages)
        pending, self.toolkit.pending_message = self.toolkit.pending_message, None
        if pending:
            # Only this request carries the images: they are not stored in the
            # conversation, so later calls do not resend them.
            message, previewed = pending
            messages = [*messages, message]
            if previewed is not None:
                self.toolkit.runtime._previews_shown.add(previewed)
        runtime = self.toolkit.runtime
        left = RUN_SECONDS - runtime.working_seconds()
        if runtime.exhausted or left <= 0:
            # The budget or the time is spent: no more tools, just the account of what
            # was done.
            allowed = set()
            if not self.closing:
                self.closing = True
                if runtime.exhausted:
                    budget = runtime.budget()
                    spent = (
                        f"The spend budget is used up (${budget['spent_usd']:.2f} of "
                        f"${budget['limit_usd']:.2f})."
                    )
                else:
                    spent = f"This run's {RUN_SECONDS // 60} minutes of working time are up."
                messages = [
                    *messages,
                    HumanMessage(
                        f"{spent} Make no more tool calls: report what was built, validated "
                        "and loaded, what is still training, and what remains."
                    ),
                ]
        elif left <= WRAP_UP_SECONDS:
            messages = [
                *messages,
                HumanMessage(
                    f"About {max(1, round(left / 60))} minutes of this run's working time "
                    "remain. Finish what matters most, then report; when the time is up, "
                    "tools stop."
                ),
            ]
        request = request.override(
            tools=[tool for tool in request.tools if tool.name in allowed], messages=messages
        )
        response = await self._call(handler, request)
        if not self._unusable(response):
            if self._announces_action(response) and not self.continued:
                # A reply that only says what it will do next ends the run with nothing
                # done; ask once for the call itself.
                self.continued = True
                response = await self._call(
                    handler,
                    request.override(
                        messages=[
                            *request.messages,
                            self._message(response),
                            HumanMessage(
                                "You announced a next step but made no tool call, so nothing "
                                "ran. Make that tool call now, or give the final result."
                            ),
                        ]
                    ),
                )
            return response
        # Small local models sometimes emit a malformed tool call that the provider
        # drops, or write the call as plain text. Ask once more, naming bound tools.
        nudge = HumanMessage(
            "Your previous reply was empty or a tool call written as text, so nothing ran. "
            f"Available tools now: {', '.join(sorted(allowed)) or 'none'}. "
            "Make exactly one tool call through the tool interface, or answer in text."
        )
        retry = request.override(messages=[*request.messages, AIMessage(content=""), nudge])
        thought_out = self._ran_out(response)
        if thought_out and self.toolkit.runtime._connection.provider == "openrouter":
            # A reasoning model thought until the reply's token limit and never answered:
            # cap its thinking so the retry has room left for the reply.
            retry = retry.override(
                model_settings={**retry.model_settings, "reasoning": {"max_tokens": RETHINK}}
            )
        response = await self._call(handler, retry)
        if self._unusable(response):
            text = self._text(response)
            if thought_out:
                raise RuntimeError(
                    "The model twice used up its reply limit thinking and never answered. "
                    "Try again, or a model that reasons less."
                )
            raise RuntimeError(
                "The model twice returned no usable reply (empty, or a tool call written as "
                "text). Try a larger tool-capable model, such as qwen3:8b."
                + (
                    f" Its last reply began: {text[:400]!r}"
                    if text
                    else " Both replies were empty."
                )
            )
        return response

    async def _call(self, handler, request):
        response = await handler(request)
        trace_reply(response)
        self.toolkit.runtime.charge(self._message(response))
        return response

    @staticmethod
    def _message(response):
        return response.result[-1] if isinstance(response, ModelResponse) else response

    @classmethod
    def _text(cls, response):
        message = cls._message(response)
        return message.text.strip() if isinstance(message, AIMessage) else ""

    @classmethod
    def _announces_action(cls, response):
        message = cls._message(response)
        if not isinstance(message, AIMessage) or message.tool_calls:
            return False
        lines = [line for line in cls._text(response).splitlines() if line.strip()]
        return bool(lines) and bool(ANNOUNCEMENT.match(lines[-1]))

    @classmethod
    def _ran_out(cls, response):
        """An empty reply cut off at the token limit: all of it went to thinking."""
        message = cls._message(response)
        return (
            isinstance(message, AIMessage)
            and not message.tool_calls
            and not message.text.strip()
            and (message.response_metadata or {}).get("finish_reason") == "length"
        )

    @staticmethod
    def _unusable(response):
        message = response.result[-1] if isinstance(response, ModelResponse) else response
        if not isinstance(message, AIMessage) or message.tool_calls:
            return False
        text = message.text.strip()
        return not text or bool(TEXT_TOOL_CALL.search(text))

    async def aafter_model(self, state, runtime):
        self.toolkit.runtime._observe()
        calls = getattr(state["messages"][-1], "tool_calls", ())
        self.parallel = len(calls) > 1 and any(call["name"] not in READ_ONLY for call in calls)

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        self.tool_calls += 1
        if self.parallel:
            reason = (
                "Model returned parallel tools; none of them ran. Make one tool call per turn, "
                "except lookups that change nothing."
            )
        elif call["name"] not in self.toolkit.available_names():
            reason = self.toolkit.unavailable(call["name"])
        elif call["name"] in REREADS and self.last == (call["name"], call["args"]):
            reason = (
                f"{call['name']} just gave this answer, and nothing has happened since to "
                "change it. Act on it, or do something else."
            )
        else:
            try:
                result = await handler(request)
            except ToolRejected as error:
                return self._rejection(call, self.toolkit.count_rejection(str(error)))
            self.last = (call["name"], call["args"])
            if call["name"] not in NO_PROGRESS:
                self.toolkit.rejections = 0
            return result
        return self._rejection(call, self.toolkit.reject(call["name"], call["args"], reason))

    @staticmethod
    def _rejection(call, content):
        return ToolMessage(
            content=content, name=call["name"], tool_call_id=call["id"], status="error"
        )


async def execute_language(runtime):
    # Probe on this agent thread; injected test models default to text only.
    runtime._vision = (
        runtime.vision
        if runtime.vision is not None
        else not runtime._model_factory and runtime._connection.vision()
    )
    toolkit = LanguageTools(runtime)
    model = runtime._model_factory() if runtime._model_factory else runtime._connection.build()
    graph = create_agent(
        model=model,
        tools=toolkit.bindings(),
        system_prompt=SYSTEM_PROMPT + budget_guidance(runtime),
        middleware=[
            CapabilityGate(toolkit),
            ModelCallLimitMiddleware(run_limit=CALL_CEILING, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=CALL_CEILING, exit_behavior="error"),
        ],
        # No checkpoints or retries: accepted physical operations must not replay.
    )
    request = runtime.snapshot().request
    task = asyncio.create_task(
        graph.ainvoke(
            {
                "messages": [
                    *runtime.conversation,
                    {
                        "role": "user",
                        "content": f"Selected entity instance: {request.entity_id}\n"
                        f"Task: {request.prompt}",
                    },
                ]
            },
            # Graph steps, about six per model call: only a backstop, so the call
            # limits are what end a run, with their own message.
            config={"recursion_limit": 8 * CALL_CEILING},
        )
    )
    # Three generation jobs (baked lighting takes minutes each) and the model time to
    # write long scene scripts must fit; Stop ends a run sooner.
    runtime._started = time.monotonic()
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.05)
            runtime._observe()
            # The model reports in text once the time is up (CapabilityGate); this stops
            # a report, or a tool, that runs on well past it.
            if runtime.working_seconds() >= RUN_SECONDS + CLOSING_SECONDS:
                raise TimeoutError(
                    f"Language task exceeded its {RUN_SECONDS} second wall-clock limit."
                )
        result = await task
        runtime._observe()
        response = result["messages"][-1].text[:8000]
        with runtime._lock:
            runtime._run = runtime._run.model_copy(update={"model_response": response})
        stages = runtime.snapshot().stages
        movements = [s.action for s in stages if s.action is not None]
        count = sum(a.status == "succeeded" for a in movements)
        failures = len(movements) - count
        rejected = sum(s.status == "rejected" for s in stages)
        # Movements report their own outcome below; this counts other failed jobs.
        failed = sum(s.status == "failed" and s.action is None for s in stages)
        summary = (
            f"{len(stages)} tool call{'s' if len(stages) != 1 else ''}"
            + (f" · {failed} failed" if failed else "")
            + (f" · {rejected} rejected" if rejected else "")
            if stages
            else "Replied without tools"
        )
        if runtime._trained:
            jobs = [runtime.training.get(job_id) for job_id in runtime._trained]
            passed = next((j for j in jobs if j.evaluation and j.evaluation.passed), None)
            if passed is not None:
                verdict = f"{str(passed.id)[:8]} passed its evaluation"
            elif jobs[-1].active:
                verdict = f"{str(jobs[-1].id)[:8]} is still training"
            else:
                verdict = "none passed its evaluation"
            attempts = f"{len(jobs)} training attempt{'s' if len(jobs) != 1 else ''}"
            return f"{summary} · {attempts}: {verdict}. Follow the Training tab."
        if not movements:
            return summary + "."
        return f"{summary} · {count} physical movement{'s' if count != 1 else ''} verified." + (
            f" {failures} movement{'s' if failures != 1 else ''} did not succeed."
            if failures
            else ""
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
