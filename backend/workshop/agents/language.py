"""LangChain policy and validated tool adapters to the existing environment."""

import asyncio
import re
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ContextEditingMiddleware,
    ModelCallLimitMiddleware,
    ModelResponse,
    ModelRetryMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.middleware.context_editing import ClearToolUsesEdit
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict

from ..actions import CancelAction, MoveJoints
from ..contracts import Command
from ..training import bodies
from ..training.models import JobRequest, TrainingRequest
from ..training.report import report, variety
from ..training.service import busy_message, cpu_limit, policy_device_for
from . import approval, memory
from .memory import RecallRuns
from .models import (
    AskUser,
    DiscoverRequest,
    PlaybackRequest,
    SimulateRequest,
    Stage,
    ToolDiscovery,
    TrainingWait,
)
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
Call discover_tools to load tools unless a tool group is already bound. Observe before movement.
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
The catalog reports verified support for its pinned revision. Arms
are bolted where they spawn: stand one on a table, counter or workbench by giving its top's
height as z; its task's things then stand on that top, and heights count from it.
Use list_training_tasks for the skills the selected robot supports.
"""
# How the loop loads and reads its tool groups.
DISCOVERY_RULES = """\
observe and list_training_runs take exactly {}: never add robot or entity_id arguments.
discover_tools({}) loads core tools. Use discover_tools with group='objects', 'world',
'robots', 'cameras', 'datasets', 'training' or 'assets' to load a focused group.
Load 'objects' to add a box or ball, or to move, list or remove objects; it can also simulate.
Load 'world' for terrain, structures, surfaces, lights, sky, catalog models, looks and checks.
One group is bound at a time.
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
Read selected_robot.tasks_here for the robot and room. Use biped-walk for two-legged walking,
joint-pose for a fixed mechanism's joint targets, and place for an arm with grasping fingers.
For source-actuated models, extend stabilize to train with their own motors, tendons or thrusters.
For a task about an existing prop, use its list_objects ID in scene_objects={'item': '<id>'}.
For a named destination, set commands.target.scene_target={'entity':'<fixture id>',
'offset':[x,y,z]} in fixture-local meters. Write a reward and a measurable pass condition
for the requested behavior, including release when asked to put something down.
When no built-in task fits, write spec={'extends': '<closest task>', ...changes}: read
describe_training_task and list_training_terms for exact names, then call validate_training and
preflight_training, and fix every reported problem before start_training.
For a training sensor request, extend the chosen task. list_robots gives body_names.
A full planar scan is sensors.trunk_lidar={'type':'lidar','mount':{'link':'trunk'},
'beams':360,'max_distance':10}. Mount position (meters) and quaternion (wxyz) are link-local.
Use the requested link or '{base}' for a portable base mount. For native MuJoCo sensors
use e.g. sensors.imu={'type':'mujoco','sensor_type':'gyro','mount':{'link':'trunk'}}.
For an encoder use sensor_type='jointpos' and attributes={'joint':'FL_hip_joint'}.
list_training_tasks lists the native sensor types. To use the sensor in PPO, add
{'expression':'distance.trunk_lidar'} or {'expression':'sensor.imu'} to both
observations.actor.terms and observations.critic.terms unless a group is specified.
Confirm the named observation and channel count in preflight_training.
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
A task with movable task objects trains on one layout per run. For manipulation across
several requested layouts, load and validate each layout and start a separate job with
its own table, arm mount and object placement. Report each layout's evaluation.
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
# Named so that a run without experiment memory is not told to call a tool it lacks: told so,
# a model reloaded the core group 47 times in a row looking for it (Failure Matrix F31).
MEMORY_RULE = """\
When the person refers to an earlier run ("last time", "again", "as before"), call recall_runs:
its measured results are evidence; earlier conversation is context, not evidence.
"""
CONDUCT_GUIDE = (
    """\
Translate the user's task into tool calls; do not substitute a fixed workflow.
Read named joints, held targets, source limits, units and scene/episode identity from tools.
Use simulate when settling or advancing dynamics is needed. Physics pauses between tool calls.
For a staged arm, discover the robots tools plan_arm_motion and pick_place. Give the local
grip and release points. Report the measured outcome from pick_place.
If a requested target, object or action cannot be done as asked (for example a target outside
a joint's limits), say so and offer the nearest alternative; do not do the alternative unless
the person agrees.
move_joints accepts absolute radians, validates limits, waits for measured completion, and pauses.
It corrects a joint that settles short under load itself: command the position asked for, never
a compensated one. Its result names any held target it moved past the request.
It reports where each joint settled, so keep its default tolerance unless the user asks for a
precision. When they do, use it; if a joint settles outside it, report the measured position
and carry on with the task, since the same movement under the same load stops short again.
Use conservative small joint changes. Observe and report physical evidence, including failures.
"""
    + MEMORY_RULE
    + """Report a failed or partial result with the measured numbers a tool returned. Name a cause
only when a tool result shows it; otherwise say the cause is not known.
Open the final answer with the outcome. If any requested step failed or ended outside its
tolerance, say so in the first sentence; never open with "Done" unless every step succeeded.
Make one tool call per turn, except lookups that change nothing in the scene (observe,
browse_assets, search_assets, fetch_asset, list_* and the like), which may run side by side.
discover_tools binds one tool group at a time, so call it alone. Never invent
tools, contacts, motions, or task success.
"""
)
ATTEMPTS_GUIDE = """\
If discovered, start_training trains the selected robot with mjlab/RSL-RL PPO.
It copies the scene's terrain, sky, lights and everything static, which its test frames and
video draw. Bound props retain their pose and physics. The receipt lists excluded entities.
Teaching a skill is done only when its evaluation passes, so work in attempts:
1. Stage it first. The person watches the result in the training world, so unless they asked
for a bare test, build the place the skill belongs in with the world tools before training
(the world method below): a fruit-placing arm on a kitchen counter or a workbench, a walking
robot in a park, a yard or a hall, a climber on stairs inside a building. Keep what the robot
works with within its reach or path and in the clear; dressing beyond it stays static
(movable=false), as training copies only the static world. Training turns the robot to face
+x where it stands (on generated terrain it starts at the terrain's own start instead, which
validate_training reports), so stage its way or its work on that side of it. Declare the things the
task uses in its spec at their staged spots: x and y from the robot's start, z above what
they stand on. On generated terrain (stairs, rough, hurdles) dress it with a sky and the ground's
surface, and keep models off the terrain's patches.
2. Make the requirements test exactly what the user asked.
3. Start training, then call wait_for_training. Waiting does not use up the run's time.
4. Read the report, and look at the frames of its test rollout when they come with it: judge
the motion by eye against what the user asked. A robot spinning in place, sliding, crawling or
hopping on one leg is not done even when the gate passed: change what it exploits as for a
failure, and say what you saw. Passed and it moves as asked: report it with the job ID. Not
passed: find out why from the evidence: which requirements failed and how far they moved
from the start policy; which terminations ended the test episodes, when, and what the robots
touched besides their feet;
which reward terms dominate and whether any pays for standing still; whether reward, episode
length and curriculum were still rising at the end; whether unstable_physics ended episodes
(then fix the world's geometry, not rewards).
5. Change what the evidence points to, a few things at a time, say why, and train again.
Terminations also decide survival in the evaluation: loosen one only when what the robots
touched shows it misjudges a fall, never just so episodes end less, and say so at the end.
Add a curriculum when the start policy almost never meets the main requirement. When curves were
still rising, or after changing only rewards, terminations, events or curricula, continue the
last job's policy with continue_from instead of starting over. Check an idea early by waiting
some minutes and reading the curves and the frames of the robot in training before committing
the whole attempt; cancel an attempt whose robot is plainly doing something else. Eight test
episodes judge in steps of 1/8, so 6/8 against 7/8 can be chance: before trusting a small
difference, test with more (evaluation.environments, up to 64).
6. Stop when it passes, when the request's training budget is spent, or when attempts stop
improving; then report each attempt, what it showed and the best result.
The budget limits the GPU time of all attempts; each training result shows what remains, and the
last report's seconds_per_iteration sizes the next attempt. Use other defaults unless asked.
observe and simulate inspect the editor, not training; the Training tab also shows each job.
Never claim a task learned until evaluation.passed is true. Finished jobs can still fail that gate.
"""
SCENES_GUIDE = """\
Build worlds directly in the simulation with the world tools, the way a set designer works.
Everything placed is physical (it collides with its own shape; movable things have mass), and
the person's view, the agent's looks, robot camera pictures and training videos all draw it
with one renderer:
1. Brief. Start from an empty world: remove the playground's drop cube and sphere unless the
person wants them (they hang in the air until physics drops them). From the request decide
the place: footprint in meters, indoor or outdoor, style, time of day (daylight with the sun
well up unless the person asks for dusk or night), and its zones, each built around a focal
point (a fountain on a plaza, a sofa and rug facing a table, a dining table under a lamp).
Trace a person or robot through an activity: enter, approach, sit or work, take something,
put it back, leave. Size each zone around its users and keep the approach clear. Relate each
piece to that activity. A deep armchair needs a landing spot within reach, a reading lamp
over one shoulder, and access to the shelves. A receiver under repair needs a stool facing
the controls and the tools in use lying beside it. Leave room on the worktop for the task.
Give the space a specific identity and one focal point visible from the entrance. A shop
window, a bank of archive drawers or a bench mid-repair can establish the whole setting.
Show what happens at the borders too: the doorway connects somewhere and the window has a
view. If a choice of prop or its size feels out of place, remove or replace it.
For a reference photo or sketch, identify the anchor, measure proportions against a known
object, and preserve the ordering, working side and gaps between the key objects. For
a text-only brief, derive those relationships from who does what, in which order.
Build the main activity before the shell or dressing. For a sorting station, for instance,
stage the feed, pickup point, worker or robot, receiving containers and exit first.
Outdoors the layers are the ground (a natural ground scan with soil and
variation, never a uniform lawn), paths and plazas, hills and a tree line for the horizon,
trees in groves and avenues, planting in layers (trees, shrubs, then flowers and grass in
beds and along edges), rocks, and things people leave (benches, bins, a bike). Use primitive
boxes and spheres (add_object) only when the person asks for a primitive or abstract world,
or for simple training props; label each by what it stands for (label='hurdle').
2. Shop. Search models with source='simready' first for NVIDIA's OpenUSD props and
furniture. Use their simready_ ids in fetch_asset, placement and task objects. Each is one
rigid model at its authored rest pose. For missing items, retry with synonyms and search
the wider catalog. Respect requests for a particular source, make or model. If that exact
item is unavailable, name the closest match and ask before substituting it. Record the
actual model and class in task objects and camera labels.
For a baked interior, assemble the static set with Blender's use_model and lights in
generate_environment with look='baked', then validate and load it before staging training.
Keep objects the policy must move as separate task objects.
browse_assets({}) lists the catalog's sections; search_assets with queries searches
the whole list at once: models, textures for floors and walls, and an HDRI sky (hdris);
results marked ready are downloaded and converted, so they place in seconds at any scale:
prefer them when they fit. fetch_asset everything chosen in one call. Prefer real models
over boxes for everything that is not architecture.
3. In an empty room project, stage_interior can build a complete matching cycle bay,
bakery, packing line, nursery or reading room. Use its returned views to examine the actual
work and revise the rooms to the user's brief. For another activity use stage_interior with
a custom design: place stations for the successive operations, define the standing positions,
then furnish the supports in each station. For incremental edits compose zone by zone.
furnish places reading_pair, reference_bookcase and radio_repair groups when they fit.
For a different activity build a custom group in place_model's local frame. Use receipt dimensions.
When the catalog lacks the defining equipment, build_fixture draws a
custom item from measured pieces in its own frame. Preserve open volumes, rim height,
working surfaces and the space a hand needs. Use separate entities for things that can
be picked up, moved or replaced. Give handled items a real mass.
Review catalog_choices in placement receipts. If a catalog mesh would retain the
wrong silhouette or material when relabeled, draw the intended item as a fixture.
Use repeat for a set of independently selectable items. A brush holder, for example,
can use a tube with a thin wall and a separate bottom so tools actually fit inside.
Use replace_existing to correct
previous substitutions at their saved IDs. Check adjacency, relative gaps and working
side against the reference before tuning lights or surfaces.
A window opening can have panes and a room can have a low paneled wall with panel_height
and a trim surface. add_structure builds rooms (doorways and windows
per wall), walls, floors, platforms, stairs, ramps, spiral ramps and spiral stairs, columns,
paved plazas and planting beds, each part covered with a fetched texture at its real size or
a paint '#rrggbb'; set_surface textures the ground or changes a part. place_model places up
to 32 models a call at their real size: [x, y] stands one on whatever is under that point,
on=<id>, level="top" puts it on a worktop, level=2 on the second shelf. rest_on="back"
lays an upright tool down. yaw turns it (at 0 a model faces -y, at 180 it faces
+y); relative_to places one from another object's point of view ({id: sofa, ahead: 1.1}
puts the coffee table in front of the sofa, facing it). Use ahead=1 and edge_gap for a
measured edge-to-edge distance. Put a vise at the front edge with overhang=true so the
base bears on the bench and its handle clears it. Wall fixtures can declare attached_to.

movable=true for what the robot should push or a task uses. arrange_model places many
copies in one call: avenues of trees (a row, or edges along a path), chairs in a ring
around a table, flowers and grass scattered within a bed, shrubs and rocks scattered in
clusters, books and decor within a table's or shelf's top. Every copy is an object of its
own, and copies of one model share its memory, so use them freely; a model set's members
(fetch_asset lists them: eight flowers, three firs) give variety. Light it: outdoors set_sky
with a daylight sky, whose sun casts the shadows;
indoors a sky for the windows (it also fills the shadows) plus add_light lamps at the
fixtures (point lamps of 800-3000 lumens, spots for focused light), and set_atmosphere for
haze or fog outdoors, or exposure when the views come out too dark or too bright.
Outdoors pick a sky with an open horizon whose ground matches yours, add_hills beyond the
robot's whole path so the ground meets the sky at a horizon of hills, and stand trees and
rocks on the hills (place_model at their [x, y]) and in clusters nearer, leaving the path
clear: as many things as a room holds, in groups. A new model takes a minute or so to turn
into collision shapes the first time, side by side within one place_model call, so place
them in a few large batches.
4. Look. look draws the robot's eye, a close view of it, a person's eye from a corner and an
overview, as the person sees them. At eye level, try using the place.
Use a focus view of the named objects in the activity to inspect it at working scale.
Compare a plan view (elevation 88) and an oblique view to the reference or intended layout.
Follow the approach, sightline,
seat, hand reaching for the object, and the way out. Revise implausible pairings even if
physics passes. Judge each against the brief: everything asked for, real
scale (a Go2 is 0.4 m tall), real materials rather than flat colors, light that reads as
the place and time asked for (neither murky nor washed out), nothing floating, sunk or through
anything, models facing the right way, the robot's way clear. critique asks a blind critic
for a score and concrete fixes when Workshop has a model of its own.
5. Check. check_world settles the world on the CPU and reports overlaps, falls, floating or
sunk models, blocked or uneven robot starts and the texture and triangle budgets, and names
the largest open patches. Check them against the intended paths and activity zones.
For manipulation, pass arm_reach with the robot ID and object-local pick and release
points. Reposition missing targets and check again. This verifies fingertip positions.
6. Refine with update_object, remove_object and more placements until both look and check
are good. Keep a robot's start on level open floor with 2 m clear ahead and 0.5 m from
walls, and an arm's things on the surface in front of it, well within its reach (a Panda
reaches about 0.85 m). Every edit resets the world to its saved poses. Each catalog asset's
credit stays with its entity.
7. Confirm the request: list_objects gives every object with its label, so check each thing
the person asked for is there, and say plainly what is missing.
create_environment still makes mjlab's generated terrain (stairs, rough, hurdles) that
locomotion training levels up through. Use Blender's baked generation for static scenery
when baked lighting is requested. Place separately labeled task props for camera masks.
"""
CAMERAS_GUIDE = """\
RGB-D cameras can be created/captured using the cameras group; a text-only model cannot
see their pixels. An image-capable model is shown each capture: confirm the camera sees what
the user asked for, and move it if needed. Discover datasets to start_recording, perform
the demonstration with the usual motion tools, then stop_recording with its measured outcome.
For Go2 walking, attach a forward segmentation camera to its base, start a vision-only episode,
then call walk_go2 with a clear waypoint or bounded body velocity before stopping and exporting.
For labeled vision data record a segmentation camera. Export saved episodes with export_dataset
and read dataset_status for the local directory.
If the task needs an unavailable capability, explain that limitation and stop.
"""
RECORDING_GUIDE = """\
A request to record a subject doing an activity in a place is a dataset task. Handle it
in chat. Inspect the scene, stage the requested setting using world tools, and spawn or
select the requested robot. This setup is part of recording. Reuse a suitable scene camera
or add one that frames the work. Choose a task-based dataset name, framing and sample rate
when unspecified. Finish scene edits before recording. Start a robot episode for a
demonstration or a vision-only episode for labeled images. Execute the requested physical
activity with the normal motion tools while the recorder is active. Save the measured
outcome and export LeRobot for robot demonstrations or COCO for vision data unless the
user asks otherwise. Report the actual episode/frame counts and finished dataset path.
If a requested behavior cannot run in the interactive scene, explain the missing capability.
A separate training worker's preview cannot supply the interactive robot demonstration.
"""
# This only selects the initial tool palette. The model interprets the request and all
# effects still require explicit typed tool calls. Other phrasings can discover datasets.
_RECORDING_WORDS = re.compile(
    r"\b(?:record(?:ing)?|collect(?:ing)?|capture|gather|generate)\b.*"
    r"\b(?:demonstrations?|episodes?|datasets?|images|frames|training data)\b"
    r"|(?:^|\bplease |\byou |\bto )record\s+",
    re.IGNORECASE | re.DOTALL,
)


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
    + RECORDING_GUIDE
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
    RECORDING_GUIDE,
)


def job_record(job):
    """A training job for the model: its task spec by ID and digest rather than in full,
    and its saved scenes by what they hold; whole, they made each answer 50 KB in a park."""
    record = job.model_dump(
        mode="json",
        exclude={"spec", "training_scene", "evaluation_scene", "variant_scenes"},
    )
    for name in ("training_scene", "evaluation_scene"):
        scene = getattr(job, name)
        record[name] = scene and {
            "objects": len(scene.entities),
            "terrain": scene.terrain.kind,
            "cameras": [c.id for c in scene.cameras],
        }
    record["spec_id"] = job.spec.id if job.spec else None
    record["variety"] = variety(job)
    return record


def run_line(job):
    """A training job in brief, for a list of many: a full record of each filled a
    model's context with scenes and metrics it had not asked for."""
    return {
        "job_id": str(job.id),
        "task": job.spec.id if job.spec else job.task,
        # A custom spec keeps the id of the task it extends unless it names its own.
        **({"title": job.spec.title} if job.spec else {}),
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
# Old tool results are cleared from what the model reads once the conversation passes this
# many tokens (approximate); the newest results stay, and the run record keeps them all.
# Measured on 3 Dec at 8,000: late calls were 21-35% smaller, but cost per success stayed the
# same or rose 33%, because a trimmed context misses the provider's prompt cache. So it acts
# only above where a normal run ends (median last call 19,000-25,000 tokens), as a cap for
# long runs (up to 116,000 tokens seen).
CONTEXT_TRIGGER = 40_000
CONTEXT_KEEP = 3
CLEARED = "[Cleared to keep the context short. Call the tool again if you need this result.]"
# A reply that asks for more calls than this at once is not used (F28): none of them runs.
CALLS_PER_REPLY = 12
REREADS = (
    # Loading the group that is already loaded, with nothing in between, changes nothing (F31).
    "discover_tools",
    "observe",
    "list_training_runs",
    "list_training_tasks",
    "describe_training_task",
    "list_training_terms",
    "recall_runs",
    # The same setup validates the same way: a model once validated one setup 22 times (F27).
    "validate_training",
    "preflight_training",
)
# Per run. Setting up a world and then a custom training task takes about 30 calls,
# and each training attempt allows more, to read its report and prepare the next;
# each environment generation allows reading its report and the next draft.
MODEL_CALLS = 48
# A failed model request is sent again when the failure is the provider's or the network's:
# rate limits, overloaded or unavailable servers, time-outs, dropped connections. Repeating a
# model request executes nothing (tools run only from a reply that arrived), so it is safe
# where replaying a tool would not be. A rejected key, an unknown model or Workshop's own
# limits fail at once. Waits: 2, 4 and 8 seconds, with jitter.
RETRIES = 3
RETRY_DELAY = 2.0
RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})


def transient(error: Exception) -> bool:
    """Whether a failed model request may succeed if sent again."""
    import httpx
    from openrouter.errors import NoResponseError

    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in RETRY_STATUS
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status in RETRY_STATUS
    return isinstance(
        error,
        (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError, NoResponseError,
         ConnectionError, TimeoutError),
    )  # fmt: skip


TOOL_CALLS = 64
CALLS_PER_ATTEMPT = 24
CALLS_PER_GENERATION = 6
# Tools that need Blender.
BLENDER_TOOLS = ("generate_environment", "edit_blender_scene", "build_blender_scene")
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
        "dataset_status",
        "list_training_tasks",
        "describe_training_task",
        "list_training_terms",
        "list_training_runs",
        "training_report",
        "look",
        "critique",
        "check_world",
        "list_objects",
        "recall_runs",
    }
)
# Training tools that only read earlier jobs.
TRAINING_READS = frozenset({"list_training_runs", "training_status", "training_report"})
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
    r"^\s*(?:Now|Next|First|Then|Let me|Let's|Let it|I'll|I will|I am going to|I'm going to)\b",
    re.IGNORECASE,
)
# Sentence and clause boundaries within a reply's last line.
CLAUSES = re.compile(r"[.!?:;]\s*")


class ReplyStream(AsyncCallbackHandler):
    """Puts the agent's reply on its run as the model writes it, the text and the reasoning
    streamed before it, so the Agent panel shows the model at work instead of a still
    "Thinking…". Only the agent's own model node: a model a tool calls (the scene critic)
    is not the agent speaking."""

    def __init__(self, runtime):
        self.runtime = runtime
        self._replies = set()

    async def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        if (metadata or {}).get("langgraph_node") == "model":
            self._replies.add(run_id)
            self.runtime.reply_started()

    async def on_llm_new_token(self, token, *, chunk=None, run_id, **kwargs):
        if run_id not in self._replies:
            return
        message = getattr(chunk, "message", None)
        text = message.text if message is not None else token
        # OpenRouter and Ollama stream a reasoning model's thinking beside its text.
        thinking = (getattr(message, "additional_kwargs", None) or {}).get("reasoning_content")
        self.runtime.reply_streamed(
            text if isinstance(text, str) else "",
            thinking if isinstance(thinking, str) else "",
        )

    async def on_llm_end(self, response, *, run_id, **kwargs):
        self._replies.discard(run_id)

    async def on_llm_error(self, error, *, run_id, **kwargs):
        self._replies.discard(run_id)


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
            "set_playback",
            "ask_user",
            *(("recall_runs",) if self.runtime.memory else ()),
            *caps.tools,
            *(t.name for t in self.training_contracts()),
        }

    def unavailable(self, name):
        if self.discovered and (job := self.runtime.active_training()) is not None:
            return (
                f"Training job {job} is running. Until it finishes, only wait_for_training, "
                "training_report, training_status and cancel_training are available."
            )
        # A tool can be in more than one group (add_object is in objects and world): name
        # each, the smallest first, since every tool of the loaded group goes with each call.
        groups = sorted(
            (g for g, tools in TOOL_GROUPS.items() if name in {t.name for t in tools}),
            key=lambda g: len(TOOL_GROUPS[g]),
        )
        if name in {t.name for t in (*TOOL_CONTRACTS, *LANGUAGE_CONTRACTS, *TRAINING_CONTRACTS)}:
            groups.insert(0, "core")
        if not groups:
            return f"There is no tool named {name}."
        if self.discovered and self.group in groups:
            return f"{name} is unsupported for the selected entity, device or setup."
        load = (
            "discover_tools({})"
            if groups[0] == "core"
            else " or ".join(f"discover_tools(group='{g}')" for g in groups)
        )
        return f"{name} is not loaded. Call {load} first."

    def group_contracts(self):
        contracts = TOOL_GROUPS.get(self.group, ())
        snapshot = self.runtime.environment.observe()
        if self.group == "datasets":
            # Stage simple scenes, acquire and execute without losing the recorder
            # controls each time the model needs a sensor or a robot action.
            names = {
                "list_robots",
                "spawn_robot",
                "select_robot",
                "list_cameras",
                "add_camera",
                "add_object",
                "simulate",
            }
            caps = self.runtime.environment.capabilities(self.runtime.selected_id)
            if any(
                e.id == self.runtime.selected_id and e.asset_id == "unitree_go2"
                for e in snapshot.scene.entities
            ):
                names.add("walk_go2")
            if "move_joints" in caps.tools:
                names.add("move_joints")
            return (*contracts, *(tool for tool in ALL_TOOL_CONTRACTS if tool.name in names))
        if self.group == "objects":
            # An object edit usually ends by letting the robot settle; that needs no second load.
            return (*contracts, *(tool for tool in LANGUAGE_CONTRACTS if tool.name == "simulate"))
        if self.group == "assets":
            if self.runtime.environments is None:
                return ()
            if not self.runtime.environments.available()[0]:
                return tuple(t for t in contracts if t.name not in BLENDER_TOOLS)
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
        if self.runtime.training is None:
            return ()
        # On the CPU too: there the service limits a job to a small check of the loop.
        if entity and bodies.trainable(entity.asset_id) and snapshot.backend == "mjlab":
            return TRAINING_CONTRACTS
        # Earlier jobs can be read whatever is selected, before any robot is spawned.
        return tuple(c for c in TRAINING_CONTRACTS if c.name in TRAINING_READS)

    def _append(self, name, arguments):
        with self.runtime._lock:
            record = self.runtime._run
            stage = Stage(
                key=f"tool-{len(record.stages) + 1}",
                title=name,
                status="running",
                arguments=arguments,
                started_at=datetime.now(UTC),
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
            elif name == "walk_go2" and result["status"] not in ("completed", "reached"):
                status, changes = "failed", {"message": result["message"]}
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
        self.pending_message = rollout_message(job, seconds, sheet, close)
        return True

    def queue_progress(self, job):
        """Queue frames of a running job's robot; False until it has published motion."""
        drawn = self.runtime.training.progress_frames(job.id)
        if drawn is None:
            return False
        sheet, close, iteration = drawn
        self.pending_message = progress_message(job, iteration, sheet, close)
        return True

    def queue_capture(self, result):
        """Show an image-capable model what the camera it captured actually sees."""
        try:
            data = Path(result["rgb_path"]).read_bytes()
        except (KeyError, OSError) as error:
            result["image"] = f"Image unavailable: {error}"
            return
        self.pending_message = capture_message(result["metadata"], data)
        result["image"] = "The RGB image follows as the next message."

    def reject(self, name, arguments, reason):
        """Record a call that never ran and return its reason to the model."""
        key = self._append(name, arguments)
        self.runtime._stage(key, status="rejected", message=reason)
        return self.count_rejection(reason)

    def count_rejection(self, reason):
        self.rejections += 1
        if self.rejections >= MAX_REJECTIONS:
            # Shown to the person as the failure's reason; the refusal itself was written for
            # the model, so it is quoted as such.
            raise RuntimeError(
                f"Stopped after {self.rejections} rejected tool calls without progress. "
                f"The last refusal: {reason}"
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
            # List only the tools the model can call: without memory, a listed recall_runs
            # sent a run looking for it until the call limit (Failure Matrix F31).
            callable_now = self.available_names()
            contracts = tuple(t for t in contracts if t.name in callable_now)
            self.runtime._stage(
                key, message=f"{len(contracts)} tools · {len(caps.joints)} joint limits"
            )
            return ToolDiscovery.model_validate(
                {
                    "entity_id": caps.entity_id,
                    "scene_id": snapshot.scene.id,
                    "scene_version": snapshot.scene.version,
                    "episode": snapshot.episode,
                    "groups": (
                        "core",
                        *(g for g in TOOL_GROUPS if g != "assets"),
                        *(("assets",) if self.runtime.environments is not None else ()),
                    ),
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
        if name == "recall_runs":
            return memory.recall(self.runtime.records, RecallRuns.model_validate(arguments))
        if name == "ask_user":
            request = AskUser.model_validate(arguments)
            answer = self.runtime.ask(request)
            self.runtime._stage(key, message=f"Answered: {answer}" if answer else "No answer")
            return {
                "answer": answer
                if answer
                # No answer is not consent (Failure Matrix F25): fill in only what the request left
                # open; never put something else in place of what the person asked for.
                else "No answer came. Choose sensible values only for details the request left "
                "open, and list them as assumptions. Do not do something other than what was "
                "asked, such as another target or an action the person did not request: offer it "
                "in your answer instead. Stop if the task cannot be done without the answer."
            }
        if name in {t.name for t in ASSET_CONTRACTS}:
            from .asset_tools import invoke_assets

            return invoke_assets(self.runtime, name, arguments)
        if name in {t.name for t in EXTENSION_CONTRACTS}:
            from .world_tools import invoke_extension

            result = invoke_extension(self.runtime, name, arguments)
            if name == "capture_camera" and self.runtime._vision:
                self.queue_capture(result)
            if name in ("look", "critique"):
                frames = result.pop("frames")
                if self.runtime._vision:
                    self.pending_message = views_message(frames)
                    result["images"] = "The views follow as images, in this order."
                else:
                    result["images"] = "This model cannot see images; rely on check_world."
            return result
        if name in {t.name for t in TRAINING_CONTRACTS}:
            record = self.runtime.snapshot()
            if name == "start_training":
                request = TrainingRequest.model_validate(arguments)
                # Before the approval question: the person never approves a job the CPU refuses.
                if problem := cpu_limit(request, policy_device_for(snapshot.device)):
                    raise ValueError(problem)
                self.affordable(request)
                # Asked again after a dropped connection, a request must not ask the person
                # to approve a start the slot would refuse; the job already running is named.
                running = self.runtime.training.running()
                if running is not None and running.agent_run_id != record.id:
                    raise ValueError(busy_message(running))
                approval.training(self.runtime, request)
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
        elif name == "set_playback":
            request = PlaybackRequest.model_validate(arguments)
            if request.playing and snapshot.action and snapshot.action.active:
                raise ValueError("Finish or cancel the active movement first.")
            snapshot = self.runtime._submit(Command.PLAY if request.playing else Command.PAUSE)
            self.runtime.keep_playing = request.playing
        elif name == "simulate":
            request = SimulateRequest.model_validate(arguments)
            if snapshot.action and snapshot.action.active:
                raise ValueError("Finish or cancel the active movement first.")
            self.runtime.keep_playing = False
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
            self.runtime.keep_playing = False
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


def views_message(frames):
    """The world tools' looks: each view named, then its frame."""
    text = (
        "Images in order (User reference is the input photograph or drawing): "
        + ", ".join(view for view, _ in frames)
        + ". Judge them against the request: is everything asked for there, at real scale, "
        "with real materials, lit like the place and time asked for, nothing floating or "
        "through anything, and the robot's way clear?"
    )
    return HumanMessage(
        content=[{"type": "text", "text": text}, *(jpeg_block(d) for _, d in frames)]
    )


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
        # Groups a turn asked discover_tools for, when it asked for more than one.
        self.loads = ()
        self.model_calls = 0
        self.tool_calls = 0
        self.last = None
        self.continued = False
        self.closing = False
        # The last request failed in a way the retry middleware sends again.
        self.recovering = False

    def allowance(self, base):
        runtime = self.toolkit.runtime
        return (
            base
            + CALLS_PER_ATTEMPT * len(runtime._trained)
            + CALLS_PER_GENERATION * runtime._generations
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
            messages = [*messages, pending]
        runtime = self.toolkit.runtime
        left = RUN_SECONDS - runtime.working_seconds()
        calls_left = self.allowance(MODEL_CALLS) - self.model_calls
        if runtime.exhausted or runtime.leaves_no_room() or left <= 0 or calls_left == 0:
            # The budget or the time is spent: no more tools, just the account of what
            # was done.
            allowed = set()
            if not self.closing:
                self.closing = True
                budget = runtime.budget()
                if runtime.exhausted:
                    spent = (
                        f"The spend budget is used up (${budget['spent_usd']:.2f} of "
                        f"${budget['limit_usd']:.2f})."
                    )
                elif runtime.leaves_no_room():
                    spent = (
                        f"The spend budget has room for this answer only "
                        f"(${budget['spent_usd']:.2f} of ${budget['limit_usd']:.2f} spent)."
                    )
                elif not calls_left:
                    spent = "This is the final model call."
                else:
                    spent = f"This run's {RUN_SECONDS // 60} minutes of working time are up."
                messages = [
                    *messages,
                    HumanMessage(
                        f"{spent} Make no more tool calls: report what was built, validated "
                        "and loaded, what is still training, and what remains."
                    ),
                ]
        elif calls_left <= 4:
            messages = [
                *messages,
                HumanMessage(
                    f"After this reply only {calls_left} model calls remain. Finish essential "
                    "checks and report the result. Defer optional refinements."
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
        if (flood := len(self._message(response).tool_calls)) > CALLS_PER_REPLY:
            response = await self._call(
                handler,
                retry=True,
                request=request.override(
                    messages=[
                        *request.messages,
                        AIMessage(content=""),
                        HumanMessage(
                            f"Your reply asked for {flood} tool calls at once, so none ran. "
                            "Make one tool call per turn, except lookups that change nothing."
                        ),
                    ]
                ),
            )
            if (again := len(self._message(response).tool_calls)) > CALLS_PER_REPLY:
                raise RuntimeError(
                    f"The model asked for {flood}, then {again} tool calls in one reply; none "
                    "ran, and nothing in the scene changed. Try again, or choose another model."
                )
        if not self._unusable(response):
            if self._announces_action(response, allowed) and not self.continued:
                # A reply that only says what it will do next ends the run with nothing
                # done; ask once for the call itself.
                self.continued = True
                response = await self._call(
                    handler,
                    retry=True,
                    request=request.override(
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
        response = await self._call(handler, retry, retry=True)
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

    async def _call(self, handler, request, *, retry=False):
        runtime = self.toolkit.runtime
        started = datetime.now(UTC)
        retry, self.recovering = retry or self.recovering, False
        try:
            response = await handler(request)
        except Exception as error:
            # A provider or network failure is part of the trace too, and the request sent
            # again after it is marked as a retry.
            runtime.charge(None, started=started, retry=retry, error=describe_error(error))
            self.recovering = transient(error)
            # Sent again, the request must carry the closing instruction again.
            self.closing = False
            raise
        trace_reply(response)
        runtime.charge(self._message(response), started=started, retry=retry)
        return response

    @staticmethod
    def _message(response):
        return response.result[-1] if isinstance(response, ModelResponse) else response

    @classmethod
    def _text(cls, response):
        message = cls._message(response)
        return message.text.strip() if isinstance(message, AIMessage) else ""

    @classmethod
    def _announces_action(cls, response, tools=()):
        """Whether a text-only reply ends by announcing a step instead of taking it: its last
        line, or one of that line's last two clauses, opens with an announcement, or a clause
        opens with the name of a tool the model could have called ("simulate a few seconds")."""
        message = cls._message(response)
        if not isinstance(message, AIMessage) or message.tool_calls:
            return False
        lines = [line for line in cls._text(response).splitlines() if line.strip()]
        if not lines:
            return False
        clauses = [clause.strip() for clause in CLAUSES.split(lines[-1]) if clause.strip()][-2:]
        names = {name.lower() for name in tools}
        return any(
            ANNOUNCEMENT.match(text) or text.split()[0].strip(",").lower() in names
            for text in (lines[-1], *clauses)
        )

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
        # discover_tools changes nothing in the world, but it changes which tools the model has,
        # and one group is bound at a time: two loads in one turn would leave only the last one
        # bound, without saying so (Failure Matrix F24).
        loads = [
            call["args"].get("group", "core") for call in calls if call["name"] == "discover_tools"
        ]
        self.loads = tuple(loads) if len(loads) > 1 else ()
        self.parallel = len(calls) > 1 and (
            bool(self.loads) or any(call["name"] not in READ_ONLY for call in calls)
        )

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        self.tool_calls += 1
        if self.parallel and self.loads:
            reason = (
                "One tool group is bound at a time, so loading "
                f"{', '.join(self.loads)} in one turn would leave only the last. None of this "
                "turn's calls ran. Call discover_tools once, for the group whose tools you need "
                "next."
            )
        elif self.parallel:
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
    prompt = SYSTEM_PROMPT if runtime.memory else SYSTEM_PROMPT.replace(MEMORY_RULE, "")
    if _RECORDING_WORDS.search(runtime.snapshot().request.prompt):
        toolkit.group, toolkit.discovered = "datasets", True
        prompt += (
            "\nThe datasets group is already loaded for this message. Observe the scene first."
        )
    model = runtime._model_factory() if runtime._model_factory else runtime._connection.build()
    graph = create_agent(
        model=model,
        tools=toolkit.bindings(),
        system_prompt=prompt + budget_guidance(runtime),
        middleware=[
            # Outermost, so each attempt passes the gate and is recorded in the trace.
            ModelRetryMiddleware(
                max_retries=RETRIES,
                retry_on=transient,
                on_failure="error",
                initial_delay=RETRY_DELAY,
                backoff_factor=2.0,
                max_delay=30.0,
            ),
            CapabilityGate(toolkit),
            ContextEditingMiddleware(
                edits=[
                    ClearToolUsesEdit(
                        trigger=CONTEXT_TRIGGER,
                        keep=CONTEXT_KEEP,
                        exclude_tools=("ask_user",),
                        placeholder=CLEARED,
                    )
                ]
            ),
            ModelCallLimitMiddleware(run_limit=CALL_CEILING, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=CALL_CEILING, exit_behavior="error"),
        ],
        # No checkpoints: accepted physical operations must not replay. Only model
        # requests are retried, above.
    )
    request = runtime.snapshot().request
    content = f"Selected entity instance: {request.entity_id}\nTask: {request.prompt}"
    if request.reference:
        from ..worlds.tools import assets_of

        if not runtime._vision:
            raise ValueError("Choose an image-capable model to use the attached scene reference.")
        content = [
            {
                "type": "text",
                "text": content + "\nUse the attached scene reference for "
                "proportions, working relationships and framing.",
            },
            jpeg_block(assets_of(runtime).read(request.reference)),
        ]
    task = asyncio.create_task(
        graph.ainvoke(
            {
                "messages": [
                    *runtime.conversation,
                    {
                        "role": "user",
                        "content": content,
                    },
                ]
            },
            # Graph steps, about six per model call: only a backstop, so the call
            # limits are what end a run, with their own message.
            config={"recursion_limit": 8 * CALL_CEILING, "callbacks": [ReplyStream(runtime)]},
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
        # A movement succeeds when its joints reach their targets; that says nothing about
        # the task as a whole (a robot can tip over while a joint arrives).
        reached = "reached its joint target" if count == 1 else "reached their joint targets"
        return f"{summary} · {count} movement{'s' if count != 1 else ''} {reached}." + (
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
        if transient(error):
            # The retries are spent: the provider is down or limiting, not misconfigured.
            raise RuntimeError(
                f"{runtime._connection.label} did not answer after {RETRIES + 1} attempts "
                f"({describe_error(error)[:200]}). Nothing in the scene was changed by the "
                "failed requests; send the request again in a minute, or choose another model."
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
