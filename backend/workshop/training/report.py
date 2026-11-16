"""What a training job did, condensed for an agent deciding what to change next.

A report says whether the job's pass requirements held, next to the policy the job
started from; how its failed test episodes ended; and the curves mjlab and RSL-RL
logged while it trained, at five points each: the total reward and each reward term,
episode length, the share of ended episodes each termination ended, curriculum levels,
the task's metrics and the policy's exploration noise. A model reading it can tell what
training paid for, what kept ending episodes and whether the policy was still learning.
"""

import math
from collections import Counter
from pathlib import Path

from .models import TaskEvaluation

# Curve samples: the start, quarters and end of training.
POINTS = (0, 0.25, 0.5, 0.75, 1)
# Each sample averages this share of the run around it, so one noisy iteration does
# not stand for a quarter of training.
WINDOW = 0.05
# Logged groups worth reading, by the names a report gives them.
GROUPS = {
    "Episode_Reward": "rewards",
    "Episode_Termination": "terminations",
    "Curriculum": "curriculum",
    "Metrics": "metrics",
    "Episode_Metrics": "metrics",
}


def significant(value, digits=3):
    if value is None or not math.isfinite(value):
        return None
    return float(f"{value:.{digits}g}")


# Event terms that draw something at random: physics and robot properties, pushes,
# start poses and joints, and moving robots to another terrain patch.
RANDOM_EVENTS = (
    "dr.",
    "mdp.push_",
    "mdp.apply_",
    "mdp.reset_root_state",
    "mdp.reset_joints",
    "mdp.randomize_terrain",
)
RANGES = ("step_height_range", "step_width_range", "roughness_range", "hurdle_height_range")


def variety(job):
    """What training varies, each part as the request or its task set it: the terrain's
    patches and ranges, the generated-world variants, and the events that randomize
    physics, robots and starts. Evaluation varies none of the terrain or worlds."""
    found = {}
    scene = job.training_scene
    if scene is not None and scene.terrain.gridded:
        terrain = scene.terrain
        found["terrain"] = {
            "kind": terrain.kind,
            "patches": terrain.patches,
            "levels": terrain.levels,
            **{name: list(getattr(terrain, name)) for name in RANGES if getattr(terrain, name)},
        }
    if job.variant_scenes and scene is not None and scene.source_environment is not None:
        found["world_variants"] = {
            "job_id": str(scene.source_environment.job_id),
            "seeds": [
                scene.source_environment.seed,
                *(v.source_environment.seed for v in job.variant_scenes),
            ],
        }
    if job.spec is not None:
        events = {
            name: {"term": event.term, "mode": event.mode, "params": event.params}
            for name, event in job.spec.events.items()
            if event.term and event.term.startswith(RANDOM_EVENTS)
        }
        if events:
            found["events"] = events
    return found


def report(job):
    """The job's state, its evaluation if it has one, and its learning curves."""
    learning, seconds = curves(Path(job.directory))
    found = {
        "job_id": str(job.id),
        "status": job.status,
        "message": job.message,
        "task": job.spec.id if job.spec else job.task,
        **({"title": job.spec.title} if job.spec else {}),
        "progress": {
            "iteration": job.iteration,
            "iterations": job.request.iterations,
            "minutes": significant(seconds / 60) if seconds else None,
            "seconds_per_iteration": significant(seconds / job.iteration)
            if seconds and job.iteration
            else None,
        },
        "variety": variety(job),
    }
    if isinstance(job.evaluation, TaskEvaluation) and job.spec is not None:
        found |= evaluation(job)
    if learning:
        step = seconds_per_step(job)
        if step:
            learning["episode_seconds"] = [
                None if steps is None else significant(steps * step)
                for steps in learning.pop("episode_steps")
            ]
        found["learning"] = learning
    return found


def evaluation(job):
    """Each requirement and measure as measured, and as the starting policy measured
    it; and how the test episodes that failed ended."""
    measured, start = job.evaluation, job.baseline
    measures = job.spec.evaluation.measures
    before = isinstance(start, TaskEvaluation)
    checks = {c.measure: c.value for c in start.checks} if before else {}
    rows = []
    for check in measured.checks:
        measure = measures.get(check.measure)
        title, unit = (measure.title, measure.unit) if measure else ("Survival", "")
        rows.append(
            {
                "requirement": check.words(title, unit),
                "measured": significant(check.value),
                "at_start": significant(checks.get(check.measure)),
                "passed": check.passed,
            }
        )
    values = {
        f"{m.title} ({m.unit})" if m.unit else m.title: {
            "measured": significant(m.value),
            "at_start": significant(start.measures[name].value)
            if before and name in start.measures
            else None,
        }
        for name, m in measured.measures.items()
    }
    ended = {}
    for ending in measured.endings:
        ended.setdefault(" + ".join(ending.terminations) or "unrecorded", []).append(ending)
    failed = round((1 - measured.survival_fraction) * measured.environments)
    by = []
    for name, endings in sorted(ended.items(), key=lambda item: -len(item[1])):
        times = [ending.time for ending in endings]
        group = {
            "terminations": name,
            "episodes": len(endings),
            "at_seconds": [min(times), max(times)],
        }
        contacts = Counter(contact for ending in endings for contact in ending.touching)
        if contacts:
            # What the robots touched other than with their feet, and in how many episodes.
            group["touching"] = {contact: n for contact, n in contacts.most_common(6)}
        by.append(group)
    if failed > len(measured.endings):
        # Evaluations recorded before endings were kept.
        by.append({"terminations": "not recorded", "episodes": failed - len(measured.endings)})
    return {
        "passed": measured.passed,
        "requirements": rows,
        "measures": values,
        "test_episodes": {
            "episodes": measured.environments,
            "seconds": significant(measured.seconds),
            "failed": failed,
            "ended_by": by,
        },
    }


def curves(directory):
    """Iteration-indexed scalars of a job's TensorBoard events, sampled at POINTS, and
    the seconds training has taken."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    if not directory.is_dir():
        return {}, None
    events = EventAccumulator(str(directory), size_guidance={"scalars": 0}).Reload()
    tags = events.Tags()["scalars"]
    if "Train/mean_reward" not in tags:
        return {}, None
    rewards = events.Scalars("Train/mean_reward")
    last = max(e.step for e in rewards)
    half = max(1, round(WINDOW * last / 2))

    def sample(tag):
        series = [(e.step, e.value) for e in events.Scalars(tag) if math.isfinite(e.value)]
        points = []
        for share in POINTS:
            near = [v for s, v in series if abs(s - round(share * last)) <= half]
            points.append(significant(sum(near) / len(near)) if near else None)
        return points

    learning = {
        "iterations": [round(share * last) for share in POINTS],
        "mean_reward": sample("Train/mean_reward"),
        "episode_steps": sample("Train/mean_episode_length"),
    }
    if "Policy/mean_std" in tags:
        learning["exploration_noise"] = sample("Policy/mean_std")
    for tag in tags:
        group, _, name = tag.partition("/")
        if group in GROUPS:
            learning.setdefault(GROUPS[group], {})[name] = sample(tag)
    if "terminations" in learning:
        learning["terminations"] = shares(learning["terminations"])
    return learning, rewards[-1].wall_time - rewards[0].wall_time


def shares(counts):
    """mjlab logs how many robots each termination ended per reset; at each sample,
    the share of ended episodes each termination ended."""
    totals = [sum(c[i] or 0 for c in counts.values()) for i in range(len(POINTS))]
    return {
        name: [
            None if value is None or not total else significant(value / total)
            for value, total in zip(values, totals, strict=True)
        ]
        for name, values in counts.items()
    }


def seconds_per_step(job):
    """The control step, from the configuration the job recorded or its spec."""
    import yaml

    recorded = Path(job.directory) / "params" / "env.yaml"
    try:
        cfg = yaml.safe_load(recorded.read_text())
        return cfg["decimation"] * cfg["sim"]["mujoco"]["timestep"]
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        physics = job.spec.physics if job.spec else None
        return physics.decimation * physics.timestep if physics else None
