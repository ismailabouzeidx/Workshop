"""Held-out evaluation by a task's own measures and requirements.

Each measure is an expression read in every environment after reset and after each
policy step. Its aggregate per environment (mean after the warm-up, final value,
change, rise or whether it ever held) is averaged over the environments. A measure
"across" parts, such as each foot, is aggregated part by part and then reduced to its
lowest or highest part. Survival is the share of environments with no failure
termination; mjlab resets failed ones at once, so "ever" stops counting an
environment when it fails. Each failure is kept with its time, the termination terms
that ended it and what the robot touched other than with its feet, so a failed
evaluation says how it failed.
"""

import math
import re
import weakref

from mjlab.managers.recorder_manager import RecorderTerm

from .expressions import ExpressionError, Quantities, as_float


class Touching(RecorderTerm):
    """What each robot about to be reset touches other than with its feet, such as
    "FL_calf touched pitch": mjlab resets a failed robot inside its step, before
    evaluation can look. `Touching.of[env].found` holds them by environment."""

    # mjlab copies a term's parameters, so the recorder cannot fill a container it is
    # handed; evaluation finds it by its environment instead.
    of = weakref.WeakKeyDictionary()

    def __init__(self, cfg, env):
        import mujoco
        import torch

        super().__init__(cfg, env)
        self.found = {}
        Touching.of[env] = self
        model = env.sim.mj_model
        geoms = range(model.ngeom)
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in geoms]
        owners = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
            for g in geoms
        ]
        # A foot is its own shape and the rest of its sole, such as a humanoid's corners.
        feet = re.compile(rf"robot/({'|'.join(map(re.escape, cfg.params['feet']))})(_sole\d+)?")
        self.robot = torch.tensor([n.startswith("robot/") for n in names])
        self.part = torch.tensor([n.startswith("robot/") and not feet.fullmatch(n) for n in names])
        # A robot part by its body; anything else by its own name, or its body's.
        self.label = [
            owner.removeprefix("robot/") if name.startswith("robot/") else name or owner
            for name, owner in zip(names, owners, strict=True)
        ]

    def record_pre_reset(self, env_ids):
        import torch

        contact = self._env.sim.data.contact
        count = int(torch.as_tensor(self._env.sim.data.nacon).reshape(-1)[0])
        geoms = torch.as_tensor(contact.geom)[:count].cpu()
        worlds = torch.as_tensor(contact.worldid)[:count].cpu()
        touching = torch.as_tensor(contact.dist)[:count].cpu() <= 0.001
        for env in env_ids.tolist():
            found = set()
            for a, b in geoms[(worlds == env) & touching].tolist():
                for part, other in ((a, b), (b, a)):
                    if self.part[part] and not self.robot[other]:
                        found.add(f"{self.label[part]} touched {self.label[other]}")
            self.found[env] = tuple(sorted(found))


class Meter:
    def __init__(self, spec, programs, env, world):
        import torch

        self.evaluation = spec.evaluation
        self.programs = programs
        self.env = env
        self.world = world
        self.memo = {}
        self.warmup = round(self.evaluation.warmup_seconds / env.step_dt)
        self.alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.counted = 0
        self.endings = []

    def read(self):
        quantities = Quantities(self.env, self.memo, self.world)
        values = {}
        for name, program in self.programs.items():
            value = as_float(program.evaluate(quantities))
            if value.ndim == 0:
                value = value.expand(self.env.num_envs)
            if self.evaluation.measures[name].across is None:
                if value.shape != (self.env.num_envs,):
                    raise ExpressionError(
                        f"Measure {name!r} gives {tuple(value.shape[1:])} values per "
                        "environment; reduce it to one with sum(), mean(), norm(), any() or "
                        "all(), or set across to keep its lowest or highest part."
                    )
            else:
                value = value.reshape(self.env.num_envs, -1)
            values[name] = value
        return values

    def start(self):
        import torch

        values = self.read()
        self.first = {name: value.clone() for name, value in values.items()}
        self.last = dict(self.first)
        self.peak = dict(self.first)
        self.total = {name: torch.zeros_like(value) for name, value in values.items()}
        self.ever = {
            name: torch.zeros_like(value, dtype=torch.bool) for name, value in values.items()
        }

    def step(self, index, failed, terms=None, touching=None):
        """Read the measures after a policy step. `terms` maps each failure
        termination to whether it holds in each environment this step; `touching`,
        what each environment's robot touched as it was reset."""
        import torch

        for environment in (failed & self.alive).nonzero().flatten().tolist():
            self.endings.append(
                {
                    "environment": environment,
                    "time": round((index + 1) * self.env.step_dt, 4),
                    "terminations": tuple(
                        name for name, holds in (terms or {}).items() if bool(holds[environment])
                    ),
                    "touching": (touching or {}).get(environment, ()),
                }
            )
        self.alive &= ~failed
        counted = index >= self.warmup
        self.counted += counted
        for name, value in self.read().items():
            # A quantity can be a view of mjlab's state, which the next step overwrites.
            self.last[name] = value.clone()
            self.peak[name] = torch.maximum(self.peak[name], value)
            alive = self.alive if value.ndim == 1 else self.alive[:, None]
            self.ever[name] |= alive & value.bool()
            if counted:
                self.total[name] += value

    def results(self):
        """Each measure's value, or None when it is not finite, and survival."""
        values = {}
        for name, measure in self.evaluation.measures.items():
            if measure.over == "mean":
                per_environment = self.total[name] / max(self.counted, 1)
            elif measure.over == "final":
                per_environment = self.last[name]
            elif measure.over == "change":
                per_environment = self.last[name] - self.first[name]
            elif measure.over == "rise":
                per_environment = self.peak[name] - self.first[name]
            else:
                per_environment = self.ever[name].float()
            if measure.across == "min":
                per_environment = per_environment.min(dim=1).values
            elif measure.across == "max":
                per_environment = per_environment.max(dim=1).values
            value = float(per_environment.mean())
            values[name] = value if math.isfinite(value) else None
        values["survival"] = float(self.alive.float().mean())
        return values
