"""A curriculum of stages that training moves through as it succeeds.

mjlab's own curricula change settings at training steps chosen before training; this
one moves on when the policy has earned it. Stages run from easiest to hardest and set
rewards, terminations and events differently from the task; after the last stage the
task's own settings hold, and those are what evaluation tests. An episode's success is
a Workshop expression read on its final state: mjlab runs curricula as an episode ends,
before resetting it. Training moves to the next stage once `advance` of the last
`window` ended episodes succeeded, and logs its stage and success rate as curriculum
curves, which training reports show.
"""

import copy
from collections import deque

from .expressions import Quantities, compile_expression


class SuccessStages:
    def __init__(self, cfg, env):
        params = cfg.params
        self.stages = params["stages"]
        self.advance = params["advance"]
        self.program = compile_expression(params["success"]).evaluate
        self.world = params.get("world")
        self.memo = {}
        managers = {
            "rewards": env.reward_manager,
            "terminations": env.termination_manager,
            "events": env.event_manager,
        }
        self.terms = {
            (kind, name): managers[kind].get_term_cfg(name)
            for stage in self.stages
            for kind in managers
            for name in stage.get(kind, {})
        }
        # The task's own settings, which hold after the last stage.
        self.own = {
            key: (getattr(term, "weight", None), copy.deepcopy(term.params))
            for key, term in self.terms.items()
        }
        self.outcomes = deque(maxlen=params["window"])
        self.stage = 0
        self.apply()

    def apply(self):
        """Set every term the stages change to the current stage's settings."""
        current = self.stages[self.stage] if self.stage < len(self.stages) else {}
        for (kind, name), term in self.terms.items():
            weight, params = self.own[(kind, name)]
            change = current.get(kind, {}).get(name, {})
            # mjlab reads a term's params each call, so they change in place.
            term.params.clear()
            term.params.update(copy.deepcopy(params))
            term.params.update(copy.deepcopy(change.get("params", {})))
            if kind == "rewards":
                term.weight = change.get("weight", weight)

    def __call__(self, env, env_ids, **params):
        import torch

        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids or slice(None)]
        # The first reset starts episodes; it ends none.
        ended = env_ids[env.episode_length_buf[env_ids] > 0]
        if len(ended):
            value = self.program(Quantities(env, self.memo, self.world))
            if value.ndim == 0:
                value = value.expand(env.num_envs)
            self.outcomes.extend(value.bool()[ended].tolist())
            earned = sum(self.outcomes) >= self.advance * len(self.outcomes)
            if len(self.outcomes) == self.outcomes.maxlen and earned:
                if self.stage < len(self.stages):
                    self.stage += 1
                    self.apply()
                    self.outcomes.clear()
        rate = sum(self.outcomes) / len(self.outcomes) if self.outcomes else 0.0
        return {"stage": torch.tensor(float(self.stage)), "success": torch.tensor(rate)}
