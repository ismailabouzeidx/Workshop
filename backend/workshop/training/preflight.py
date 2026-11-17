"""Build a task for real on a few environments and step it briefly before training.

A spec that compiles can still fail in the simulator: a term's parameters may not
suit its function, values may be NaN (which mjlab's reward manager silently turns
into zero), or a termination may end every episode at once. Preflight holds the
robot's default pose for a simulated second, reads every reward, termination,
observation and evaluation measure, and reports their ranges and any problem.
"""

import argparse
import math
from pathlib import Path

from .bodies import plan
from .compile import compile_task, environment, fitted, held, measures
from .evaluation import Meter
from .files import write_json
from .models import Preflight, PreflightRequest, TermRange


def summary(kind, name, values):
    import torch

    stacked = torch.stack([v.float().reshape(v.shape[0], -1) for v in values])
    finite = torch.isfinite(stacked)
    kept = stacked[finite]
    return TermRange(
        kind=kind,
        name=name,
        size=stacked.shape[-1],
        finite=bool(finite.all()),
        low=float(kept.min()) if kept.numel() else None,
        high=float(kept.max()) if kept.numel() else None,
        mean=float(kept.mean()) if kept.numel() else None,
    )


def preflight(request: PreflightRequest) -> Preflight:
    import torch

    spec = fitted(request.spec, plan(request.asset_id))
    cfg = compile_task(
        spec,
        asset_id=request.asset_id,
        num_envs=request.environments,
        seed=0,
        scene=request.scene,
        variants=request.variants,
    )
    programs, described = measures(spec, held(request.scene))
    env = environment(cfg, request.device)
    try:
        env.reset()
        rewards, terminations = env.reward_manager, env.termination_manager
        observations = env.observation_manager
        meter = Meter(spec, programs, env, described)
        values = {}
        ended = {
            name: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            for name in terminations.active_terms
        }
        # When each environment first ended, which tells a start in contact from a slow sag.
        first = {name: torch.zeros(env.num_envs, device=env.device) for name in ended}
        # Zero actions hold the default pose: targets are offsets from it.
        hold = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        steps = max(1, round(request.seconds / env.step_dt))
        with torch.inference_mode():
            for step in range(steps):
                env.step(hold)
                for name in rewards.active_terms:
                    term = rewards.get_term_cfg(name)
                    # Called directly: the manager would hide NaN as zero.
                    values.setdefault(("reward", name), []).append(term.func(env, **term.params))
                for name in terminations.active_terms:
                    # A copy: the manager overwrites the same tensor every step.
                    fired = terminations.get_term(name).clone()
                    values.setdefault(("termination", name), []).append(fired)
                    if not terminations.get_term_cfg(name).time_out:
                        first[name][fired & ~ended[name]] = (step + 1) * env.step_dt
                        ended[name] |= fired
                for group, names in observations.active_terms.items():
                    for name in names:
                        term = observations.get_term_cfg(group, name)
                        values.setdefault(("observation", f"{group}/{name}"), []).append(
                            term.func(env, **term.params)
                        )
                for name, value in meter.read().items():
                    values.setdefault(("measure", name), []).append(value)
        terms = tuple(summary(kind, name, series) for (kind, name), series in values.items())
        problems = [
            f"{t.kind} {t.name} is not finite at rest; check its parameters or expression."
            for t in terms
            if not t.finite
        ]
        problems += [
            f"Termination {name} ended every episode while the robot held its default pose, "
            f"each within {float(first[name].max()):.2f} s of its start."
            for name, fired in ended.items()
            if bool(fired.all())
        ]
        return Preflight(
            spec_id=spec.id,
            spec_sha256=request.spec.sha256,
            asset_id=request.asset_id,
            environments=env.num_envs,
            seconds=steps * env.step_dt,
            actions=env.action_manager.total_action_dim,
            observations={
                group: sum(math.prod(size) for size in sizes)
                for group, sizes in observations.group_obs_term_dim.items()
            },
            terms=terms,
            problems=tuple(problems),
            passed=not problems,
        )
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    request = PreflightRequest.model_validate_json(args.request.read_text())
    write_json(args.report, preflight(request).model_dump(mode="json"))


if __name__ == "__main__":
    main()
