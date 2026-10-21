"""Training reports: what a job did, condensed for the agent deciding what to change."""

from uuid import uuid4

import pytest
from workshop.training import templates
from workshop.training.models import (
    Check,
    EpisodeEnding,
    Measurement,
    TaskEvaluation,
    TrainingJob,
    TrainingRequest,
)
from workshop.training.report import report


def evaluation(survival, distance, endings=()):
    return TaskEvaluation(
        spec_id="walk",
        seed=1042,
        environments=8,
        seconds=20,
        survival_fraction=survival,
        measures={"distance": Measurement(title="Forward distance", unit="m", value=distance)},
        checks=(
            Check(measure="survival", at_least=0.875, value=survival, passed=survival >= 0.875),
            Check(measure="distance", above=6, value=distance, passed=distance > 6),
        ),
        passed=False,
        endings=endings,
    )


def test_a_report_says_what_failed_how_and_how_training_went(tmp_path):
    from torch.utils.tensorboard import SummaryWriter

    with SummaryWriter(str(tmp_path)) as writer:
        for it in range(101):
            writer.add_scalar("Train/mean_reward", it / 10, it)
            writer.add_scalar("Train/mean_episode_length", 500 + 5 * it, it)
            writer.add_scalar("Episode_Reward/upright", 0.5, it)
            # mjlab counts the robots each termination ended in a reset.
            writer.add_scalar("Episode_Termination/time_out", 3, it)
            writer.add_scalar("Episode_Termination/fell_over", 1, it)
            writer.add_scalar("Curriculum/terrain_levels/mean", it / 50, it)
    (tmp_path / "params").mkdir()
    (tmp_path / "params" / "env.yaml").write_text(
        "decimation: 4\nsim:\n  mujoco:\n    timestep: 0.005\n"
    )
    spec = templates.load("walk")
    endings = (
        EpisodeEnding(
            environment=1,
            time=1.4,
            terminations=("fell_over",),
            touching=("base touched ground", "FL_calf touched ground"),
        ),
        EpisodeEnding(
            environment=3,
            time=1.6,
            terminations=("fell_over",),
            touching=("base touched ground",),
        ),
        EpisodeEnding(environment=5, time=3.0, terminations=("fell_over", "body_too_low")),
    )
    job = TrainingJob(
        entity_id="go2_1",
        agent_run_id=uuid4(),
        scene_id="scene",
        scene_version=0,
        episode=0,
        request=TrainingRequest(iterations=100),
        spec=spec,
        spec_sha256=spec.sha256,
        device="cuda:0",
        directory=str(tmp_path),
        status="succeeded",
        iteration=100,
        evaluation=evaluation(0.625, 2.5, endings),
        baseline=evaluation(1.0, 0.0),
    )
    found = report(job)
    assert found["status"] == "succeeded" and found["passed"] is False
    assert found["requirements"] == [
        {"requirement": "Survival ≥ 0.875", "measured": 0.625, "at_start": 1.0, "passed": False},
        {
            "requirement": "Forward distance > 6 m",
            "measured": 2.5,
            "at_start": 0.0,
            "passed": False,
        },
    ]
    assert found["measures"] == {"Forward distance (m)": {"measured": 2.5, "at_start": 0.0}}
    assert found["test_episodes"] == {
        "episodes": 8,
        "seconds": 20.0,
        "failed": 3,
        "ended_by": [
            {
                "terminations": "fell_over",
                "episodes": 2,
                "at_seconds": [1.4, 1.6],
                # In how many of those episodes the robot touched each thing.
                "touching": {"base touched ground": 2, "FL_calf touched ground": 1},
            },
            {"terminations": "fell_over + body_too_low", "episodes": 1, "at_seconds": [3.0, 3.0]},
        ],
    }
    learning = found["learning"]
    assert learning["iterations"] == [0, 25, 50, 75, 100]
    # Each point averages the iterations around it: 48 to 52 around the middle.
    assert learning["mean_reward"] == pytest.approx([0.1, 2.5, 5.0, 7.5, 9.9])
    # 505 steps of 4 × 5 ms at the start.
    assert learning["episode_seconds"][0] == pytest.approx(10.1)
    assert "episode_steps" not in learning
    assert learning["rewards"] == {"upright": [0.5] * 5}
    assert learning["terminations"] == {"time_out": [0.75] * 5, "fell_over": [0.25] * 5}
    assert learning["curriculum"]["terrain_levels/mean"][-1] == pytest.approx(1.98)


def test_a_job_that_has_not_learned_yet_reports_its_state(tmp_path):
    spec = templates.load("walk")
    job = TrainingJob(
        entity_id="go2_1",
        agent_run_id=uuid4(),
        scene_id="scene",
        scene_version=0,
        episode=0,
        request=TrainingRequest(),
        spec=spec,
        spec_sha256=spec.sha256,
        device="cuda:0",
        directory=str(tmp_path / "missing"),
    )
    found = report(job)
    assert found["status"] == "starting" and found["progress"]["iteration"] == 0
    assert "learning" not in found and "passed" not in found
