"""The acceptance rule on real saved runs: what the person is told under the answer."""

from pathlib import Path

import pytest
from scipy.spatial.transform import Rotation
from workshop.agents import acceptance
from workshop.agents.models import RunRecord

HELD_OUT = Path(__file__).parents[2] / "eval" / "results" / "2026-12-01-heldout" / "runs"


def record(run_id):
    return RunRecord.model_validate_json((HELD_OUT / f"{run_id}.json").read_text("utf-8"))


def verdict(saved):
    return acceptance.judge(saved.run, saved.final_state)


def test_the_limit_is_a_fifth_of_the_move_but_never_below_a_hundredth():
    assert acceptance.limit(0.05) == pytest.approx(0.01)
    assert acceptance.limit(-0.08) == pytest.approx(0.016)
    assert acceptance.limit(0.23) == pytest.approx(0.046)
    assert acceptance.limit(0.0) == pytest.approx(0.01)


@pytest.mark.failure("F3", "F17")
def test_failed_movements_need_review_whatever_the_answer_says():
    # Held-out calf task: both movements stopped short, and the answer opened with "Done".
    saved = record("0dce9b1e-a8bc-4b4f-808c-fe0c91d553f7")
    assert saved.run.model_response.startswith("Done")
    result = verdict(saved)
    assert result.status == "needs_review" and result.movements == 2
    assert result.line.startswith(acceptance.REVIEW)
    assert "a movement of go2_1 ended failed" in result.reasons


@pytest.mark.failure("F16")
def test_a_reach_inside_its_tolerance_but_far_short_of_its_move_needs_review():
    # The scripted baseline passed the benchmark: the hip ended 0.025 short of a 0.10 rad
    # target, inside the 0.03 tolerance, yet a quarter of the move short.
    saved = record("dab97352-3589-49a0-8af1-3542901d6e93")
    result = verdict(saved)
    assert result.status == "needs_review"
    assert any(
        reason.startswith("FR_hip_joint ended") and "of its" in reason for reason in result.reasons
    )


def test_movements_within_a_fifth_of_their_move_on_an_upright_robot_are_accepted():
    saved = record("5743d2c1-1175-4081-9352-e24f8fdbe99e")
    result = verdict(saved)
    assert result.status == "accepted" and result.reasons == ()
    assert result.line.startswith(acceptance.ACCEPTED)


@pytest.mark.failure("F1")
def test_a_robot_that_tipped_over_needs_review_even_when_its_joints_arrived():
    saved = record("5743d2c1-1175-4081-9352-e24f8fdbe99e")
    tipped = Rotation.from_euler("x", 30, degrees=True).as_quat(scalar_first=True)
    entities = tuple(
        entity.model_copy(update={"quaternion": tuple(tipped)}) if entity.id == "go2_1" else entity
        for entity in saved.final_state.entities
    )
    final = saved.final_state.model_copy(update={"entities": entities})
    result = acceptance.judge(saved.run, final)
    assert result.status == "needs_review"
    assert result.reasons == ("go2_1 ended tilted 30° (limit 10°)",)


def test_a_run_that_moved_nothing_gets_no_verdict():
    # The agent rightly refused to move a head the robot does not have.
    assert verdict(record("2804bcb7-c8f1-478f-bf37-063292ad77f4")) is None


def test_old_records_without_a_verdict_still_load():
    saved = record("5743d2c1-1175-4081-9352-e24f8fdbe99e")
    assert saved.run.acceptance is None
