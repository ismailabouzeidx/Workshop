"""Experiment memory: earlier runs are found by words or joint, and only what they measured
comes back. Searched over real run records saved by the held-out v2 batch."""

import json
import shutil
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from test_agent import wait_for
from test_language_agent import ToolModel, call, language_request, world  # noqa: F401
from workshop.agents.environment import SessionEnvironment
from workshop.agents.memory import RecallRuns, recall
from workshop.agents.models import RunRecord
from workshop.agents.runtime import AgentRuntime

RUNS = Path(__file__).resolve().parents[2] / "eval" / "results" / "2026-12-03-heldout-v2" / "runs"
HIP = "d1054343-dd01-4f56-9186-8289954575ad"  # v2-hip-0.12: front-right hip to 0.12 and back.
CALF = "7a237356-b16f-4204-a434-b3a7163504dc"  # v2-calf-then-hip: the calf stopped short.
GO1 = "1043116e-6aa5-4386-af0d-ee9f8494d185"  # v2-go1-thigh: "Spawn a Go1 beside the Go2, ..."


def saved(tmp_path, *run_ids) -> Path:
    records = tmp_path / "runs"
    records.mkdir()
    for run_id in run_ids:
        shutil.copy(RUNS / f"{run_id}.json", records / f"{run_id}.json")
    return records


def test_earlier_runs_are_found_by_words_or_joint_with_their_measurements(tmp_path):
    records = saved(tmp_path, HIP, CALF)
    (calf,) = recall(records, RecallRuns(query="calf"))["runs"]
    assert calf["run_id"] == CALF and calf["status"] == "completed"
    assert calf["acceptance"].startswith("Needs review")
    moved = {name for movement in calf["movements"] for name in movement["targets"]}
    assert {"FL_calf_joint", "RR_hip_joint"} <= moved
    assert any("FL_calf_joint at -1.69" in m["measured"] for m in calf["movements"])
    (hip,) = recall(records, RecallRuns(joint="FR_hip_joint"))["runs"]
    assert hip["run_id"] == HIP
    assert hip["movements"][0]["targets"] == {"FR_hip_joint": 0.12}
    assert len(recall(records, RecallRuns(limit=1))["runs"]) == 1
    assert recall(records, RecallRuns(query="camera"))["runs"] == []


@pytest.mark.failure("F32")
def test_a_search_finds_the_run_without_every_word_and_says_when_none_matched(tmp_path):
    """In the memory rerun, "spawn robot" found nothing, because the earlier request said
    "Spawn a Go1", and the agent told the person that the project had no earlier runs."""
    records = saved(tmp_path, HIP, GO1)
    found = recall(records, RecallRuns(query="spawn robot"))["runs"]
    assert [run["run_id"] for run in found] == [GO1]
    for query, order in (("go1 thigh settle", [GO1, HIP]), ("front-right hip settle", [HIP, GO1])):
        # Both runs match "settle"; the one that matches more words comes first.
        assert [run["run_id"] for run in recall(records, RecallRuns(query=query))["runs"]] == order
    none = recall(records, RecallRuns(query="camera"))
    assert none["runs"] == [] and "None of the 2 earlier runs" in none["note"]
    assert "None of" not in recall(tmp_path / "empty", RecallRuns(query="camera"))["note"]


def test_memory_returns_measurements_never_the_earlier_answer(tmp_path):
    records = saved(tmp_path, CALF)
    (records / "broken.json").write_text("not a record")
    answer = RunRecord.model_validate_json((RUNS / f"{CALF}.json").read_text()).run.model_response
    result = recall(records, RecallRuns())
    assert [run["run_id"] for run in result["runs"]] == [CALF]  # The broken file is skipped.
    assert answer and answer[:80] not in json.dumps(result)
    assert "not measurements" in result["note"]


def test_the_agent_recalls_earlier_runs_and_memory_can_be_turned_off(world, tmp_path):  # noqa: F811
    records = saved(tmp_path, HIP)
    for memory in (True, False):
        model = ToolModel(
            responses=[
                call("discover_tools"),
                call("recall_runs", {"query": "hip"}),
                AIMessage(content="Done."),
            ]
        )
        runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda m=model: m)
        runtime.records, runtime.memory = records, memory
        try:
            runtime.start(language_request(world, "Repeat my last hip move."))
            wait_for(lambda r=runtime: not r.working)
            stage = runtime.snapshot().stages[1]
            if memory:
                assert stage.status == "succeeded" and stage.result["runs"][0]["run_id"] == HIP
            else:
                assert stage.status == "rejected" and "recall_runs" not in model.bindings[-1]
        finally:
            runtime.close()
