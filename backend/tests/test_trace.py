"""Saved run records read as traces: each model decision, its tool calls, what the person was
shown, the checks and the final state, all from the record."""

import re
from pathlib import Path

from workshop.benchmark import trace
from workshop.benchmark.__main__ import main
from workshop.benchmark.runner import ROOT

RESULTS = ROOT / "eval" / "results"
SUCCESS = next((RESULTS / "2026-12-01-heldout" / "runs").glob("15687a2f-*.json"))
FAILURE = next((RESULTS / "2026-12-01-heldout" / "runs").glob("0dce9b1e-*.json"))
SCRIPTED = next((RESULTS / "2026-12-01-f2-before" / "runs").glob("28321045-*.json"))


def tools(text: str) -> list[str]:
    """Each step row's tool, in order; the answer row shows as (answer)."""
    rows = [line for line in text.splitlines() if re.match(r"\| \d* \| ", line)]
    return [re.search(r"`([^`]+)`|\(answer\)", row).group(0).strip("`") for row in rows]


def test_a_successful_run_reads_as_its_decisions_checks_and_final_state(capsys):
    assert main(["trace", str(SUCCESS)]) in (None, 0)
    text = capsys.readouterr().out
    assert "`held-thigh-1.1` (agent)" in text and "front-left thigh to 1.1 radians" in text
    assert tools(text) == [
        "discover_tools", "observe", "simulate", "move_joints", "move_joints", "(answer)",
    ]  # fmt: skip
    assert "FL_thigh_joint→0.8568" in text  # the agent's choice of where "it started"
    assert "**Acceptance line:** Accepted:" in text
    assert "**Task checks** (measured state): passed" in text
    assert "- `go2_1`: tilt 3.6°." in text


def test_a_failed_run_shows_the_rejected_call_the_failed_moves_and_the_review():
    text = trace.markdown(FAILURE)
    # Two calls in one reply share step 1; the gate's rejection is a row of its own.
    assert "| 1 | 12.4 s" in text and "|  |  | tool-2 | `discover_tools` group=robots |" in text
    assert "| tool-4 | `simulate` seconds=2 | rejected | simulate is not loaded." in text
    assert text.count("| failed | Stopped short") == 2
    assert "> Done — the Go2 settled" in text  # the answer as the model wrote it (F17)
    assert "**Acceptance line:** Needs review:" in text
    assert "**Task checks** (measured state): failed" in text


def test_a_scripted_run_has_no_model_and_names_its_movements():
    text = trace.markdown(SCRIPTED)
    assert "the scripted `go2_joint_check` profile, target 0.08 rad" in text
    assert "| 3 | scripted | reach | `Reach joint target` FR_hip_joint→0.08 tolerance=0.03" in text
    assert "**Answer:**" not in text
    assert "rested at 0.0507 (reach)" in text  # F12: reported while the joint still moved


def test_every_saved_run_renders_with_one_row_per_tool_call():
    records = sorted(RESULTS.glob("*/runs/*.json"))
    assert len(records) >= 150
    for path in records:
        record = trace.RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
        text = trace.markdown(path)
        rows = [line for line in text.splitlines() if re.match(r"\| \d* \| ", line)]
        stage_rows = [row for row in rows if row.split(" | ")[2].strip()]
        assert len(stage_rows) == len(record.run.stages), path.name


def test_the_record_link_is_relative_to_the_document_it_goes_in():
    text = trace.markdown(SUCCESS, link_from=ROOT / "docs")
    assert f"](../eval/results/2026-12-01-heldout/runs/{SUCCESS.name})" in text
    assert Path(ROOT / "docs" / f"../eval/results/2026-12-01-heldout/runs/{SUCCESS.name}").is_file()


def test_the_traces_in_the_documentation_are_the_records_as_printed_now():
    document = (ROOT / "docs" / "traces.md").read_text(encoding="utf-8")
    for path in (SUCCESS, FAILURE):
        assert trace.markdown(path, link_from=ROOT / "docs") in document, path.name
