"""The offline evaluation gate: saved runs keep their verdicts unless the record is updated."""

import json

from workshop.benchmark.gate import GATE, differences, verdicts


def test_every_saved_run_is_judged_as_on_record():
    changed = differences(json.loads(GATE.read_text(encoding="utf-8")), verdicts())
    assert not changed, "\n".join(
        [*changed, "Intended? Run scripts/run-benchmark.sh gate --update and commit the diff."]
    )


def test_a_changed_verdict_names_its_run_and_what_changed():
    run = {"task": "held-hip-0.10", "condition": "agent", "success": True}
    expected = {"batch": {"6df8ce5c-0000": {**run, "acceptance": "accepted"}}}
    actual = {"batch": {"6df8ce5c-0000": {**run, "acceptance": "needs_review"}}}
    assert differences(expected, actual) == [
        "batch 6df8ce5c held-hip-0.10/agent: acceptance accepted -> needs_review"
    ]
    assert differences(expected, {}) == ["batch: batch on record is gone"]
    assert differences(expected, expected) == []
