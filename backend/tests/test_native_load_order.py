"""Native libraries that must load in a set order, each checked in a fresh process: a wrong
order is a segmentation fault, which would take this test process down with it."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]


def run(code: str) -> subprocess.CompletedProcess:
    # Only Workshop's own path: a host PYTHONPATH (ROS, say) must not change what loads.
    env = {**os.environ, "PYTHONPATH": str(BACKEND), "QT_QPA_PLATFORM": "offscreen"}
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300
    )


@pytest.mark.failure("F33")
@pytest.mark.parametrize(
    "first",
    [
        "workshop.external.colliders",
        # The headless MCP server's own order: its module, then physics, which loads torch.
        "workshop.agents.mcp_server; import workshop.engine",
    ],
)
def test_torch_runs_after_the_modules_that_load_coacd(first):
    result = run(f"import {first}; import torch; print(float(torch.ones(2).sum()))")
    assert result.returncode == 0 and result.stdout.strip() == "2.0", (
        f"exit {result.returncode}\n{result.stderr[-1500:]}"
    )
