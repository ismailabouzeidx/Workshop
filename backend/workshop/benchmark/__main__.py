"""Command line: run benchmark tasks headless, or report on finished batches.

scripts/run-benchmark.sh run --out eval/results/NAME [--task ID ...] [--condition agent]
scripts/run-benchmark.sh report eval/results/NAME [eval/results/OTHER ...]
scripts/run-benchmark.sh gate [--update]
scripts/run-benchmark.sh trace eval/results/NAME/runs/ID.json
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import get_args

from .report import markdown, report
from .runner import ROOT, run_batch
from .tasks import Task, load_tasks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m workshop.benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run tasks and write a batch folder")
    run.add_argument("--tasks", type=Path, default=ROOT / "eval" / "tasks.json")
    run.add_argument("--out", type=Path, required=True, help="batch folder to create or extend")
    run.add_argument("--task", action="append", default=[], help="task ID (default: all)")
    run.add_argument(
        "--split",
        choices=get_args(Task.model_fields["split"].annotation),
        help="only tasks of this split",
    )
    run.add_argument(
        "--condition",
        action="append",
        choices=(
            "agent",
            "agent-no-memory",
            "rules",
            "scripted",
            "reference",
            "negative",
            "codex",
            "claude-code",
        ),
        help="condition to run (default: agent and scripted)",
    )
    run.add_argument("--model", help="model ID (default: WORKSHOP_AGENT_MODEL)")
    run.add_argument(
        "--serving-provider",
        help="pin OpenRouter to one serving provider, such as anthropic or deepseek, no fallback",
    )
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--device", default=os.environ.get("WORKSHOP_DEVICE", "cuda:0"))
    run.add_argument("--budget", type=float, default=0.10, help="dollar limit per agent run")
    run.add_argument(
        "--max-spend", type=float, help="stop the whole batch once its runs have cost this much"
    )
    run.add_argument("--keep-projects", action="store_true")
    summary = commands.add_parser("report", help="summarize one or more batch folders")
    summary.add_argument("batches", type=Path, nargs="+")
    summary.add_argument(
        "--tasks",
        type=Path,
        default=ROOT / "eval" / "tasks.json",
        help="judge every saved run again with these tasks' checks",
    )
    summary.add_argument(
        "--as-run", action="store_true", help="use the checks stored when each batch ran"
    )
    summary.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    gate = commands.add_parser(
        "gate", help="judge every saved run again and compare with eval/gate.json"
    )
    gate.add_argument(
        "--update", action="store_true", help="write the current verdicts as the record"
    )
    trace = commands.add_parser("trace", help="print one saved run record as a trace")
    trace.add_argument("record", type=Path, help="a run record: eval/results/NAME/runs/ID.json")
    args = parser.parse_args(argv)

    if args.command == "run":
        tasks = load_tasks(args.tasks).select(args.task, args.split)
        run_batch(
            tasks,
            tuple(args.condition or ("agent", "scripted")),
            out=args.out,
            repeats=args.repeats,
            device=args.device,
            model=args.model,
            serving_provider=args.serving_provider,
            budget_usd=args.budget,
            max_spend_usd=args.max_spend,
            keep_projects=args.keep_projects,
        )
        print(markdown([args.out]))
    elif args.command == "trace":
        from .trace import markdown as trace_markdown

        print(trace_markdown(args.record))
    elif args.command == "gate":
        from .gate import GATE, check

        changed = check(update=args.update)
        if args.update:
            print(f"Wrote the current verdicts to {GATE}.")
        elif changed:
            print("Verdicts differ from eval/gate.json:", *changed, sep="\n  ")
            print("If the change is intended, run: scripts/run-benchmark.sh gate --update")
            return 1
        else:
            print("Gate passed: every saved run is judged as on record.")
    else:
        tasks = None if args.as_run else load_tasks(args.tasks)
        if args.json:
            print(json.dumps(report(args.batches, tasks), indent=2))
        else:
            print(markdown(args.batches, tasks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
