from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from pydantic import ValidationError

from .adapters.demo import DemoExecutor, DemoPlanner
from .agents.ollama import OllamaAgent, OllamaAgentConfig
from .orchestrator import CandidatePlanningRejected, Orchestrator, RequestRejected
from .parser import NaturalLanguageParser
from .schemas import BatchRequest
from .science.workflow import SageWorkflowExecutor


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def _load_request(path: str | Path) -> BatchRequest:
    return BatchRequest.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _batch_payload(orchestrator: Orchestrator, batch_id: str) -> dict[str, Any]:
    batch = orchestrator.store.get_batch(batch_id)
    return {
        **asdict(batch),
        "status": batch.status.value,
        "artifact_dir": str(batch.artifact_dir),
        "counts": orchestrator.store.counts(batch_id),
        "jobs": [
            {
                **asdict(job),
                "status": job.status.value,
            }
            for job in orchestrator.store.list_jobs(batch_id)
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sage-ai", description="SAGE_AI prototype v2")
    parser.add_argument(
        "--data-dir",
        default=os.getenv("SAGE_AI_DATA", "sage_ai_data_v2"),
        help="Persistent database and batch artifact directory.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("init", help="Initialize the local durable queue.")

    validate = commands.add_parser("validate", help="Validate a batch request JSON file.")
    validate.add_argument("request")

    submit = commands.add_parser("submit", help="Plan and queue a request.")
    submit.add_argument("request")
    submit.add_argument("--demo", action="store_true", help="Use dependency-free demo candidates.")
    submit.add_argument("--confirm-review", action="store_true")

    work = commands.add_parser("work", help="Run the single sequential worker.")
    work.add_argument("--demo", action="store_true", help="Use the demo executor.")
    work.add_argument("--once", action="store_true", help="Process at most one job.")
    work.add_argument(
        "--watch",
        action="store_true",
        help="Keep watching the durable queue until Ctrl+C.",
    )
    work.add_argument("--poll-seconds", type=float, default=2.0)

    status = commands.add_parser("status", help="Show a batch and its jobs.")
    status.add_argument("batch_id")

    commands.add_parser("list", help="List recent batches.")

    cancel = commands.add_parser("cancel", help="Finish the current job and cancel queued jobs.")
    cancel.add_argument("batch_id")

    approve = commands.add_parser("approve", help="Activate generated source or candidate choices.")
    approve.add_argument("batch_id")
    approve.add_argument("selection_group", choices=["source", "candidate"])
    approve.add_argument("candidate_ids", nargs="+")

    events = commands.add_parser("events", help="Show persisted batch events.")
    events.add_argument("batch_id")
    events.add_argument("--after", type=int, default=0)

    interpret = commands.add_parser("interpret", help="Parse a request with local Ollama.")
    interpret.add_argument("text")
    interpret.add_argument("--model", default="qwen3.5:4b-q4_K_M")
    interpret.add_argument("--endpoint", default="http://127.0.0.1:11434")
    interpret.add_argument("--as-request", action="store_true")

    unload = commands.add_parser("unload-agent", help="Release the Ollama model from memory.")
    unload.add_argument("--model", default="qwen3.5:4b-q4_K_M")
    unload.add_argument("--endpoint", default="http://127.0.0.1:11434")

    demo = commands.add_parser("demo", help="Run a complete dependency-free queue demonstration.")
    demo.add_argument("--jobs", type=int, default=5)
    demo.add_argument(
        "--cancel-after",
        type=int,
        default=None,
        help="Process this many jobs, then cancel the rest.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    orchestrator = Orchestrator(args.data_dir)

    try:
        if args.command == "init":
            _print_json({"database": str(orchestrator.store.path), "status": "ready"})
        elif args.command == "validate":
            request = _load_request(args.request)
            _print_json(orchestrator.rules.evaluate(request).model_dump(mode="json"))
        elif args.command == "submit":
            request = _load_request(args.request)
            if args.demo:
                batch = orchestrator.submit(
                    request,
                    planner=DemoPlanner(),
                    confirm_review=args.confirm_review,
                )
            else:
                batch = orchestrator.submit_request(
                    request,
                    confirm_review=args.confirm_review,
                )
            _print_json(_batch_payload(orchestrator, batch.id))
        elif args.command == "work":
            executor = DemoExecutor() if args.demo else SageWorkflowExecutor()
            worker = orchestrator.worker(executor)
            recovered = worker.recover_interrupted()
            processed = 0
            if args.watch and not args.once:
                try:
                    while True:
                        if worker.run_once():
                            processed += 1
                        else:
                            time.sleep(max(0.2, float(args.poll_seconds)))
                except KeyboardInterrupt:
                    pass
            else:
                processed = worker.run_until_idle(max_jobs=1 if args.once else None)
            _print_json({"recovered": recovered, "processed": processed})
        elif args.command == "status":
            _print_json(_batch_payload(orchestrator, args.batch_id))
        elif args.command == "list":
            _print_json(
                [
                    {
                        "id": batch.id,
                        "name": batch.name,
                        "status": batch.status.value,
                        "counts": orchestrator.store.counts(batch.id),
                        "artifact_dir": str(batch.artifact_dir),
                    }
                    for batch in orchestrator.store.list_batches()
                ]
            )
        elif args.command == "cancel":
            batch = orchestrator.cancel(args.batch_id)
            _print_json(_batch_payload(orchestrator, batch.id))
        elif args.command == "approve":
            batch = orchestrator.approve_selection(
                args.batch_id,
                selection_group=args.selection_group,
                selected_candidate_ids=args.candidate_ids,
            )
            _print_json(_batch_payload(orchestrator, batch.id))
        elif args.command == "events":
            _print_json(orchestrator.store.list_events(args.batch_id, after_sequence=args.after))
        elif args.command == "interpret":
            agent = OllamaAgent(OllamaAgentConfig(model=args.model, endpoint=args.endpoint))
            natural_parser = NaturalLanguageParser(agent)
            intent = natural_parser.parse(args.text)
            output: dict[str, Any] = {"intent": intent.model_dump(mode="json")}
            if args.as_request and intent.status == "ready":
                output["request"] = natural_parser.to_batch_request(intent).model_dump(mode="json")
            _print_json(output)
        elif args.command == "unload-agent":
            OllamaAgent(OllamaAgentConfig(model=args.model, endpoint=args.endpoint)).unload()
            _print_json({"model": args.model, "status": "unloaded"})
        elif args.command == "demo":
            if args.jobs < 1:
                parser.error("--jobs must be at least 1")
            request = BatchRequest.model_validate(
                {
                    "name": "Sequential queue demonstration",
                    "source": {
                        "kind": "materials_project",
                        "value": "mp-demo",
                        "structure_kind": "slab",
                    },
                    "substitutions": [
                        {
                            "host": "Ni",
                            "dopants": ["Fe"],
                            "depth": "surface",
                            "max_candidates_per_dopant": args.jobs,
                        }
                    ],
                    "limits": {"atom_limit": 200, "max_jobs": args.jobs},
                    "metadata": {"demo_candidates_per_dopant": args.jobs},
                }
            )
            batch = orchestrator.submit(request, planner=DemoPlanner())
            worker = orchestrator.worker(DemoExecutor())
            if args.cancel_after is None:
                worker.run_until_idle()
            else:
                worker.run_until_idle(max_jobs=max(0, args.cancel_after))
                orchestrator.cancel(batch.id)
            _print_json(_batch_payload(orchestrator, batch.id))
    except RequestRejected as exc:
        _print_json(exc.report.model_dump(mode="json"))
        raise SystemExit(2) from exc
    except CandidatePlanningRejected as exc:
        _print_json(exc.report.model_dump(mode="json"))
        raise SystemExit(2) from exc
    except (ValidationError, ValueError, RuntimeError, KeyError) as exc:
        _print_json({"error": f"{type(exc).__name__}: {exc}"})
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main(sys.argv[1:])
