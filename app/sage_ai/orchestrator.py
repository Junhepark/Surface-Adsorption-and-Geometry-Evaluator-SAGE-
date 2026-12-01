from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

from .adapters.base import CandidatePlanner, JobExecutor
from .artifacts import ArtifactStore
from .enums import RuleDecision
from .events import Event, EventBus
from .queue import SequentialWorker
from .rules import RuleEngine, RuleReport
from .schemas import BatchRequest, CandidatePlan
from .storage import BatchRecord, SQLiteStore
from .validator import CandidateValidationReport, CandidateValidator


class RequestRejected(ValueError):
    def __init__(self, report: RuleReport) -> None:
        self.report = report
        super().__init__(f"Request is not executable: {report.decision}")


class CandidatePlanningRejected(ValueError):
    def __init__(self, report: CandidateValidationReport) -> None:
        self.report = report
        super().__init__("Candidate planner produced non-executable jobs.")


class Orchestrator:
    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.store = SQLiteStore(self.data_dir / "sage_ai.sqlite3")
        self.artifacts = ArtifactStore(self.data_dir / "batches")
        self.events = EventBus()
        self.events.subscribe(self.store.record_event)
        self.rules = RuleEngine()
        self.validator = CandidateValidator()

    def submit_request(
        self,
        request: BatchRequest,
        *,
        confirm_review: bool = False,
    ) -> BatchRecord:
        """Persist a request before any network or atomistic work starts."""
        report = self.rules.evaluate(request)
        if report.decision == RuleDecision.REJECTED:
            raise RequestRejected(report)
        if report.decision == RuleDecision.NEEDS_REVIEW and not confirm_review:
            raise RequestRejected(report)

        batch_id = uuid4().hex
        batch_dir = self.artifacts.prepare_batch(batch_id, request)
        plan = CandidatePlan(
            candidate_id=f"resolve_{batch_id[:12]}",
            label="Resolve structure source",
            payload={
                "job_type": "resolve_source",
                "request": request.model_dump(mode="json"),
            },
        )
        batch, jobs = self.store.create_batch(
            batch_id=batch_id,
            request=request,
            plans=[plan],
            artifact_dir=batch_dir,
        )
        for job in jobs:
            self.artifacts.write_job_payload(job)
        self.events.publish(
            Event(
                "batch.request_queued",
                batch_id=batch.id,
                payload={"rule_report": report.model_dump(mode="json")},
            )
        )
        return batch

    def approve_selection(
        self,
        batch_id: str,
        *,
        selection_group: str,
        selected_candidate_ids: list[str],
    ) -> BatchRecord:
        batch = self.store.activate_selection(
            batch_id,
            selection_group=selection_group,
            selected_candidate_ids=selected_candidate_ids,
        )
        self.events.publish(
            Event(
                "batch.selection_approved",
                batch_id=batch_id,
                payload={
                    "selection_group": selection_group,
                    "selected_candidate_ids": selected_candidate_ids,
                },
            )
        )
        return batch

    def submit(
        self,
        request: BatchRequest,
        *,
        planner: CandidatePlanner,
        confirm_review: bool = False,
    ) -> BatchRecord:
        report = self.rules.evaluate(request)
        if report.decision == RuleDecision.REJECTED:
            raise RequestRejected(report)
        if report.decision == RuleDecision.NEEDS_REVIEW and not confirm_review:
            raise RequestRejected(report)

        batch_id = uuid4().hex
        batch_dir = self.artifacts.prepare_batch(batch_id, request)
        plans = list(planner.plan(request, batch_id=batch_id, batch_dir=batch_dir))
        if len(plans) > request.limits.max_jobs:
            plans = plans[: request.limits.max_jobs]
        candidate_report = self.validator.evaluate(plans, atom_limit=request.limits.atom_limit)
        if not candidate_report.executable:
            raise CandidatePlanningRejected(candidate_report)
        batch, jobs = self.store.create_batch(
            batch_id=batch_id,
            request=request,
            plans=plans,
            artifact_dir=batch_dir,
        )
        for job in jobs:
            self.artifacts.write_job_payload(job)
        self.events.publish(
            Event(
                "batch.created",
                batch_id=batch.id,
                payload={"jobs": len(jobs), "rule_report": report.model_dump(mode="json")},
            )
        )
        return batch

    def cancel(self, batch_id: str) -> BatchRecord:
        batch = self.store.request_cancellation(batch_id)
        self.events.publish(
            Event("batch.cancellation_requested", batch_id=batch_id, payload={"mode": "after_current"})
        )
        if self.store.is_terminal(batch):
            summary = self.artifacts.finalize(batch, self.store.list_jobs(batch.id))
            self.events.publish(Event("batch.finalized", batch_id=batch.id, payload=summary))
        return batch

    def archive_terminal_batches(
        self,
        batch_ids: list[str],
    ) -> dict[str, str | None]:
        """Remove terminal records and move their artifacts to a recovery folder."""
        identifiers = list(dict.fromkeys(str(value) for value in batch_ids if str(value)))
        if not identifiers:
            return {}
        batches = [self.store.get_batch(batch_id) for batch_id in identifiers]
        active = [batch.id for batch in batches if not self.store.is_terminal(batch)]
        if active:
            raise ValueError(
                "Active batches must be cancelled and finalized before removal: "
                f"{active}"
            )

        data_root = self.data_dir.expanduser().resolve()
        artifact_root_path = self.artifacts.root.expanduser()
        trash_root_path = self.data_dir.expanduser() / "trash"
        if artifact_root_path.is_symlink() or trash_root_path.is_symlink():
            raise ValueError("Linked batch/trash roots are not allowed for record cleanup.")
        artifact_root = artifact_root_path.resolve()
        trash_root = trash_root_path.resolve()
        if artifact_root.parent != data_root or artifact_root.name != "batches":
            raise ValueError(f"Unexpected artifact root: {artifact_root}")
        if trash_root.parent != data_root or trash_root.name != "trash":
            raise ValueError(f"Unexpected recovery root: {trash_root}")
        trash_root.mkdir(parents=True, exist_ok=True)
        moved: list[tuple[Path, Path]] = []
        archived: dict[str, str | None] = {}
        try:
            for batch in batches:
                source = batch.artifact_dir.expanduser()
                resolved = source.resolve()
                if source.is_symlink():
                    raise ValueError(f"Refusing to archive a linked artifact directory: {source}")
                if resolved.parent != artifact_root or resolved.name != batch.id:
                    raise ValueError(f"Unexpected batch artifact path: {resolved}")
                if not resolved.exists():
                    archived[batch.id] = None
                    continue
                destination = trash_root / f"{batch.id}__{uuid4().hex[:10]}"
                if destination.exists():
                    raise FileExistsError(destination)
                os.replace(resolved, destination)
                moved.append((destination, resolved))
                archived[batch.id] = str(destination)
            self.store.delete_terminal_batches(identifiers)
        except Exception:
            for destination, original in reversed(moved):
                if destination.exists() and not original.exists():
                    os.replace(destination, original)
            raise
        return archived

    def worker(self, executor: JobExecutor) -> SequentialWorker:
        return SequentialWorker(
            store=self.store,
            artifacts=self.artifacts,
            executor=executor,
            events=self.events,
        )
