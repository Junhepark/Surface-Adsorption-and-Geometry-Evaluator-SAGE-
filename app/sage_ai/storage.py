from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable
from uuid import uuid4

from .enums import BatchStatus, JobStatus, TERMINAL_BATCH_STATUSES
from .events import Event
from .schemas import BatchRequest, CandidatePlan


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _json_load(value: str | None, default: Any) -> Any:
    if not value:
        return default
    return json.loads(value)


@dataclass(frozen=True)
class BatchRecord:
    id: str
    name: str
    status: BatchStatus
    request: dict[str, Any]
    artifact_dir: Path
    cancel_requested: bool
    created_at: str
    updated_at: str
    finalized_at: str | None


@dataclass(frozen=True)
class JobRecord:
    id: str
    batch_id: str
    ordinal: int
    candidate_id: str
    label: str
    status: JobStatus
    payload: dict[str, Any]
    result: dict[str, Any] | None
    error: str | None
    attempts: int
    progress_current: int
    progress_total: int
    progress_message: str
    created_at: str
    started_at: str | None
    finished_at: str | None


class SQLiteStore:
    """Small durable queue store for a single local worker.

    A fresh connection is used per operation so a UI process and a worker
    process can safely share the database. WAL mode keeps reads responsive.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS batches (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    artifact_dir TEXT NOT NULL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    finalized_at TEXT
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    candidate_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    progress_current INTEGER NOT NULL DEFAULT 0,
                    progress_total INTEGER NOT NULL DEFAULT 0,
                    progress_message TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    UNIQUE(batch_id, ordinal),
                    UNIQUE(batch_id, candidate_id)
                );

                CREATE TABLE IF NOT EXISTS events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    batch_id TEXT,
                    job_id TEXT,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_queue
                    ON jobs(status, batch_id, ordinal);
                CREATE INDEX IF NOT EXISTS idx_events_batch
                    ON events(batch_id, sequence);
                """
            )

    def create_batch(
        self,
        *,
        batch_id: str,
        request: BatchRequest,
        plans: Iterable[CandidatePlan],
        artifact_dir: Path,
    ) -> tuple[BatchRecord, list[JobRecord]]:
        plan_list = list(plans)
        if not plan_list:
            raise ValueError("A batch must contain at least one candidate job.")
        now = utc_now()
        request_dict = request.model_dump(mode="json")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO batches(
                    id, name, status, request_json, artifact_dir,
                    cancel_requested, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    batch_id,
                    request.name,
                    BatchStatus.QUEUED.value,
                    _json_dump(request_dict),
                    str(artifact_dir),
                    now,
                    now,
                ),
            )
            for ordinal, plan in enumerate(plan_list, start=1):
                connection.execute(
                    """
                    INSERT INTO jobs(
                        id, batch_id, ordinal, candidate_id, label, status,
                        payload_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uuid4().hex,
                        batch_id,
                        ordinal,
                        plan.candidate_id,
                        plan.label,
                        JobStatus.QUEUED.value,
                        _json_dump(plan.payload),
                        now,
                    ),
                )
            connection.commit()
        return self.get_batch(batch_id), self.list_jobs(batch_id)

    def append_jobs(
        self,
        batch_id: str,
        plans: Iterable[CandidatePlan],
        *,
        status: JobStatus = JobStatus.QUEUED,
    ) -> list[JobRecord]:
        """Append child jobs produced by a completed workflow stage."""
        plan_list = list(plans)
        if not plan_list:
            return []
        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            exists = connection.execute(
                "SELECT 1 FROM batches WHERE id = ?", (batch_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown batch: {batch_id}")
            row = connection.execute(
                "SELECT COALESCE(MAX(ordinal), 0) AS n FROM jobs WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            start = int(row["n"])
            for offset, plan in enumerate(plan_list, start=1):
                connection.execute(
                    """
                    INSERT INTO jobs(
                        id, batch_id, ordinal, candidate_id, label, status,
                        payload_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uuid4().hex,
                        batch_id,
                        start + offset,
                        plan.candidate_id,
                        plan.label,
                        status.value,
                        _json_dump(plan.payload),
                        now,
                    ),
                )
            self._refresh_batch_locked(connection, batch_id, now)
            connection.commit()
        return self.list_jobs(batch_id)[-len(plan_list):]

    def activate_selection(
        self,
        batch_id: str,
        *,
        selection_group: str,
        selected_candidate_ids: Iterable[str],
    ) -> BatchRecord:
        """Queue selected choices and mark the remaining choices as skipped."""
        selected = {str(value) for value in selected_candidate_ids}
        if not selected:
            raise ValueError("Select at least one candidate.")
        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                "SELECT id, candidate_id, payload_json FROM jobs "
                "WHERE batch_id = ? AND status = ? ORDER BY ordinal",
                (batch_id, JobStatus.AWAITING_SELECTION.value),
            ).fetchall()
            matching = [
                row
                for row in rows
                if str(_json_load(row["payload_json"], {}).get("selection_group", ""))
                == str(selection_group)
            ]
            available = {str(row["candidate_id"]) for row in matching}
            unknown = selected - available
            if unknown:
                raise ValueError(f"Unknown selections: {sorted(unknown)}")
            if not matching:
                raise ValueError(f"No choices are waiting in group {selection_group!r}.")
            for row in matching:
                is_selected = str(row["candidate_id"]) in selected
                connection.execute(
                    """
                    UPDATE jobs SET status = ?, error = ?, finished_at = ?
                    WHERE id = ? AND status = ?
                    """,
                    (
                        JobStatus.QUEUED.value if is_selected else JobStatus.SKIPPED.value,
                        None if is_selected else "not_selected_by_user",
                        None if is_selected else now,
                        row["id"],
                        JobStatus.AWAITING_SELECTION.value,
                    ),
                )
            self._refresh_batch_locked(connection, batch_id, now)
            row = connection.execute(
                "SELECT * FROM batches WHERE id = ?", (batch_id,)
            ).fetchone()
            connection.commit()
        return self._batch_from_row(row)

    def get_batch(self, batch_id: str) -> BatchRecord:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown batch: {batch_id}")
        return self._batch_from_row(row)

    def list_batches(self, limit: int = 100) -> list[BatchRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM batches ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [self._batch_from_row(row) for row in rows]

    def delete_terminal_batches(self, batch_ids: Iterable[str]) -> int:
        """Remove terminal queue records atomically, including jobs and events."""
        identifiers = list(dict.fromkeys(str(value) for value in batch_ids if str(value)))
        if not identifiers:
            return 0
        placeholders = ",".join("?" for _ in identifiers)
        terminal_values = {status.value for status in TERMINAL_BATCH_STATUSES}
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                f"SELECT id, status FROM batches WHERE id IN ({placeholders})",
                identifiers,
            ).fetchall()
            found = {str(row["id"]): str(row["status"]) for row in rows}
            missing = [batch_id for batch_id in identifiers if batch_id not in found]
            if missing:
                raise KeyError(f"Unknown batches: {missing}")
            active = [
                batch_id
                for batch_id, status in found.items()
                if status not in terminal_values
            ]
            if active:
                raise ValueError(
                    "Only completed, failed, or cancelled batches can be removed: "
                    f"{active}"
                )
            connection.execute(
                f"DELETE FROM events WHERE batch_id IN ({placeholders})",
                identifiers,
            )
            connection.execute(
                f"DELETE FROM batches WHERE id IN ({placeholders})",
                identifiers,
            )
            connection.commit()
        return len(identifiers)

    def list_jobs(self, batch_id: str) -> list[JobRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs WHERE batch_id = ? ORDER BY ordinal", (batch_id,)
            ).fetchall()
        return [self._job_from_row(row) for row in rows]

    def get_job(self, job_id: str) -> JobRecord:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown job: {job_id}")
        return self._job_from_row(row)

    def claim_next_job(self) -> JobRecord | None:
        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT jobs.*
                FROM jobs
                JOIN batches ON batches.id = jobs.batch_id
                WHERE jobs.status = ?
                  AND batches.cancel_requested = 0
                  AND batches.status NOT IN (?, ?, ?, ?, ?)
                ORDER BY batches.created_at, jobs.ordinal
                LIMIT 1
                """,
                (
                    JobStatus.QUEUED.value,
                    BatchStatus.COMPLETED.value,
                    BatchStatus.COMPLETED_WITH_FAILURES.value,
                    BatchStatus.CANCELLED.value,
                    BatchStatus.CANCELLED_WITH_RESULTS.value,
                    BatchStatus.FAILED_WITH_NO_RESULTS.value,
                ),
            ).fetchone()
            if row is None:
                connection.commit()
                return None
            connection.execute(
                """
                UPDATE jobs
                SET status = ?, attempts = attempts + 1, started_at = ?,
                    finished_at = NULL, error = NULL
                WHERE id = ? AND status = ?
                """,
                (JobStatus.RUNNING.value, now, row["id"], JobStatus.QUEUED.value),
            )
            connection.execute(
                "UPDATE batches SET status = ?, updated_at = ? WHERE id = ?",
                (BatchStatus.RUNNING.value, now, row["batch_id"]),
            )
            claimed = connection.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone()
            connection.commit()
        return self._job_from_row(claimed)

    def update_progress(self, job_id: str, current: int, total: int, message: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE jobs
                SET progress_current = ?, progress_total = ?, progress_message = ?
                WHERE id = ? AND status = ?
                """,
                (int(current), int(total), str(message), job_id, JobStatus.RUNNING.value),
            )

    def complete_job(self, job_id: str, result: dict[str, Any]) -> BatchRecord:
        return self._finish_job(job_id, JobStatus.SUCCEEDED, result=result, error=None)

    def fail_job(self, job_id: str, error: str) -> BatchRecord:
        return self._finish_job(job_id, JobStatus.FAILED, result=None, error=error)

    def cancel_running_job(self, job_id: str, reason: str) -> BatchRecord:
        return self._finish_job(job_id, JobStatus.CANCELLED, result=None, error=reason)

    def _finish_job(
        self,
        job_id: str,
        status: JobStatus,
        *,
        result: dict[str, Any] | None,
        error: str | None,
    ) -> BatchRecord:
        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT batch_id FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown job: {job_id}")
            connection.execute(
                """
                UPDATE jobs
                SET status = ?, result_json = ?, error = ?, finished_at = ?
                WHERE id = ?
                """,
                (
                    status.value,
                    _json_dump(result) if result is not None else None,
                    error,
                    now,
                    job_id,
                ),
            )
            self._refresh_batch_locked(connection, row["batch_id"], now)
            batch_row = connection.execute(
                "SELECT * FROM batches WHERE id = ?", (row["batch_id"],)
            ).fetchone()
            connection.commit()
        return self._batch_from_row(batch_row)

    def request_cancellation(self, batch_id: str) -> BatchRecord:
        """Stop after the current job and cancel every queued job."""
        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            exists = connection.execute("SELECT 1 FROM batches WHERE id = ?", (batch_id,)).fetchone()
            if exists is None:
                raise KeyError(f"Unknown batch: {batch_id}")
            connection.execute(
                "UPDATE batches SET cancel_requested = 1, status = ?, updated_at = ? WHERE id = ?",
                (BatchStatus.CANCELLATION_REQUESTED.value, now, batch_id),
            )
            connection.execute(
                """
                UPDATE jobs SET status = ?, finished_at = ?, error = ?
                WHERE batch_id = ? AND status = ?
                """,
                (
                    JobStatus.CANCELLED.value,
                    now,
                    "cancelled_before_start",
                    batch_id,
                    JobStatus.QUEUED.value,
                ),
            )
            connection.execute(
                """
                UPDATE jobs SET status = ?, finished_at = ?, error = ?
                WHERE batch_id = ? AND status = ?
                """,
                (
                    JobStatus.CANCELLED.value,
                    now,
                    "cancelled_while_waiting_for_selection",
                    batch_id,
                    JobStatus.AWAITING_SELECTION.value,
                ),
            )
            self._refresh_batch_locked(connection, batch_id, now)
            row = connection.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone()
            connection.commit()
        return self._batch_from_row(row)

    def recover_interrupted_jobs(self) -> int:
        """Return orphaned RUNNING jobs to the queue after a worker restart."""
        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                """
                SELECT jobs.id, jobs.batch_id, batches.cancel_requested
                FROM jobs JOIN batches ON batches.id = jobs.batch_id
                WHERE jobs.status = ?
                """,
                (JobStatus.RUNNING.value,),
            ).fetchall()
            for row in rows:
                if bool(row["cancel_requested"]):
                    status = JobStatus.CANCELLED.value
                    error = "cancelled_after_worker_restart"
                    finished_at = now
                else:
                    status = JobStatus.QUEUED.value
                    error = "requeued_after_worker_restart"
                    finished_at = None
                connection.execute(
                    """
                    UPDATE jobs SET status = ?, error = ?, finished_at = ?,
                        progress_current = 0, progress_total = 0,
                        progress_message = '' WHERE id = ?
                    """,
                    (status, error, finished_at, row["id"]),
                )
            for batch_id in {row["batch_id"] for row in rows}:
                self._refresh_batch_locked(connection, batch_id, now)
            connection.commit()
        return len(rows)

    def is_cancel_requested(self, batch_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT cancel_requested FROM batches WHERE id = ?", (batch_id,)
            ).fetchone()
        return bool(row and row["cancel_requested"])

    def counts(self, batch_id: str) -> dict[str, int]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT status, COUNT(*) AS n FROM jobs WHERE batch_id = ? GROUP BY status",
                (batch_id,),
            ).fetchall()
        counts = {status.value: 0 for status in JobStatus}
        counts.update({row["status"]: int(row["n"]) for row in rows})
        counts["total"] = sum(counts[status.value] for status in JobStatus)
        return counts

    def record_event(self, event: Event) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO events(name, batch_id, job_id, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    event.name,
                    event.batch_id,
                    event.job_id,
                    _json_dump(event.payload),
                    event.created_at,
                ),
            )

    def list_events(self, batch_id: str, after_sequence: int = 0) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM events
                WHERE batch_id = ? AND sequence > ?
                ORDER BY sequence
                """,
                (batch_id, int(after_sequence)),
            ).fetchall()
        return [
            {
                "sequence": int(row["sequence"]),
                "name": row["name"],
                "batch_id": row["batch_id"],
                "job_id": row["job_id"],
                "payload": _json_load(row["payload_json"], {}),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def _refresh_batch_locked(
        self,
        connection: sqlite3.Connection,
        batch_id: str,
        now: str,
    ) -> None:
        batch = connection.execute(
            "SELECT cancel_requested FROM batches WHERE id = ?", (batch_id,)
        ).fetchone()
        rows = connection.execute(
            "SELECT status, COUNT(*) AS n FROM jobs WHERE batch_id = ? GROUP BY status",
            (batch_id,),
        ).fetchall()
        counts = {row["status"]: int(row["n"]) for row in rows}
        running = counts.get(JobStatus.RUNNING.value, 0)
        queued = counts.get(JobStatus.QUEUED.value, 0)
        awaiting = counts.get(JobStatus.AWAITING_SELECTION.value, 0)
        succeeded = counts.get(JobStatus.SUCCEEDED.value, 0)
        failed = counts.get(JobStatus.FAILED.value, 0)
        cancel_requested = bool(batch["cancel_requested"])

        finalized_at: str | None = None
        if running:
            status = (
                BatchStatus.CANCELLATION_REQUESTED
                if cancel_requested
                else BatchStatus.RUNNING
            )
        elif queued:
            status = BatchStatus.QUEUED
        elif awaiting:
            status = BatchStatus.AWAITING_SELECTION
        else:
            finalized_at = now
            if cancel_requested:
                status = (
                    BatchStatus.CANCELLED_WITH_RESULTS
                    if succeeded + failed > 0
                    else BatchStatus.CANCELLED
                )
            elif failed:
                status = (
                    BatchStatus.COMPLETED_WITH_FAILURES
                    if succeeded
                    else BatchStatus.FAILED_WITH_NO_RESULTS
                )
            else:
                status = BatchStatus.COMPLETED

        connection.execute(
            """
            UPDATE batches SET status = ?, updated_at = ?, finalized_at = ?
            WHERE id = ?
            """,
            (status.value, now, finalized_at, batch_id),
        )

    @staticmethod
    def _batch_from_row(row: sqlite3.Row) -> BatchRecord:
        return BatchRecord(
            id=row["id"],
            name=row["name"],
            status=BatchStatus(row["status"]),
            request=_json_load(row["request_json"], {}),
            artifact_dir=Path(row["artifact_dir"]),
            cancel_requested=bool(row["cancel_requested"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            finalized_at=row["finalized_at"],
        )

    @staticmethod
    def _job_from_row(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            id=row["id"],
            batch_id=row["batch_id"],
            ordinal=int(row["ordinal"]),
            candidate_id=row["candidate_id"],
            label=row["label"],
            status=JobStatus(row["status"]),
            payload=_json_load(row["payload_json"], {}),
            result=_json_load(row["result_json"], None),
            error=row["error"],
            attempts=int(row["attempts"]),
            progress_current=int(row["progress_current"]),
            progress_total=int(row["progress_total"]),
            progress_message=row["progress_message"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )

    @staticmethod
    def is_terminal(batch: BatchRecord) -> bool:
        return batch.status in TERMINAL_BATCH_STATUSES
