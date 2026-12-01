from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import traceback

from .adapters.base import JobCancelled, JobContext, JobExecutor
from .artifacts import ArtifactStore
from .enums import JobStatus
from .events import Event, EventBus
from .schemas import CandidatePlan
from .storage import JobRecord, SQLiteStore


class WorkerAlreadyRunning(RuntimeError):
    pass


@contextmanager
def _exclusive_worker_lock(path: Path):
    """Cross-platform non-blocking process lock for the single worker."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+b")
    try:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise WorkerAlreadyRunning("Another SAGE_AI worker is already active.") from exc
        yield
    finally:
        try:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        stream.close()


class SequentialWorker:
    """Claim and execute exactly one job at a time."""

    def __init__(
        self,
        *,
        store: SQLiteStore,
        artifacts: ArtifactStore,
        executor: JobExecutor,
        events: EventBus,
    ) -> None:
        self.store = store
        self.artifacts = artifacts
        self.executor = executor
        self.events = events
        self.lock_path = self.store.path.with_suffix(".worker.lock")

    def run_once(self) -> bool:
        with _exclusive_worker_lock(self.lock_path):
            return self._run_once_unlocked()

    def recover_interrupted(self) -> int:
        """Recover orphaned jobs only while holding the single-worker lock."""
        with _exclusive_worker_lock(self.lock_path):
            return self.store.recover_interrupted_jobs()

    def _run_once_unlocked(self) -> bool:
        job = self.store.claim_next_job()
        if job is None:
            return False
        self.artifacts.write_job_payload(job)
        self._publish("job.started", job)

        def progress(current: int, total: int, message: str) -> None:
            self.store.update_progress(job.id, current, total, message)
            self._publish(
                "job.progress",
                job,
                {"current": int(current), "total": int(total), "message": str(message)},
            )

        context = JobContext(
            batch_id=job.batch_id,
            job_id=job.id,
            job_dir=self.artifacts.job_dir(job.batch_id, job.id),
            is_cancel_requested=lambda: self.store.is_cancel_requested(job.batch_id),
            report_progress=progress,
        )

        try:
            result = self.executor.execute(job.payload, context)
            spawn = result.pop("_spawn", None)
            if spawn:
                plans = [CandidatePlan.model_validate(item) for item in spawn.get("plans", [])]
                child_status = JobStatus(
                    spawn.get("status", JobStatus.QUEUED.value)
                )
                children = self.store.append_jobs(
                    job.batch_id,
                    plans,
                    status=child_status,
                )
                for child in children:
                    self.artifacts.write_job_payload(child)
                self._publish(
                    "job.children_created",
                    job,
                    {
                        "count": len(children),
                        "status": child_status.value,
                        "selection_group": spawn.get("selection_group"),
                    },
                )
            self.artifacts.write_job_result(job, result)
            batch = self.store.complete_job(job.id, result)
            self._publish("job.succeeded", job, {"valid": result.get("valid")})
        except JobCancelled as exc:
            error = str(exc) or "cancelled_during_execution"
            self.artifacts.write_job_error(job, error, cancelled=True)
            batch = self.store.cancel_running_job(job.id, error)
            self._publish("job.cancelled", job, {"reason": error})
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.artifacts.write_job_error(job, error)
            batch = self.store.fail_job(job.id, error)
            self._publish(
                "job.failed",
                job,
                {"error": error, "traceback": traceback.format_exc(limit=20)},
            )

        if self.store.is_terminal(batch):
            summary = self.artifacts.finalize(batch, self.store.list_jobs(batch.id))
            self.events.publish(Event("batch.finalized", batch_id=batch.id, payload=summary))
        return True

    def run_until_idle(self, max_jobs: int | None = None) -> int:
        with _exclusive_worker_lock(self.lock_path):
            processed = 0
            while max_jobs is None or processed < max_jobs:
                if not self._run_once_unlocked():
                    break
                processed += 1
            return processed

    def _publish(
        self,
        name: str,
        job: JobRecord,
        payload: dict | None = None,
    ) -> None:
        self.events.publish(
            Event(name=name, batch_id=job.batch_id, job_id=job.id, payload=payload or {})
        )
