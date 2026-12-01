from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .enums import JobStatus
from .schemas import BatchRequest
from .storage import BatchRecord, JobRecord


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n"


class ArtifactStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def batch_dir(self, batch_id: str) -> Path:
        return self.root / batch_id

    def prepare_batch(self, batch_id: str, request: BatchRequest) -> Path:
        batch_dir = self.batch_dir(batch_id)
        batch_dir.mkdir(parents=True, exist_ok=True)
        self.write_json(batch_dir / "request.json", request.model_dump(mode="json"))
        return batch_dir

    def job_dir(self, batch_id: str, job_id: str) -> Path:
        path = self.batch_dir(batch_id) / "jobs" / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_job_payload(self, job: JobRecord) -> None:
        self.write_json(self.job_dir(job.batch_id, job.id) / "payload.json", job.payload)

    def write_job_result(self, job: JobRecord, result: dict[str, Any]) -> None:
        self.write_json(self.job_dir(job.batch_id, job.id) / "result.json", result)

    def write_job_error(self, job: JobRecord, error: str, *, cancelled: bool = False) -> None:
        self.write_json(
            self.job_dir(job.batch_id, job.id) / "error.json",
            {"cancelled": cancelled, "error": error},
        )

    def finalize(self, batch: BatchRecord, jobs: list[JobRecord]) -> dict[str, Any]:
        counts = {status.value: 0 for status in JobStatus}
        records: list[dict[str, Any]] = []
        for job in jobs:
            counts[job.status.value] += 1
            record: dict[str, Any] = {
                "ordinal": job.ordinal,
                "job_id": job.id,
                "candidate_id": job.candidate_id,
                "label": job.label,
                "job_type": job.payload.get("job_type", ""),
                "status": job.status.value,
                "error": job.error or "",
            }
            for key, value in (job.result or {}).items():
                if isinstance(value, (str, int, float, bool)) or value is None:
                    record[key] = value
                else:
                    record[key] = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
            records.append(record)

        valid_count = sum(
            1
            for job in jobs
            if job.payload.get("job_type") == "calculate_candidate"
            and job.status == JobStatus.SUCCEEDED
            and bool((job.result or {}).get("valid", True))
        )
        candidate_job_count = sum(
            1 for job in jobs if job.payload.get("job_type") == "calculate_candidate"
        )
        summary = {
            "batch_id": batch.id,
            "name": batch.name,
            "status": batch.status.value,
            "partial": batch.status.value in {"cancelled", "cancelled_with_results"},
            "requested_jobs": len(jobs),
            "candidate_jobs": candidate_job_count,
            "counts": counts,
            "valid_results": valid_count,
            "created_at": batch.created_at,
            "finalized_at": batch.finalized_at
            or datetime.now(timezone.utc).isoformat(),
        }

        batch_dir = self.batch_dir(batch.id)
        self.write_json(batch_dir / "summary.json", summary)
        self.write_json(batch_dir / "results.json", records)
        self._write_csv(batch_dir / "results.csv", records)
        return summary

    def write_json(self, path: Path, value: Any) -> None:
        _atomic_text(path, _json_text(value))

    @staticmethod
    def _write_csv(path: Path, records: list[dict[str, Any]]) -> None:
        fieldnames: list[str] = []
        for record in records:
            for key in record:
                if key not in fieldnames:
                    fieldnames.append(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
        try:
            with os.fdopen(handle, "w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                if fieldnames:
                    writer.writeheader()
                    writer.writerows(records)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
