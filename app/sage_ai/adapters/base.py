from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from ..schemas import BatchRequest, CandidatePlan


class JobCancelled(RuntimeError):
    """Raised by a cooperative executor after a cancellation request."""


class CandidatePlanner(Protocol):
    def plan(
        self,
        request: BatchRequest,
        *,
        batch_id: str,
        batch_dir: Path,
    ) -> Sequence[CandidatePlan]: ...


@dataclass(frozen=True)
class JobContext:
    batch_id: str
    job_id: str
    job_dir: Path
    is_cancel_requested: Callable[[], bool]
    report_progress: Callable[[int, int, str], None]


class JobExecutor(Protocol):
    def execute(self, payload: dict[str, Any], context: JobContext) -> dict[str, Any]: ...
