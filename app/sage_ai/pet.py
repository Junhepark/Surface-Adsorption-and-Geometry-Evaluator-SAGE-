from __future__ import annotations

from dataclasses import dataclass

from .enums import BatchStatus


@dataclass(frozen=True)
class PetView:
    state: str
    icon: str
    message: str


PET_VIEWS = {
    "idle": PetView("idle", "🐾", "Waiting for a batch"),
    "queued": PetView("queued", "📚", "Candidates are lined up"),
    "running": PetView("running", "🧪", "SAGE is working on one candidate"),
    "waiting": PetView("waiting", "❓", "A decision is needed"),
    "success": PetView("success", "✨", "Batch results are ready"),
    "failed": PetView("failed", "🩹", "The batch needs inspection"),
    "cancelled": PetView("cancelled", "📦", "Completed results were packed safely"),
}


def pet_for_batch_status(status: BatchStatus | str | None) -> PetView:
    if status is None:
        return PET_VIEWS["idle"]
    value = str(status)
    if value == BatchStatus.QUEUED.value:
        return PET_VIEWS["queued"]
    if value == BatchStatus.AWAITING_SELECTION.value:
        return PET_VIEWS["waiting"]
    if value in {BatchStatus.RUNNING.value, BatchStatus.CANCELLATION_REQUESTED.value}:
        return PET_VIEWS["running"]
    if value == BatchStatus.COMPLETED.value:
        return PET_VIEWS["success"]
    if value in {BatchStatus.CANCELLED.value, BatchStatus.CANCELLED_WITH_RESULTS.value}:
        return PET_VIEWS["cancelled"]
    if value in {BatchStatus.COMPLETED_WITH_FAILURES.value, BatchStatus.FAILED_WITH_NO_RESULTS.value}:
        return PET_VIEWS["failed"]
    return PET_VIEWS["idle"]
