from __future__ import annotations

from enum import Enum


class TextEnum(str, Enum):
    def __str__(self) -> str:
        return self.value


class SourceKind(TextEnum):
    CIF_PATH = "cif_path"
    MATERIALS_PROJECT = "materials_project"
    SAGE_ARTIFACT = "sage_artifact"


class StructureKind(TextEnum):
    AUTO = "auto"
    BULK = "bulk"
    SLAB = "slab"


class DepthSelection(TextEnum):
    SURFACE = "surface"
    SUBSURFACE = "subsurface"
    SURFACE_AND_SUBSURFACE = "surface+subsurface"
    BULK = "bulk"
    ALL = "all"


class FacetPolicy(TextEnum):
    EXPLICIT = "explicit"
    SAGE_RECOMMENDED = "sage_recommended"
    PRESERVE_INPUT_SLAB = "preserve_input_slab"


class SubstitutionCountPolicy(TextEnum):
    EXPLICIT = "explicit"
    ENUMERATE_SINGLE_SITES = "enumerate_single_sites"


class DecisionSource(TextEnum):
    USER_EXPLICIT = "user_explicit"
    AGENT_EXTRACTED = "agent_extracted"
    SAGE_POLICY = "sage_policy"
    USER_CONFIRMATION = "user_confirmation"


class ReactionMode(TextEnum):
    HER = "HER"
    CO2RR = "CO2RR"
    OER = "OER"


class RuleDecision(TextEnum):
    ACCEPTED = "accepted"
    WARNING = "warning"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


class IssueSeverity(TextEnum):
    INFO = "info"
    WARNING = "warning"
    REVIEW = "review"
    ERROR = "error"


class BatchStatus(TextEnum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_SELECTION = "awaiting_selection"
    CANCELLATION_REQUESTED = "cancellation_requested"
    COMPLETED = "completed"
    COMPLETED_WITH_FAILURES = "completed_with_failures"
    CANCELLED = "cancelled"
    CANCELLED_WITH_RESULTS = "cancelled_with_results"
    FAILED_WITH_NO_RESULTS = "failed_with_no_results"


class JobStatus(TextEnum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_SELECTION = "awaiting_selection"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


TERMINAL_BATCH_STATUSES = {
    BatchStatus.COMPLETED,
    BatchStatus.COMPLETED_WITH_FAILURES,
    BatchStatus.CANCELLED,
    BatchStatus.CANCELLED_WITH_RESULTS,
    BatchStatus.FAILED_WITH_NO_RESULTS,
}


TERMINAL_JOB_STATUSES = {
    JobStatus.SUCCEEDED,
    JobStatus.FAILED,
    JobStatus.CANCELLED,
    JobStatus.SKIPPED,
}
