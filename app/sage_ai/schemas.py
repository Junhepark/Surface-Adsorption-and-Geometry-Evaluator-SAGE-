from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .enums import (
    DecisionSource,
    DepthSelection,
    FacetPolicy,
    ReactionMode,
    SourceKind,
    StructureKind,
    SubstitutionCountPolicy,
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True)


class StructureSource(StrictModel):
    kind: SourceKind
    value: str = Field(min_length=1)
    structure_kind: StructureKind

    @property
    def local_path(self) -> Path | None:
        if self.kind in {SourceKind.CIF_PATH, SourceKind.SAGE_ARTIFACT}:
            return Path(self.value).expanduser()
        return None


class FacetSpec(StrictModel):
    miller: tuple[int, int, int]
    min_slab_size: float = Field(default=12.0, gt=0.0, le=100.0)
    min_vacuum_size: float = Field(default=30.0, gt=0.0, le=100.0)
    candidate_index: int = Field(default=0, ge=0)

    @field_validator("miller")
    @classmethod
    def validate_miller(cls, value: tuple[int, int, int]) -> tuple[int, int, int]:
        if value == (0, 0, 0):
            raise ValueError("Miller index cannot be (0, 0, 0).")
        return value


class SubstitutionSpec(StrictModel):
    host: str = Field(min_length=1, max_length=3)
    dopants: list[str] = Field(min_length=1, max_length=32)
    depth: DepthSelection = DepthSelection.SURFACE
    target_count: int = Field(default=1, ge=1, le=16)
    target_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    target_index: int | None = Field(default=None, ge=0)
    max_candidates_per_dopant: int = Field(default=20, ge=1, le=100)
    apply_local_adjustment: bool = True

    @field_validator("host")
    @classmethod
    def normalize_host(cls, value: str) -> str:
        return value.strip().capitalize()

    @field_validator("dopants")
    @classmethod
    def normalize_dopants(cls, values: list[str]) -> list[str]:
        normalized = [value.strip().capitalize() for value in values]
        return list(dict.fromkeys(normalized))


class ScreeningSpec(StrictModel):
    enabled: bool = False
    reaction: ReactionMode = ReactionMode.HER
    adsorbates: list[str] = Field(default_factory=lambda: ["H*"])
    top_k: int = Field(default=6, ge=1, le=100)
    geometry_sites_per_kind: int = Field(default=2, ge=1, le=20)
    random_sites: int = Field(default=0, ge=0, le=200)
    device: str = "auto"
    her_che_enabled: bool = True
    che_max_sites: int = Field(default=6, ge=1, le=12)
    che_relax_mode: Literal["Fast", "Normal", "Tight"] = "Fast"
    che_use_net_correction: bool = True
    che_thermo_mode: Literal[
        "CHE correction (fast screening)",
        "Local ZPE correction (selected structure)",
        "Local ZPE correction (all structures)",
    ] = "CHE correction (fast screening)"

    @field_validator("adsorbates")
    @classmethod
    def clean_adsorbates(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(value.strip() for value in values if value.strip()))


class BatchLimits(StrictModel):
    atom_limit: int = Field(default=200, ge=1, le=2000)
    max_jobs: int = Field(default=100, ge=1, le=1000)


class BatchRequest(StrictModel):
    name: str = Field(default="SAGE_AI batch", min_length=1, max_length=120)
    source: StructureSource
    substitutions: list[SubstitutionSpec] = Field(min_length=1, max_length=32)
    facet: FacetSpec | None = None
    screening: ScreeningSpec = Field(default_factory=ScreeningSpec)
    limits: BatchLimits = Field(default_factory=BatchLimits)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def bulk_requires_facet_shape(self) -> "BatchRequest":
        # Whether omission is acceptable is a policy decision in RuleEngine;
        # this validator intentionally keeps parsing separate from policy.
        return self


class CandidatePlan(StrictModel):
    candidate_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    payload: dict[str, Any]


class JobExecutionResult(StrictModel):
    candidate_id: str
    valid: bool
    summary: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class DecisionRecord(StrictModel):
    field: str = Field(min_length=1, max_length=120)
    source: DecisionSource
    reason: str | None = Field(default=None, max_length=500)


class ParsedIntent(StrictModel):
    status: Literal["ready", "waiting_for_user", "unsupported"]
    intent: Literal["substitution_screening", "unknown"] = "unknown"
    source_kind: SourceKind | None = Field(
        default=None,
        description="Use materials_project when the user explicitly names a searchable material composition.",
    )
    source_value: str | None = Field(
        default=None,
        description=(
            "Exact user-provided CIF path, explicit mp-id, or explicit composition/chemical-system "
            "to search through the real Materials Project API. Never invent an mp-id."
        ),
    )
    structure_kind: StructureKind | None = None
    host: str | None = None
    dopants: list[str] = Field(default_factory=list)
    substitution_count: int | None = Field(default=None, ge=1, le=16)
    substitution_count_policy: SubstitutionCountPolicy = (
        SubstitutionCountPolicy.ENUMERATE_SINGLE_SITES
    )
    target_fraction: float | None = None
    depth: DepthSelection | None = None
    facet: tuple[int, int, int] | None = None
    facet_policy: FacetPolicy = FacetPolicy.SAGE_RECOMMENDED
    reaction: ReactionMode | None = None
    adsorbates: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    decisions: list[DecisionRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def align_explicit_facet_policy(self) -> "ParsedIntent":
        if self.facet is not None and self.facet_policy != FacetPolicy.EXPLICIT:
            self.facet_policy = FacetPolicy.EXPLICIT
        return self


class StructureProfile(StrictModel):
    structure_path: str = Field(min_length=1)
    source_kind: Literal["cif_upload", "materials_project"]
    source_id: str | None = None
    formula: str = Field(min_length=1)
    elements: list[str] = Field(min_length=1)
    atom_count: int = Field(ge=1)
    structure_kind: StructureKind
    periodic_axes: tuple[bool, bool, bool]
    cell_lengths: tuple[float, float, float]
    cell_angles: tuple[float, float, float]
    volume: float | None = Field(default=None, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class StructureAwarePlan(StrictModel):
    status: Literal["ready", "needs_review", "unsupported"]
    structure_compatible: bool
    source_id: str | None = None
    formula: str
    elements: list[str]
    atom_count: int = Field(ge=1)
    structure_kind: StructureKind
    host_present: bool
    requested_host: str | None = None
    dopants: list[str] = Field(default_factory=list)
    facet: tuple[int, int, int] | None = None
    facet_policy: FacetPolicy
    reaction: ReactionMode | None = None
    adsorbates: list[str] = Field(default_factory=list)
    source_summary: str
    operation_summary: str
    plan_steps: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)


class AgentSummary(StrictModel):
    title: str
    status: str
    overview: str
    notable_candidates: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)
