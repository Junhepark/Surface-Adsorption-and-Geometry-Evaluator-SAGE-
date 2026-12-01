from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .enums import IssueSeverity, RuleDecision, SourceKind, StructureKind
from .schemas import BatchRequest


ELEMENT_SYMBOLS = frozenset(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc "
    "Lv Ts Og".split()
)


class RuleIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    code: str
    severity: IssueSeverity
    message: str
    field: str | None = None


class RuleReport(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    decision: RuleDecision
    issues: list[RuleIssue]

    @property
    def executable(self) -> bool:
        return self.decision in {RuleDecision.ACCEPTED, RuleDecision.WARNING}


class RuleEngine:
    """Deterministic request policy.

    These checks do not claim experimental synthesizability. Structure-level
    geometry and chemistry checks remain in the SAGE adapter.
    """

    def evaluate(self, request: BatchRequest) -> RuleReport:
        issues: list[RuleIssue] = []

        if request.source.kind in {SourceKind.CIF_PATH, SourceKind.SAGE_ARTIFACT}:
            path = request.source.local_path
            if path is None or not path.is_file():
                issues.append(
                    RuleIssue(
                        code="SOURCE_FILE_NOT_FOUND",
                        severity=IssueSeverity.ERROR,
                        field="source.value",
                        message="The local structure file does not exist.",
                    )
                )

        if request.source.structure_kind == StructureKind.BULK and request.facet is None:
            issues.append(
                RuleIssue(
                    code="BULK_FACET_WILL_BE_ENUMERATED",
                    severity=IssueSeverity.INFO,
                    field="facet",
                    message="SAGE will generate recommended facet choices for this bulk.",
                )
            )

        planned_upper_bound = 0
        for index, spec in enumerate(request.substitutions):
            prefix = f"substitutions.{index}"
            if spec.host not in ELEMENT_SYMBOLS:
                issues.append(
                    RuleIssue(
                        code="INVALID_HOST_ELEMENT",
                        severity=IssueSeverity.ERROR,
                        field=f"{prefix}.host",
                        message=f"{spec.host!r} is not a valid element symbol.",
                    )
                )
            for dopant in spec.dopants:
                if dopant not in ELEMENT_SYMBOLS:
                    issues.append(
                        RuleIssue(
                            code="INVALID_DOPANT_ELEMENT",
                            severity=IssueSeverity.ERROR,
                            field=f"{prefix}.dopants",
                            message=f"{dopant!r} is not a valid element symbol.",
                        )
                    )
                if dopant == spec.host:
                    issues.append(
                        RuleIssue(
                            code="HOST_EQUALS_DOPANT",
                            severity=IssueSeverity.ERROR,
                            field=f"{prefix}.dopants",
                            message="Host and dopant must be different elements.",
                        )
                    )
            if spec.target_count != 1:
                issues.append(
                    RuleIssue(
                        code="MULTI_SUBSTITUTION_NOT_SUPPORTED",
                        severity=IssueSeverity.ERROR,
                        field=f"{prefix}.target_count",
                        message=(
                            "Prototype v1 generates one substituted atom per candidate. "
                            f"A simultaneous target count of {spec.target_count} is not executable."
                        ),
                    )
                )
            if spec.target_fraction is not None and spec.target_fraction >= 0.25:
                issues.append(
                    RuleIssue(
                        code="HIGH_TARGET_FRACTION",
                        severity=IssueSeverity.WARNING,
                        field=f"{prefix}.target_fraction",
                        message="The requested substitution fraction is high for a dilute-doping interpretation.",
                    )
                )
            if spec.target_fraction is not None:
                issues.append(
                    RuleIssue(
                        code="TARGET_FRACTION_REQUIRES_MATCHING_CELL",
                        severity=IssueSeverity.REVIEW,
                        field=f"{prefix}.target_fraction",
                        message="Prototype v1 does not silently round concentration; a matching cell must be confirmed.",
                    )
                )
            planned_upper_bound += len(spec.dopants) * spec.max_candidates_per_dopant

        if planned_upper_bound > request.limits.max_jobs:
            issues.append(
                RuleIssue(
                    code="JOB_LIMIT_MAY_BE_EXCEEDED",
                    severity=IssueSeverity.WARNING,
                    field="limits.max_jobs",
                    message=(
                        f"The request can generate up to {planned_upper_bound} candidates; "
                        f"only the first {request.limits.max_jobs} may be accepted."
                    ),
                )
            )

        if request.screening.enabled and not request.screening.adsorbates:
            issues.append(
                RuleIssue(
                    code="ADSORBATE_REQUIRED",
                    severity=IssueSeverity.ERROR,
                    field="screening.adsorbates",
                    message="At least one adsorbate is required when screening is enabled.",
                )
            )

        severities = {IssueSeverity(issue.severity) for issue in issues}
        if IssueSeverity.ERROR in severities:
            decision = RuleDecision.REJECTED
        elif IssueSeverity.REVIEW in severities:
            decision = RuleDecision.NEEDS_REVIEW
        elif IssueSeverity.WARNING in severities:
            decision = RuleDecision.WARNING
        else:
            decision = RuleDecision.ACCEPTED
        return RuleReport(decision=decision, issues=issues)
