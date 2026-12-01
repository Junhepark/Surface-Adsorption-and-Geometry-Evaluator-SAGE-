from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .schemas import CandidatePlan


class CandidateValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    code: str
    message: str


class CandidateValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issues: list[CandidateValidationIssue]

    @property
    def executable(self) -> bool:
        return not self.issues


class CandidateValidator:
    """Validate planner output without duplicating SAGE's scientific checks."""

    def evaluate(
        self,
        plans: list[CandidatePlan],
        *,
        atom_limit: int,
    ) -> CandidateValidationReport:
        issues: list[CandidateValidationIssue] = []
        seen: set[str] = set()
        for plan in plans:
            candidate_id = plan.candidate_id
            if candidate_id in seen:
                issues.append(
                    CandidateValidationIssue(
                        candidate_id=candidate_id,
                        code="DUPLICATE_CANDIDATE_ID",
                        message="Candidate IDs must be unique within a batch.",
                    )
                )
            seen.add(candidate_id)

            payload_id = plan.payload.get("candidate_id")
            if payload_id is not None and payload_id != candidate_id:
                issues.append(
                    CandidateValidationIssue(
                        candidate_id=candidate_id,
                        code="CANDIDATE_ID_MISMATCH",
                        message="Planner payload candidate_id does not match its plan.",
                    )
                )

            validation = dict(plan.payload.get("validation") or {})
            if validation.get("status") == "reject":
                issues.append(
                    CandidateValidationIssue(
                        candidate_id=candidate_id,
                        code="SAGE_VALIDATION_REJECTED",
                        message="A candidate rejected by SAGE validation cannot enter the calculation queue.",
                    )
                )

            n_atoms = (plan.payload.get("summary") or {}).get("n_atoms")
            if n_atoms is not None and int(n_atoms) > int(atom_limit):
                issues.append(
                    CandidateValidationIssue(
                        candidate_id=candidate_id,
                        code="ATOM_LIMIT_EXCEEDED",
                        message=f"Candidate has {n_atoms} atoms; the limit is {atom_limit}.",
                    )
                )

            candidate_path = plan.payload.get("candidate_path")
            if candidate_path and not Path(candidate_path).is_file():
                issues.append(
                    CandidateValidationIssue(
                        candidate_id=candidate_id,
                        code="CANDIDATE_ARTIFACT_MISSING",
                        message="The planned candidate structure file is missing.",
                    )
                )
        return CandidateValidationReport(issues=issues)

