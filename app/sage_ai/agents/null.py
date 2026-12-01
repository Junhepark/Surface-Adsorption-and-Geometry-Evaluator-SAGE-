from __future__ import annotations

from typing import Any

from ..plan_guard import reconcile_structure_plan
from ..schemas import AgentSummary, ParsedIntent, StructureAwarePlan, StructureProfile

from .base import BaseAgent


class NullAgent(BaseAgent):
    def interpret_request(self, text: str) -> ParsedIntent:
        return ParsedIntent(
            status="unsupported",
            intent="unknown",
            missing_fields=[],
            questions=["Local language model support is disabled."],
        )

    def plan_from_structure(
        self,
        intent: ParsedIntent,
        profile: StructureProfile,
    ) -> StructureAwarePlan:
        return reconcile_structure_plan(intent, profile)

    def summarize_result(self, batch_result: dict[str, Any]) -> AgentSummary:
        counts = dict(batch_result.get("counts") or {})
        return AgentSummary(
            title=str(batch_result.get("name") or batch_result.get("batch_id") or "SAGE_AI batch"),
            status=str(batch_result.get("status", "unknown")),
            overview=(
                f"Completed {counts.get('succeeded', 0)} jobs, "
                f"failed {counts.get('failed', 0)}, and cancelled {counts.get('cancelled', 0)}."
            ),
        )
