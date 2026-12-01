from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .base import CandidatePlanner, JobContext, JobExecutor
from ..schemas import BatchRequest, CandidatePlan


class DemoPlanner(CandidatePlanner):
    """Dependency-free planner for queue and UI validation."""

    def plan(
        self,
        request: BatchRequest,
        *,
        batch_id: str,
        batch_dir: Path,
    ) -> Sequence[CandidatePlan]:
        plans: list[CandidatePlan] = []
        per_dopant = int(request.metadata.get("demo_candidates_per_dopant", 2))
        for spec in request.substitutions:
            for dopant in spec.dopants:
                for orbit in range(min(per_dopant, spec.max_candidates_per_dopant)):
                    candidate_id = f"demo_{spec.host}_{dopant}_{spec.depth}_{orbit}"
                    plans.append(
                        CandidatePlan(
                            candidate_id=candidate_id,
                            label=f"{spec.host}→{dopant} | {spec.depth} | orbit {orbit}",
                            payload={
                                "candidate_id": candidate_id,
                                "host": spec.host,
                                "dopant": dopant,
                                "depth": spec.depth,
                                "orbit": orbit,
                                "simulate_failure": candidate_id
                                in set(request.metadata.get("simulate_failures", [])),
                            },
                        )
                    )
        return plans


class DemoExecutor(JobExecutor):
    def execute(self, payload: dict[str, Any], context: JobContext) -> dict[str, Any]:
        context.report_progress(1, 2, "deterministic validation")
        if payload.get("simulate_failure"):
            raise RuntimeError("simulated candidate failure")
        context.report_progress(2, 2, "result stored")
        return {
            "candidate_id": payload["candidate_id"],
            "valid": True,
            "host": payload["host"],
            "dopant": payload["dopant"],
            "depth": payload["depth"],
            "energy_eV": -float(payload.get("orbit", 0)),
            "adapter": "demo",
        }
