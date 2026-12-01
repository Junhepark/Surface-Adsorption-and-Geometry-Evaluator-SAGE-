from __future__ import annotations

from .agents.base import BaseAgent
from .agents.prompts import AGENT_CONTRACT_VERSION
from .enums import FacetPolicy, ReactionMode, SubstitutionCountPolicy
from .schemas import (
    BatchRequest,
    FacetSpec,
    ParsedIntent,
    ScreeningSpec,
    StructureSource,
    SubstitutionSpec,
)


class IntentNotReady(ValueError):
    def __init__(self, intent: ParsedIntent) -> None:
        self.intent = intent
        super().__init__(f"Intent is not ready: {intent.status}")


class NaturalLanguageParser:
    def __init__(self, agent: BaseAgent) -> None:
        self.agent = agent

    def parse(self, text: str) -> ParsedIntent:
        return self.agent.interpret_request(text)

    def to_batch_request(self, intent: ParsedIntent, *, name: str = "SAGE_AI batch") -> BatchRequest:
        required = {
            "source_kind": intent.source_kind,
            "source_value": intent.source_value,
            "structure_kind": intent.structure_kind,
            "host": intent.host,
            "dopants": intent.dopants,
            "depth": intent.depth,
        }
        missing = [key for key, value in required.items() if value is None or value == []]
        if intent.facet_policy == FacetPolicy.EXPLICIT and intent.facet is None:
            missing.append("facet")
        if (
            intent.substitution_count_policy == SubstitutionCountPolicy.EXPLICIT
            and intent.substitution_count is None
        ):
            missing.append("substitution_count")
        if intent.status != "ready" or missing:
            merged = list(dict.fromkeys([*intent.missing_fields, *missing]))
            intent = intent.model_copy(update={"missing_fields": merged})
            raise IntentNotReady(intent)

        reaction = intent.reaction or ReactionMode.HER
        adsorbates = intent.adsorbates or (["H*"] if reaction == ReactionMode.HER else [])
        return BatchRequest(
            name=name,
            source=StructureSource(
                kind=intent.source_kind,
                value=intent.source_value,
                structure_kind=intent.structure_kind,
            ),
            substitutions=[
                SubstitutionSpec(
                    host=intent.host,
                    dopants=intent.dopants,
                    target_count=intent.substitution_count or 1,
                    target_fraction=intent.target_fraction,
                    depth=intent.depth,
                )
            ],
            facet=FacetSpec(miller=intent.facet) if intent.facet else None,
            screening=ScreeningSpec(
                enabled=intent.reaction is not None or bool(intent.adsorbates),
                reaction=reaction,
                adsorbates=adsorbates,
            ),
            metadata={
                "origin": "natural_language_agent",
                "agent_contract_version": AGENT_CONTRACT_VERSION,
                "facet_policy": str(intent.facet_policy),
                "substitution_count_policy": str(intent.substitution_count_policy),
                "agent_decisions": [
                    decision.model_dump(mode="json") for decision in intent.decisions
                ],
                "agent_assumptions": list(intent.assumptions),
                "agent_warnings": list(intent.warnings),
            },
        )
