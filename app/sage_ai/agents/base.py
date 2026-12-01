from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..schemas import AgentSummary, ParsedIntent, StructureAwarePlan, StructureProfile


class BaseAgent(ABC):
    @abstractmethod
    def interpret_request(self, text: str) -> ParsedIntent:
        raise NotImplementedError

    def plan_from_structure(
        self,
        intent: ParsedIntent,
        profile: StructureProfile,
    ) -> StructureAwarePlan:
        raise NotImplementedError

    @abstractmethod
    def summarize_result(self, batch_result: dict[str, Any]) -> AgentSummary:
        raise NotImplementedError

    def unload(self) -> None:
        """Release model resources when the provider supports it."""
