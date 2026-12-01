from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from typing import Any, TypeVar

from pydantic import BaseModel

from ..intent_guard import reconcile_intent
from ..plan_guard import reconcile_structure_plan
from ..schemas import AgentSummary, ParsedIntent, StructureAwarePlan, StructureProfile
from .base import BaseAgent
from .prompts import INTERPRET_SYSTEM_PROMPT, PLAN_SYSTEM_PROMPT, SUMMARY_SYSTEM_PROMPT


T = TypeVar("T", bound=BaseModel)


def _strict_json_schema(response_model: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic schema to the strict Structured Outputs subset."""
    schema = deepcopy(response_model.model_json_schema())

    def normalize(node: Any) -> None:
        if isinstance(node, dict):
            node.pop("default", None)
            properties = node.get("properties")
            if isinstance(properties, dict):
                node["additionalProperties"] = False
                node["required"] = list(properties)
            for value in node.values():
                normalize(value)
        elif isinstance(node, list):
            for value in node:
                normalize(value)

    normalize(schema)
    return schema


@dataclass(frozen=True)
class OpenAIAgentConfig:
    api_key: str
    model: str = "gpt-4o-mini"


class OpenAIAgent(BaseAgent):
    """Optional session-key OpenAI adapter using strict structured output."""

    def __init__(self, config: OpenAIAgentConfig) -> None:
        if not config.api_key.strip():
            raise ValueError("OpenAI API key is empty.")
        self.config = config

    def interpret_request(self, text: str) -> ParsedIntent:
        interpreted = self._structured_response(
            response_model=ParsedIntent,
            instructions=INTERPRET_SYSTEM_PROMPT,
            input_text=text,
        )
        return reconcile_intent(text, interpreted)

    def plan_from_structure(
        self,
        intent: ParsedIntent,
        profile: StructureProfile,
    ) -> StructureAwarePlan:
        proposed = self._structured_response(
            response_model=StructureAwarePlan,
            instructions=PLAN_SYSTEM_PROMPT,
            input_text=json.dumps(
                {
                    "intent": intent.model_dump(mode="json"),
                    "structure_profile": profile.model_dump(mode="json"),
                },
                ensure_ascii=False,
            ),
        )
        return reconcile_structure_plan(intent, profile, proposed)

    def summarize_result(self, batch_result: dict[str, Any]) -> AgentSummary:
        return self._structured_response(
            response_model=AgentSummary,
            instructions=SUMMARY_SYSTEM_PROMPT,
            input_text=json.dumps(batch_result, ensure_ascii=False, default=str),
        )

    def _structured_response(
        self,
        *,
        response_model: type[T],
        instructions: str,
        input_text: str,
    ) -> T:
        try:
            from openai import OpenAI
        except Exception as exc:
            raise RuntimeError(
                "The OpenAI integration package is missing. Install it with `python -m pip install -e '.[llm]'`."
            ) from exc

        client = OpenAI(api_key=self.config.api_key.strip())
        response = client.responses.create(
            model=self.config.model,
            instructions=instructions,
            input=input_text,
            text={
                "format": {
                    "type": "json_schema",
                    "name": response_model.__name__.lower(),
                    "schema": _strict_json_schema(response_model),
                    "strict": True,
                }
            },
            store=False,
        )
        output_text = str(getattr(response, "output_text", "") or "").strip()
        if not output_text:
            raise RuntimeError("OpenAI response did not contain output_text.")
        return response_model.model_validate_json(output_text)
