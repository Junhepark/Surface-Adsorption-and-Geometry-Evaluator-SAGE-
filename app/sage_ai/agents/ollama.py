from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, TypeVar
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ValidationError

from ..intent_guard import reconcile_intent
from ..plan_guard import reconcile_structure_plan
from ..schemas import AgentSummary, ParsedIntent, StructureAwarePlan, StructureProfile

from .base import BaseAgent
from .prompts import INTERPRET_SYSTEM_PROMPT, PLAN_SYSTEM_PROMPT, SUMMARY_SYSTEM_PROMPT


T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class OllamaAgentConfig:
    model: str = "qwen3.5:4b-q4_K_M"
    endpoint: str = "http://127.0.0.1:11434"
    timeout_seconds: float = 180.0
    keep_alive: str | int = "2m"
    context_length: int = 4096
    max_output_tokens: int = 512
    validation_retries: int = 1


class OllamaAgent(BaseAgent):
    def __init__(self, config: OllamaAgentConfig | None = None) -> None:
        self.config = config or OllamaAgentConfig()

    def interpret_request(self, text: str) -> ParsedIntent:
        interpreted = self._structured_chat(
            response_model=ParsedIntent,
            system_prompt=INTERPRET_SYSTEM_PROMPT,
            user_content=text,
        )
        return reconcile_intent(text, interpreted)

    def plan_from_structure(
        self,
        intent: ParsedIntent,
        profile: StructureProfile,
    ) -> StructureAwarePlan:
        proposed = self._structured_chat(
            response_model=StructureAwarePlan,
            system_prompt=PLAN_SYSTEM_PROMPT,
            user_content=json.dumps(
                {
                    "intent": intent.model_dump(mode="json"),
                    "structure_profile": profile.model_dump(mode="json"),
                },
                ensure_ascii=False,
            ),
        )
        return reconcile_structure_plan(intent, profile, proposed)

    def summarize_result(self, batch_result: dict[str, Any]) -> AgentSummary:
        return self._structured_chat(
            response_model=AgentSummary,
            system_prompt=SUMMARY_SYSTEM_PROMPT,
            user_content=json.dumps(batch_result, ensure_ascii=False, default=str),
        )

    def unload(self) -> None:
        self._post(
            "/api/generate",
            {
                "model": self.config.model,
                "prompt": "",
                "stream": False,
                "keep_alive": 0,
            },
        )

    def _structured_chat(
        self,
        *,
        response_model: type[T],
        system_prompt: str,
        user_content: str,
    ) -> T:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        last_error: Exception | None = None
        for attempt in range(max(0, int(self.config.validation_retries)) + 1):
            payload = {
                "model": self.config.model,
                "messages": messages,
                "stream": False,
                "think": False,
                "format": response_model.model_json_schema(),
                "keep_alive": self.config.keep_alive,
                "options": {
                    "temperature": 0,
                    "num_ctx": int(self.config.context_length),
                    "num_predict": int(self.config.max_output_tokens),
                },
            }
            response = self._post("/api/chat", payload)
            try:
                content = str(response["message"]["content"])
            except Exception as exc:
                raise RuntimeError("Ollama response did not contain message.content.") from exc
            try:
                return response_model.model_validate_json(content)
            except ValidationError as exc:
                last_error = exc
                if attempt >= int(self.config.validation_retries):
                    break
                messages = [
                    *messages,
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": (
                            "The JSON did not satisfy the supplied schema. Correct only the "
                            "JSON and return the complete object. Validation error: "
                            f"{str(exc)[:1200]}"
                        ),
                    },
                ]
        raise RuntimeError(
            f"Ollama returned invalid structured output for {response_model.__name__}: "
            f"{last_error}"
        ) from last_error

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = Request(
            f"{self.config.endpoint.rstrip('/')}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.config.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {body}") from exc
        except URLError as exc:
            raise RuntimeError(
                f"Could not connect to Ollama at {self.config.endpoint}. "
                "Start Ollama and pull the configured model first."
            ) from exc
