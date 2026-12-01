from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    ollama_endpoint: str
    ollama_model: str
    ref_gas_dir: Path | None
    embedded_worker: bool
    worker_poll_seconds: float

    @classmethod
    def from_env(cls) -> "Settings":
        ref_gas = os.getenv("SAGE_REF_GAS_DIR")
        embedded_value = os.getenv("SAGE_AI_EMBEDDED_WORKER", "1").strip().lower()
        return cls(
            data_dir=Path(os.getenv("SAGE_AI_DATA", "sage_ai_data_v2")).expanduser(),
            ollama_endpoint=os.getenv("OLLAMA_ENDPOINT", "http://127.0.0.1:11434"),
            ollama_model=os.getenv("SAGE_AI_MODEL", "qwen3.5:4b-q4_K_M"),
            ref_gas_dir=Path(ref_gas).expanduser() if ref_gas else None,
            embedded_worker=embedded_value not in {"0", "false", "no", "off"},
            worker_poll_seconds=max(
                0.2,
                float(os.getenv("SAGE_AI_WORKER_POLL_SECONDS", "1.0")),
            ),
        )
