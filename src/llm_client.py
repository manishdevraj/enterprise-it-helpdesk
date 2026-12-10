"""Abstract LLMClient interface for BITS Remote Lab compatibility.

Owner: Task 2
Rules:
- Never hardcode API keys or paid cloud-only dependencies.
- Default to open-source local models runnable in the BITS Remote Lab
  (e.g., Qwen/Qwen2.5-3B-Instruct or Qwen/Qwen2.5-1.5B-Instruct).
- Provide deterministic seeds for reproducibility.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class LLMClient(ABC):
    """Abstract base class for local open-source LLM backends."""

    model_id: str = "unspecified"

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        """Generate a text completion for the given prompt."""

    @abstractmethod
    def extract_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        schema_hint: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Extract a structured JSON dictionary (e.g., fallback intent/slot parsing)."""


class LocalHFLLMClient(LLMClient):
    """HuggingFace transformers local model client (CPU/GPU Remote Lab compatible)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        self.model_id = model_id
        self.seed = seed
        self.device = device
        self._tokenizer = None
        self._model = None

    def load(self) -> None:
        """Lazily load tokenizer and model weights with deterministic seeding."""
        raise NotImplementedError("Task 2 owner: implement local HF model loading.")

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        raise NotImplementedError("Task 2 owner: implement LocalHFLLMClient.generate().")

    def extract_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        schema_hint: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        raise NotImplementedError("Task 2 owner: implement LocalHFLLMClient.extract_json().")


class MockDeterministicLLMClient(LLMClient):
    """Lightweight deterministic client for fast pytest unit tests without GPU weights."""

    def __init__(self, responses: Optional[List[str]] = None) -> None:
        self.model_id = "mock-deterministic-v1"
        self._responses = list(responses or [])

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        if self._responses:
            return self._responses.pop(0)
        return "Mock response (Task 2 owner to extend for unit testing)."

    def extract_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        schema_hint: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {}
