"""Remote-Lab-safe local LLM client abstraction for ITAssist.

Rules:
- Zero external API keys or paid cloud-only dependencies.
- Supports local HuggingFace Transformers (`Qwen/Qwen2.5-1.5B-Instruct` or
  `Qwen/Qwen2.5-3B-Instruct`) with automatic CPU fallback and deterministic seeds.
- Supports local Ollama (`http://localhost:11434`) via stdlib urllib (no extra deps).
- Provides `MockLLMClient` strictly for fast offline `pytest` unit tests.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional


_JSON_FENCE_REGEX = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_from_text(raw_text: str) -> Dict[str, Any]:
    """Deterministically parse a JSON object from raw LLM text output.

    Handles:
    1. Pure JSON object strings.
    2. Markdown fenced ```json { ... } ``` blocks.
    3. Leading/trailing prose wrapping a balanced `{ ... }` JSON object.

    Raises ValueError if no valid JSON object (dict) can be extracted.
    """
    if not raw_text or not raw_text.strip():
        raise ValueError("Cannot extract JSON from empty LLM output.")

    text = raw_text.strip()

    # 1. Direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fence
    fence_match = _JSON_FENCE_REGEX.search(text)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # 3. Balanced brace scan for first valid JSON object
    start_idx = text.find("{")
    while start_idx != -1:
        depth = 0
        in_string = False
        escape_next = False
        for idx in range(start_idx, len(text)):
            ch = text[idx]
            if escape_next:
                escape_next = False
                continue
            if ch == "\\" and in_string:
                escape_next = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if not in_string:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[start_idx : idx + 1]
                        try:
                            parsed = json.loads(candidate)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break
        start_idx = text.find("{", start_idx + 1)

    raise ValueError(f"Failed to extract a valid JSON object from LLM output: {text[:200]!r}")


class BaseLLMClient(ABC):
    """Abstract base class for Remote-Lab-compatible open-source LLM backends."""

    model_id: str = "unspecified"
    seed: int = 42

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        """Generate a text completion for the given prompt."""

    def extract_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        schema_hint: Optional[Dict[str, Any]] = None,
        max_new_tokens: int = 256,
    ) -> Dict[str, Any]:
        """Request strict JSON output from the model and parse it deterministically."""
        hint_block = ""
        if schema_hint:
            hint_block = (
                "\nReturn ONLY a valid JSON object matching this schema hint:\n"
                f"{json.dumps(schema_hint, indent=2)}\n"
            )
        effective_system = (
            (system_prompt.strip() + "\n") if system_prompt else ""
        ) + "Respond with ONLY a valid JSON object and no surrounding commentary."
        raw = self.generate(
            prompt=prompt + hint_block,
            system_prompt=effective_system,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
        return extract_json_from_text(raw)


class LocalTransformersLLMClient(BaseLLMClient):
    """Local HuggingFace Transformers client with automatic CPU fallback.

    Defaults to `Qwen/Qwen2.5-1.5B-Instruct` (also supports `Qwen/Qwen2.5-3B-Instruct`).
    Loads weights lazily on first `generate()` call so imports and unit tests stay fast.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        self.model_id = model_id
        self.seed = seed
        self.device = device
        self.resolved_device: str = "cpu"
        self._tokenizer: Any = None
        self._model: Any = None

    def load(self) -> None:
        """Lazily load local tokenizer & model with deterministic seeding and CPU fallback."""
        if self._model is not None and self._tokenizer is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(self.seed)
        has_cuda = torch.cuda.is_available()
        if self.device == "auto":
            self.resolved_device = "cuda" if has_cuda else "cpu"
        elif self.device == "cuda" and not has_cuda:
            self.resolved_device = "cpu"
        else:
            self.resolved_device = self.device

        dtype = torch.float16 if self.resolved_device == "cuda" else torch.float32

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
        )
        self._model.to(self.resolved_device)
        self._model.eval()

    def _format_prompt(self, prompt: str, system_prompt: Optional[str]) -> str:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if self._tokenizer is not None and hasattr(self._tokenizer, "apply_chat_template"):
            try:
                return self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass

        if system_prompt:
            return f"System: {system_prompt}\nUser: {prompt}\nAssistant:"
        return f"User: {prompt}\nAssistant:"

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        self.load()
        import torch

        torch.manual_seed(self.seed)
        formatted = self._format_prompt(prompt, system_prompt)
        inputs = self._tokenizer(formatted, return_tensors="pt").to(self.resolved_device)
        input_len = inputs["input_ids"].shape[-1]

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0][input_len:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class OllamaLLMClient(BaseLLMClient):
    """Local Ollama HTTP client (`http://localhost:11434`) using Python stdlib only."""

    def __init__(
        self,
        model_id: str = "qwen2.5:1.5b",
        base_url: str = "http://localhost:11434",
        seed: int = 42,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.seed = seed
        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model_id,
            "messages": messages,
            "stream": False,
            "options": {
                "seed": self.seed,
                "temperature": temperature,
                "num_predict": max_new_tokens,
            },
        }
        req = urllib.request.Request(
            url=f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Failed to reach local Ollama server at {self.base_url}: {exc}"
            ) from exc

        return str(body.get("message", {}).get("content", "")).strip()


class MockLLMClient(BaseLLMClient):
    """Offline deterministic LLM client strictly for fast `pytest` unit tests."""

    def __init__(
        self,
        responses: Optional[List[str]] = None,
        responder: Optional[Callable[[str, Optional[str]], str]] = None,
        default_response: str = '{"intent": "general_fallback", "extracted_slots": {}}',
    ) -> None:
        self.model_id = "mock-offline-pytest-v1"
        self.seed = 42
        self._responses: List[str] = list(responses or [])
        self._responder = responder
        self._default_response = default_response
        self.calls: List[Dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
            }
        )
        if self._responder is not None:
            return self._responder(prompt, system_prompt)
        if self._responses:
            return self._responses.pop(0)
        return self._default_response


# Backward-compatible aliases for scaffold imports
LLMClient = BaseLLMClient
LocalHFLLMClient = LocalTransformersLLMClient
MockDeterministicLLMClient = MockLLMClient
