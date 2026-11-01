from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import httpx

from boe_rag.config import Settings


class LLMResponseError(RuntimeError):
    """The LLM backend answered, but not with a usable chat completion."""


def _content(message: Any) -> str:
    # `content` puede venir a null (p. ej. respuestas con tool_calls o rechazos):
    # str(None) devolvía literalmente "None" como respuesta jurídica.
    if not isinstance(message, dict):
        raise LLMResponseError("LLM response has no message object")
    content = message.get("content")
    if content is None:
        return ""
    if not isinstance(content, str):
        raise LLMResponseError("LLM message content is not text")
    return content.strip()


class ChatGenerator(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def generate(self, system: str, user: str) -> str:
        raise NotImplementedError


class OllamaGenerator(ChatGenerator):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def model_name(self) -> str:
        return f"ollama/{self.settings.llm_model}"

    def generate(self, system: str, user: str) -> str:
        response = httpx.post(
            f"{self.settings.llm_base_url.rstrip('/')}/api/chat",
            timeout=self.settings.llm_timeout,
            json={
                "model": self.settings.llm_model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "options": {"temperature": self.settings.llm_temperature},
            },
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise LLMResponseError("Unexpected Ollama response")
        return _content(payload.get("message"))


class OpenAICompatibleGenerator(ChatGenerator):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def model_name(self) -> str:
        return f"openai-compatible/{self.settings.llm_model}"

    def generate(self, system: str, user: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"
        response = httpx.post(
            f"{self.settings.llm_base_url.rstrip('/')}/v1/chat/completions",
            timeout=self.settings.llm_timeout,
            headers=headers,
            json={
                "model": self.settings.llm_model,
                "temperature": self.settings.llm_temperature,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        response.raise_for_status()
        payload = response.json()
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LLMResponseError("Unexpected OpenAI-compatible response: no choices")
        return _content(choices[0].get("message"))


def build_generator(settings: Settings) -> ChatGenerator | None:
    if settings.llm_provider == "none":
        return None
    if settings.llm_provider == "ollama":
        return OllamaGenerator(settings)
    if settings.llm_provider == "openai_compatible":
        return OpenAICompatibleGenerator(settings)
    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
