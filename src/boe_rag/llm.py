from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import httpx

from boe_rag.config import Settings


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
        return str(payload.get("message", {}).get("content", "")).strip()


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
        payload: dict[str, Any] = response.json()
        return str(payload["choices"][0]["message"]["content"]).strip()


def build_generator(settings: Settings) -> ChatGenerator | None:
    if settings.llm_provider == "none":
        return None
    if settings.llm_provider == "ollama":
        return OllamaGenerator(settings)
    if settings.llm_provider == "openai_compatible":
        return OpenAICompatibleGenerator(settings)
    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
