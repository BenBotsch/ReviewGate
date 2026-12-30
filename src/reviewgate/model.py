"""Chat model with tool calling."""

import json
from typing import Any, Protocol

import httpx

Message = dict[str, Any]


class ChatModel(Protocol):
    """A model that answers with text or with tool calls."""

    async def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> Message:
        """Return the next assistant message."""
        ...

    async def judge(self, system: str, question: str) -> dict[str, Any]:
        """Answer one yes or no question as ``{"reason": ..., "violated": ...}``."""
        ...


class OllamaModel:
    """A local model served by Ollama."""

    def __init__(self, name: str = "qwen3:8b", url: str = "http://127.0.0.1:11434") -> None:
        self.name = name
        self.url = url

    async def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> Message:
        """Return the next assistant message."""
        return await self._post(messages, tools=tools)

    async def judge(self, system: str, question: str) -> dict[str, Any]:
        """Answer one yes or no question with a fixed JSON shape."""
        shape = {
            "type": "object",
            "properties": {"reason": {"type": "string"}, "violated": {"type": "boolean"}},
            "required": ["reason", "violated"],
        }
        messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        message = await self._post(messages, format=shape)
        answer: dict[str, Any] = json.loads(message["content"])
        return answer

    async def _post(self, messages: list[Message], **extra: Any) -> Message:
        async with httpx.AsyncClient(base_url=self.url, timeout=300) as client:
            response = await client.post(
                "/api/chat",
                json={
                    "model": self.name,
                    "messages": messages,
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0, "seed": 1, "num_ctx": 8192},
                    **extra,
                },
            )
            response.raise_for_status()
            message: Message = response.json()["message"]
            return message
