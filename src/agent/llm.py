"""Client for any OpenAI-compatible server: vLLM (local or Azure) or Ollama (fallback)."""

import json
import os
import re
from dataclasses import dataclass, field

import httpx


@dataclass
class LLMReply:
    text: str
    tool_calls: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient:
    def __init__(self, base_url=None, model=None, api_key=None, extra=None, timeout=180.0):
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "http://localhost:8001/v1")).rstrip(
            "/"
        )
        self.model = model or os.getenv("LLM_MODEL", "qwen3-0.6b")
        # Qwen3 "thinks" by default. That costs hundreds of tokens per answer on a CPU.
        default_extra = '{"chat_template_kwargs": {"enable_thinking": false}}'
        self.extra = (
            extra if extra is not None else json.loads(os.getenv("LLM_EXTRA_BODY", default_extra))
        )
        key = api_key or os.getenv("LLM_API_KEY", "")
        self._http = httpx.Client(
            timeout=timeout, headers={"Authorization": f"Bearer {key}"} if key else {}
        )

    def chat(self, messages: list[dict], max_tokens: int = 200, **options) -> LLMReply:
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            **self.extra,
            **options,
        }
        response = self._http.post(f"{self.base_url}/chat/completions", json=body)
        response.raise_for_status()
        data = response.json()
        message = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        text = re.sub(r"<think>.*?(</think>|$)", "", message.get("content") or "", flags=re.S)
        return LLMReply(
            text=text.strip(),
            tool_calls=message.get("tool_calls") or [],
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )
