"""LLM providers behind one tiny interface. Neutral message format:

  {"role": "user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [ToolCall, ...]}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str(json)}

Privacy: OllamaLLM talks to localhost only. AnthropicLLM sends tool *results* (your hardware facts) to a
cloud API, so the CLI refuses to use it without an explicit --allow-cloud.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Protocol

import httpx


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMReply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLM(Protocol):
    name: str

    def chat(self, system: str, messages: list[dict], tools: list[dict]) -> LLMReply: ...


# ------------------------------------------------------------------ Ollama (local, offline)
def to_ollama_messages(system: str, messages: list[dict]) -> list[dict]:
    out = [{"role": "system", "content": system}]
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            out.append({"role": "assistant", "content": m.get("content", ""),
                        "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in m["tool_calls"]]})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_name": m["name"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


class OllamaLLM:
    def __init__(self, model: str | None = None, host: str | None = None, client: httpx.Client | None = None):
        self.model = model or os.environ.get("HWA_OLLAMA_MODEL", "qwen2.5:7b-instruct")
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.client = client or httpx.Client(timeout=120)
        self.name = f"ollama:{self.model}"

    @classmethod
    def reachable(cls, host: str | None = None) -> bool:
        try:
            h = (host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
            return httpx.get(h + "/api/tags", timeout=0.7).status_code == 200
        except httpx.HTTPError:
            return False

    def chat(self, system, messages, tools) -> LLMReply:
        body = {"model": self.model, "stream": False, "options": {"temperature": 0},
                "messages": to_ollama_messages(system, messages),
                "tools": [{"type": "function", "function": t} for t in tools]}
        r = self.client.post(f"{self.host}/api/chat", json=body)
        r.raise_for_status()
        msg = r.json()["message"]
        calls = []
        for i, c in enumerate(msg.get("tool_calls") or []):
            args = c["function"].get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {"_unparseable": args}
            calls.append(ToolCall(f"call_{i}", c["function"]["name"], args))
        return LLMReply(msg.get("content") or "", calls)


# ------------------------------------------------------------------ Anthropic (cloud, opt-in)
def to_anthropic_messages(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)           # all results for one turn go in ONE user message
            else:
                out.append({"role": "user", "content": [block]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            blocks = ([{"type": "text", "text": m["content"]}] if m.get("content") else []) + \
                     [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in m["tool_calls"]]
            out.append({"role": "assistant", "content": blocks})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


class AnthropicLLM:
    def __init__(self, model: str | None = None, api_key: str | None = None, client: httpx.Client | None = None):
        self.model = model or os.environ.get("HWA_ANTHROPIC_MODEL", "claude-haiku-5-5")
        self.key = api_key or os.environ["ANTHROPIC_API_KEY"]
        self.client = client or httpx.Client(timeout=60)
        self.name = f"anthropic:{self.model}"

    def chat(self, system, messages, tools) -> LLMReply:
        body = {"model": self.model, "max_tokens": 1024, "temperature": 0, "system": system,
                "messages": to_anthropic_messages(messages),
                "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]}
        r = self.client.post("https://api.anthropic.com/v1/messages", json=body,
                             headers={"x-api-key": self.key, "anthropic-version": "2023-06-01"})
        r.raise_for_status()
        text, calls = "", []
        for b in r.json()["content"]:
            if b["type"] == "text":
                text += b["text"]
            elif b["type"] == "tool_use":
                calls.append(ToolCall(b["id"], b["name"], b["input"]))
        return LLMReply(text, calls)
