"""Anthropic models on Amazon Bedrock, behind the small part of the OpenAI client the agent uses.

Bedrock serves Claude models through its Converse API, not through the OpenAI-compatible
endpoint. ``ConverseLLM`` accepts the same ``chat.completions.create`` call as the OpenAI client
(messages, tools, max_completion_tokens) and returns an object with the same fields the agent
reads, so the agent loop is identical for every model.

Prompt caching is on: the tool definitions, the instructions and the conversation so far are
marked as cache points, so each turn re-reads the earlier turns at the cached price.
"""

from __future__ import annotations

import json
import os
import re
import time
from types import SimpleNamespace

import httpx

from .agent import FatalLLMError

CACHE_POINT = {"cachePoint": {"type": "default"}}


def is_converse_model(model: str) -> bool:
    return "anthropic." in model


def to_converse(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """OpenAI chat messages -> (system blocks, Converse messages with alternating roles)."""
    system: list[dict] = []
    out: list[dict] = []

    def add(role: str, blocks: list[dict]) -> None:
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for m in messages:
        role, text = m["role"], m.get("content") or ""
        if role == "system":
            system.append({"text": text})
        elif role == "user":
            add("user", [{"text": text or " "}])
        elif role == "assistant":
            blocks: list[dict] = [{"text": text}] if text.strip() else []
            for call in m.get("tool_calls") or []:
                try:
                    args = json.loads(call["function"]["arguments"] or "{}")
                except ValueError:
                    args = {}
                blocks.append({"toolUse": {"toolUseId": call["id"], "name": call["function"]["name"],
                                           "input": args if isinstance(args, dict) else {}}})
            add("assistant", blocks or [{"text": " "}])
        elif role == "tool":
            add("user", [{"toolResult": {"toolUseId": m["tool_call_id"], "content": [{"text": text or " "}]}}])
    # A user message must open with its tool results, before any plain text merged into it.
    for msg in out:
        if msg["role"] == "user":
            msg["content"].sort(key=lambda b: "toolResult" not in b)
    return system, out


class _Completions:
    def __init__(self, owner: "ConverseLLM") -> None:
        self.owner = owner

    def create(self, *, model: str, messages: list[dict], max_completion_tokens: int = 4000,
               tools: list[dict] | None = None, **_ignored) -> SimpleNamespace:
        system, conv = to_converse(messages)
        body: dict = {"messages": conv, "inferenceConfig": {"maxTokens": max_completion_tokens}}
        if system:
            body["system"] = [*system, CACHE_POINT]
        if conv and conv[-1]["role"] == "user":
            conv[-1]["content"].append(CACHE_POINT)
        if tools:
            body["toolConfig"] = {"tools": [
                *[{"toolSpec": {"name": t["function"]["name"], "description": t["function"]["description"],
                                "inputSchema": {"json": t["function"]["parameters"]}}} for t in tools],
                CACHE_POINT]}
        elif any("toolUse" in b or "toolResult" in b for m in conv for b in m["content"]):
            # Converse needs the tool definitions whenever the history contains tool blocks.
            body["toolConfig"] = {"tools": self.owner.last_tools, "toolChoice": {"auto": {}}}
            body["messages"][-1]["content"].insert(-1, {"text": "Reminder: do not call any tool in this reply."})
        if tools:
            self.owner.last_tools = body["toolConfig"]["tools"]
        data = self.owner.post(model, body)
        text, calls = "", []
        for block in data["output"]["message"]["content"]:
            if "text" in block:
                text += block["text"]
            elif "toolUse" in block:
                use = block["toolUse"]
                calls.append(SimpleNamespace(id=use["toolUseId"], type="function", function=SimpleNamespace(
                    name=use["name"], arguments=json.dumps(use.get("input") or {}, ensure_ascii=False))))
        if not tools:
            calls = []  # final turn: a tool call here is ignored, the text is the answer
        u = data.get("usage", {})
        read, write = u.get("cacheReadInputTokens", 0) or 0, u.get("cacheWriteInputTokens", 0) or 0
        usage = SimpleNamespace(
            prompt_tokens=(u.get("inputTokens", 0) or 0) + read + write, completion_tokens=u.get("outputTokens", 0) or 0,
            prompt_tokens_details=SimpleNamespace(cached_tokens=read, cache_write_tokens=write))
        message = SimpleNamespace(content=text, tool_calls=calls or None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=data.get("stopReason"))], usage=usage)


class ConverseLLM:
    """Drop-in for ``OpenAI()`` where the agent calls ``llm.chat.completions.create``."""

    def __init__(self, timeout: float = 300) -> None:
        base = os.environ.get("OPENAI_BASE_URL", "")
        region = re.search(r"bedrock-runtime\.([a-z0-9-]+)\.amazonaws", base)
        self.url = f"https://bedrock-runtime.{region.group(1) if region else 'us-east-1'}.amazonaws.com"
        self.http = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
        self.last_tools: list[dict] = []
        self.chat = SimpleNamespace(completions=_Completions(self))

    def post(self, model: str, body: dict) -> dict:
        delay, last = 2.0, ""
        for _ in range(7):
            try:
                r = self.http.post(f"{self.url}/model/{model}/converse", json=body)
            except httpx.HTTPError as exc:
                last = f"{type(exc).__name__}: {exc}"
            else:
                if r.status_code == 200:
                    return r.json()
                last = f"{r.status_code}: {r.text[:300]}"
                if r.status_code in (401, 403):
                    raise FatalLLMError(last)
                if r.status_code not in (408, 424, 429) and r.status_code < 500:
                    raise RuntimeError(last)
            time.sleep(delay)
            delay = min(delay * 2, 60)
        raise RuntimeError(last)
