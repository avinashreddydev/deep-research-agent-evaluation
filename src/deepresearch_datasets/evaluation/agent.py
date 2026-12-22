"""A tool-calling deep research agent over the corpus API.

One *turn* is one call to the language model. In a turn the model either calls tools
(search, open, find) or gives its final answer. The agent stops when the model answers
or when the turn limit is reached; on the last turn it is asked to answer without tools.

Context is a sliding window over the history: the model always sees the system prompt,
the question and the most recent turns that fit in the context limit (128k tokens by
default). Older turns are dropped whole, oldest first.

Everything the agent does is recorded in a trajectory dict for later analysis.
"""

from __future__ import annotations

import json
import re
import time
from functools import lru_cache

import tiktoken

from openai import APIConnectionError, APIStatusError, AuthenticationError, OpenAI, PermissionDeniedError, RateLimitError
from renux import ApiError, CorpusClient

SYSTEM_PROMPT = """You are a deep research agent. Answer the user's question using only a fixed document corpus, \
which you reach through three tools:

- search(query, topn): find documents. Each result has a url, a title and a description of the whole document.
- open(url): read the text of a document. Long documents are cut off; use find to reach the rest.
- find(url, txt): locate an exact string inside one document and read the text around it.

The question usually cannot be answered from a single search. Break it into parts, search for each part with \
short, specific queries, and vary your queries when results are not useful. Open the documents that look \
relevant and verify facts in their text before relying on them.

When you are confident, or cannot make further progress, stop calling tools and reply in exactly this format:

Explanation: <how the evidence you found leads to the answer>
Exact Answer: <the short final answer>
Confidence: <0-100>%"""

EMPTY_NUDGE = (
    "Your last reply was empty. Continue your research with the tools, or, if you are done, give your final "
    "answer in the required format (Explanation, Exact Answer, Confidence)."
)
MAX_EMPTY_REPLIES = 3  # consecutive empty replies tolerated before the task is ended without an answer

FINAL_NUDGE = (
    "You have reached the limit on the number of turns. Do not call any tools. "
    "Give your best final answer now in the required format (Explanation, Exact Answer, Confidence)."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the corpus. Returns the top documents for the query, each with a url, a title "
            "and a description of the whole document.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for."},
                    "topn": {"type": "integer", "description": "Number of results, 1-10. Default 5."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open",
            "description": "Open a document by the url that search returned and read its text.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "A url returned by search."}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find",
            "description": "Find an exact string inside one document and return the text around each match.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "A url returned by search."},
                    "txt": {"type": "string", "description": "The exact text to look for."},
                },
                "required": ["url", "txt"],
            },
        },
    },
]


OMITTED_NOTE = ("[{n} earlier turn(s) of your work are no longer shown because of the context limit. "
                "Continue from the turns below; search or open again if you need something from before.]")


@lru_cache(maxsize=1)
def _encoding():
    return tiktoken.get_encoding("o200k_base")


def count_tokens(message: dict) -> int:
    """Approximate tokens of one chat message, including its tool calls."""
    text = message.get("content") or ""
    for call in message.get("tool_calls") or []:
        text += call["function"]["name"] + call["function"]["arguments"]
    return len(_encoding().encode(text, disallowed_special=())) + 8


def _replayable(arguments: str) -> str:
    """Tool-call arguments as they go back into the history: unchanged if valid JSON, else an empty object.

    The model still sees what went wrong, in the tool result. Some endpoints reject a history that
    contains malformed arguments, which would end the task on the model's next turn.
    """
    try:
        return arguments if isinstance(json.loads(arguments or "{}"), dict) else "{}"
    except ValueError:
        return "{}"


class FatalLLMError(RuntimeError):
    """The model endpoint refuses us (expired or missing credentials): stop the whole run."""


def doc_id(url: str) -> str:
    return url.rstrip("/").rsplit("/", 1)[-1]


class Agent:
    def __init__(
        self,
        llm: OpenAI,
        corpus: CorpusClient,
        *,
        model: str,
        max_turns: int = 200,
        max_completion_tokens: int = 4000,
        open_max_chars: int = 20000,
        max_context_tokens: int = 128_000,
        reasoning_effort: str = "none",
    ) -> None:
        self.llm, self.corpus, self.model = llm, corpus, model
        self.max_turns = max_turns
        self.max_completion_tokens = max_completion_tokens
        self.open_max_chars = open_max_chars
        self.max_context_tokens = max_context_tokens
        self.reasoning_effort = reasoning_effort
        # Room kept free inside the limit: the reply, the tool definitions and counting error.
        self.window_tokens = max_context_tokens - max_completion_tokens - 3000

    # -- tools ---------------------------------------------------------------

    def _run_tool(self, name: str, raw_arguments: str) -> tuple[str, dict]:
        """Execute one tool call. Returns (text for the model, structured record for the log)."""
        # gpt-oss sometimes leaves its channel marker on the tool name ("search<|channel|>json"): read through it.
        base = name.split("<|")[0].strip()
        for suffix in ("json", "commentary"):
            if base.endswith(suffix) and base[: -len(suffix)] in ("search", "open", "find"):
                base = base[: -len(suffix)]
        record: dict = {"tool": base if base in ("search", "open", "find") else name, "arguments_raw": raw_arguments}
        if record["tool"] != name:
            record["tool_name_raw"] = name
        name = record["tool"]
        try:
            args = json.loads(raw_arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
            record["arguments"] = args
            if name == "search":
                topn = max(1, min(int(args.get("topn") or 5), 10))
                hits = self.corpus.search(str(args["query"]), topn)
                record["query"] = str(args["query"])
                record["results"] = [{"doc_id": h.id or doc_id(h.url), "url": h.url, "title": h.title, "score": h.score}
                                     for h in hits]
                return CorpusClient.format_hits(hits), record
            if name == "open":
                doc = self.corpus.open(str(args["url"]), max_chars=self.open_max_chars)
                record.update(doc_id=doc.id or doc_id(doc.url), url=doc.url, total_chars=doc.total_chars,
                              truncated=doc.truncated)
                tail = ""
                if doc.truncated:
                    tail = (f"\n\n[Document cut off: showing {self.open_max_chars:,} of {doc.total_chars:,} characters. "
                            "Use find to locate text further down.]")
                return f"{doc.title}\n{doc.url}\n\n{doc.content}{tail}", record
            if name == "find":
                found = self.corpus.find(str(args["url"]), str(args["txt"]), context_chars=300, max_occurrences=5)
                record.update(doc_id=doc_id(found.url), url=found.url, txt=str(args["txt"]),
                              total_occurrences=found.total_occurrences)
                return CorpusClient.format_find(found), record
            record["error"] = f"unknown tool {name!r}"
            return f"error: unknown tool {name!r}; available: search, open, find", record
        except KeyError as exc:
            record["error"] = f"missing argument {exc.args[0]!r}"
        except (ApiError, ValueError, TypeError) as exc:
            record["error"] = str(exc)
        return f"error: {record['error']}", record

    # -- model ---------------------------------------------------------------

    def _complete(self, messages: list[dict], *, with_tools: bool):
        kwargs: dict = {"model": self.model, "messages": messages,
                        "max_completion_tokens": self.max_completion_tokens, "reasoning_effort": self.reasoning_effort}
        if with_tools:
            kwargs["tools"] = TOOLS
        delay = 2.0
        for attempt in range(6):
            try:
                return self.llm.chat.completions.create(**kwargs)
            except (AuthenticationError, PermissionDeniedError) as exc:
                raise FatalLLMError(str(exc)) from exc
            except (RateLimitError, APIConnectionError) as exc:
                last = exc
            except APIStatusError as exc:
                if exc.status_code < 500:
                    raise
                last = exc
            time.sleep(delay)
            delay = min(delay * 2, 60)
        raise last

    def _window(self, head: list[dict], groups: list[list[dict]], tail: list[dict]) -> tuple[list[dict], int, int]:
        """The messages to send: head (system, question), then the latest turns that fit, then tail.

        A turn (the assistant message and the results of its tool calls) is kept or dropped as a
        whole. Returns (messages, number of dropped turns, estimated tokens).
        """
        used = sum(m["_tokens"] for m in head) + sum(m["_tokens"] for m in tail)
        kept: list[list[dict]] = []
        for group in reversed(groups):
            size = sum(m["_tokens"] for m in group)
            if kept and used + size > self.window_tokens:
                break
            kept.append(group)
            used += size
        kept.reverse()
        dropped = len(groups) - len(kept)
        note = [{"role": "user", "content": OMITTED_NOTE.format(n=dropped)}] if dropped else []
        wire = [*head, *note, *[m for g in kept for m in g], *tail]
        return [{k: v for k, v in m.items() if not k.startswith("_")} for m in wire], dropped, used

    # -- loop ----------------------------------------------------------------

    def run(self, question: str) -> dict:
        def msg(role: str, content: str, **extra) -> dict:
            m = {"role": role, "content": content, **extra}
            m["_tokens"] = count_tokens(m)
            return m

        head = [msg("system", SYSTEM_PROMPT), msg("user", question)]
        groups: list[list[dict]] = []  # one entry per past turn: assistant message + its tool results
        trajectory: dict = {"question": question, "model": self.model, "max_turns": self.max_turns,
                            "max_context_tokens": self.max_context_tokens, "turns": [],
                            "final_answer": None, "stop_reason": None, "max_dropped_turns": 0,
                            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
                                      "cache_write_tokens": 0}}
        started = time.time()
        empty_replies = 0
        for turn in range(1, self.max_turns + 1):
            last_turn = turn == self.max_turns
            tail = [msg("user", FINAL_NUDGE)] if last_turn else []
            wire, dropped, estimated = self._window(head, groups, tail)
            trajectory["max_dropped_turns"] = max(trajectory["max_dropped_turns"], dropped)
            t0 = time.time()
            try:
                response = self._complete(wire, with_tools=not last_turn)
            except FatalLLMError:
                raise
            except Exception as exc:  # noqa: BLE001 - recorded, the task ends here
                trajectory["stop_reason"] = "error"
                trajectory["error"] = f"{type(exc).__name__}: {exc}"[:500]
                break
            choice = response.choices[0]
            message = choice.message
            usage = response.usage
            details = getattr(usage, "prompt_tokens_details", None)
            cached = int(getattr(details, "cached_tokens", 0) or 0)
            trajectory["usage"]["prompt_tokens"] += usage.prompt_tokens
            trajectory["usage"]["completion_tokens"] += usage.completion_tokens
            trajectory["usage"]["cached_tokens"] += cached
            trajectory["usage"]["cache_write_tokens"] += int(getattr(details, "cache_write_tokens", 0) or 0)
            calls = message.tool_calls or []
            # Some models repeat their tool-call markup in the text; keep only the prose before it.
            raw = message.content or ""
            # Open-weight reasoning models return their reasoning inline; it is logged but not kept in the history.
            reasoning = " ".join(re.findall(r"<reasoning>(.*?)</reasoning>", raw, flags=re.S)).strip()
            raw = re.sub(r"<reasoning>.*?</reasoning>", "", raw, flags=re.S).strip() if reasoning else raw
            if "</think>" in raw:  # reasoning that ends with a closing tag only
                reasoning = (reasoning + " " + raw.rsplit("</think>", 1)[0]).strip()
                raw = raw.rsplit("</think>", 1)[1].strip()
            content = raw.split("<｜DSML｜")[0].strip() if calls else raw
            record: dict = {"turn": turn, "content": content, "finish_reason": choice.finish_reason,
                            "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                            "window_dropped_turns": dropped, "llm_seconds": round(time.time() - t0, 2),
                            "tool_calls": []}
            if reasoning:
                record["reasoning"] = reasoning
            trajectory["turns"].append(record)

            if not calls and not content.strip() and not last_turn and empty_replies < MAX_EMPTY_REPLIES:
                # An empty reply is neither a tool call nor an answer: ask once more instead of ending the task.
                empty_replies += 1
                record["empty_reply"] = True
                groups.append([msg("user", EMPTY_NUDGE)])
                continue
            if calls:
                empty_replies = 0
            if not calls:
                trajectory["final_answer"] = content
                trajectory["stop_reason"] = "max_turns" if last_turn else "answered"
                break
            group = [msg("assistant", content, tool_calls=[
                {"id": c.id, "type": "function", "function": {"name": c.function.name,
                                                              "arguments": _replayable(c.function.arguments)}}
                for c in calls])]
            for call in calls:
                output, tool_record = self._run_tool(call.function.name, call.function.arguments)
                tool_record["output"] = output
                record["tool_calls"].append(tool_record)
                group.append(msg("tool", output, tool_call_id=call.id))
            groups.append(group)
        else:
            trajectory["stop_reason"] = trajectory["stop_reason"] or "max_turns"
        trajectory["num_turns"] = len(trajectory["turns"])
        trajectory["seconds"] = round(time.time() - started, 1)
        return trajectory
