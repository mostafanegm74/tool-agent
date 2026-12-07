"""Planners: the part that decides which tool to call next.

* ClaudePlanner  - Claude with native tool use (needs ANTHROPIC_API_KEY).
* OfflinePlanner - a transparent rule-based planner, so the service, the tests and CI
  run without a key. It does one round of tool calls and then answers, so it cannot
  chain steps (for example: look up an order, then count days since delivery).

Messages use the Anthropic content-block format, so both planners plug into the same loop.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class Turn:
    """One model reply: text and/or tool calls, plus the raw blocks to keep in history."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

    def content_blocks(self) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        if self.text:
            blocks.append({"type": "text", "text": self.text})
        for c in self.tool_calls:
            blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.input})
        return blocks


class Planner(Protocol):
    name: str

    def next_turn(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn: ...


class ClaudePlanner:
    def __init__(self, model: str, client: Any = None, max_tokens: int = 1024) -> None:
        if client is None:
            import anthropic  # optional dependency

            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.name = f"claude:{model}"

    def next_turn(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn:
        response = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system, messages=messages, tools=tools
        )
        turn = Turn()
        texts = []
        for block in response.content:
            if block.type == "text":
                texts.append(block.text)
            elif block.type == "tool_use":
                turn.tool_calls.append(ToolCall(block.id, block.name, dict(block.input)))
        turn.text = "\n".join(t for t in texts if t)
        return turn


# --- offline planner ---------------------------------------------------------

_ORDER = re.compile(r"\bORD-\d{4}\b", re.IGNORECASE)
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_MATH = re.compile(r"[\d.,]+(?:\s*[-+*/%]\s*\(?\s*[\d.,]+\s*\)?)+")


class OfflinePlanner:
    name = "offline-rules"

    def next_turn(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn:
        last = messages[-1]
        if isinstance(last["content"], str):
            return self._plan(last["content"])
        return Turn(text=self._answer(messages))

    def _plan(self, question: str) -> Turn:
        calls: list[ToolCall] = []

        def add(name: str, args: dict[str, Any]) -> None:
            calls.append(ToolCall(f"call_{len(calls) + 1}", name, args))

        for order_id in dict.fromkeys(m.upper() for m in _ORDER.findall(question)):
            add("get_order", {"order_id": order_id})
        dates = _DATE.findall(question)
        if len(dates) >= 2:
            add("days_between", {"start": dates[0], "end": dates[1]})
        text_wo_dates = _DATE.sub(" ", _ORDER.sub(" ", question))
        expr = _MATH.search(text_wo_dates)
        if expr:
            add("calculator", {"expression": expr.group(0).strip()})
        if not calls:
            add("search_docs", {"query": question})
        return Turn(tool_calls=calls)

    def _answer(self, messages: list[dict[str, Any]]) -> str:
        calls = {b["id"]: b for b in messages[-2]["content"] if b["type"] == "tool_use"}
        parts = []
        for res in messages[-1]["content"]:
            call = calls[res["tool_use_id"]]
            data = json.loads(res["content"]) if not res.get("is_error") else None
            if data is None:
                parts.append(f"I couldn't complete {call['name']}: {res['content']}")
            elif call["name"] == "get_order":
                line = f"Order {data['order_id']} ({data['item']}, {data['total_egp']:,} EGP) is {data['status']}"
                line += f", delivered on {data['delivered']}." if data["delivered"] else "."
                parts.append(line)
            elif call["name"] == "calculator":
                parts.append(f"{data['expression']} = {data['result']}.")
            elif call["name"] == "days_between":
                parts.append(f"There are {data['days']} days from {data['start']} to {data['end']}.")
            elif call["name"] == "search_docs":
                if data["results"]:
                    top = data["results"][0]
                    parts.append(f"{top['text']} (source: {top['doc']})")
                else:
                    parts.append("I couldn't find this in the store documents.")
        return " ".join(parts)
