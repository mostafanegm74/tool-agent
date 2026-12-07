"""The agent loop: ask the planner, run the tools it asks for, feed results back, repeat."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

from .llm import Planner
from .tools import TOOLS, Tool, ToolError

SYSTEM_PROMPT = """You are the customer support assistant of Nile Electronics, an electronics store in Egypt.
Today's date is {today}.
Rules:
- Use the tools for facts: search_docs for policies, get_order for orders, calculator for any arithmetic,
  days_between for date differences. Never invent order details, prices or policies.
- If the documents do not cover the question, say you could not find it.
- Answer in the user's language, briefly, and name the policy document you used."""


@dataclass
class Step:
    tool: str
    input: dict[str, Any]
    output: Any
    ok: bool
    ms: float


@dataclass
class RunResult:
    answer: str
    steps: list[Step] = field(default_factory=list)
    stop_reason: str = "answered"  # answered | max_steps | planner_error
    planner: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Agent:
    def __init__(
        self,
        planner: Planner,
        tools: dict[str, Tool] | None = None,
        max_steps: int = 6,
        today: date | None = None,
    ) -> None:
        self.planner = planner
        self.tools = tools if tools is not None else TOOLS
        self.max_steps = max_steps
        self.today = today or date.today()

    def _run_tool(self, name: str, args: dict[str, Any]) -> tuple[Any, bool]:
        tool = self.tools.get(name)
        if tool is None:
            return f"unknown tool '{name}'. Available: {', '.join(self.tools)}", False
        try:
            return tool.run(args), True
        except ToolError as exc:
            return str(exc), False
        except Exception as exc:  # a bug in a tool must not crash the conversation
            return f"tool failed: {type(exc).__name__}", False

    def run(self, question: str) -> RunResult:
        system = SYSTEM_PROMPT.format(today=self.today.isoformat())
        specs = [t.spec() for t in self.tools.values()]
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        result = RunResult(answer="", planner=self.planner.name)

        for _ in range(self.max_steps):
            try:
                turn = self.planner.next_turn(system, messages, specs)
            except Exception as exc:
                result.answer = "Sorry, the assistant is unavailable right now."
                result.stop_reason = "planner_error"
                result.steps.append(Step("planner", {}, f"{type(exc).__name__}: {exc}"[:300], False, 0.0))
                return result

            messages.append({"role": "assistant", "content": turn.content_blocks()})
            if not turn.tool_calls:
                result.answer = turn.text.strip()
                return result

            tool_results = []
            for call in turn.tool_calls:
                start = time.perf_counter()
                output, ok = self._run_tool(call.name, call.input)
                ms = round((time.perf_counter() - start) * 1000, 2)
                result.steps.append(Step(call.name, call.input, output, ok, ms))
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": json.dumps(output, ensure_ascii=False) if ok else str(output),
                        "is_error": not ok,
                    }
                )
            messages.append({"role": "user", "content": tool_results})

        result.answer = "I couldn't finish this within the step limit. Please rephrase or contact support."
        result.stop_reason = "max_steps"
        return result
