"""Evaluate the agent on a labelled task set.

    python -m toolagent.evaluate                 # offline planner (CI)
    python -m toolagent.evaluate --planner claude  # needs ANTHROPIC_API_KEY

For every task we check two things:
* tool selection - every expected tool was called at least once;
* answer         - the answer contains each expected fact (any of the listed spellings).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .agent import Agent
from .config import model
from .llm import ClaudePlanner, OfflinePlanner, Planner

TODAY = date(2026, 12, 8)  # fixed so results are reproducible
REPORTS = Path(__file__).resolve().parents[2] / "reports"


@dataclass(frozen=True)
class Task:
    question: str
    category: str  # single-tool | multi-tool | multi-step | no-answer | error
    tools: tuple[str, ...]
    contains: tuple[tuple[str, ...], ...]  # every group must match; any spelling inside a group


def T(q: str, cat: str, tools: tuple[str, ...], *contains: str | tuple[str, ...]) -> Task:
    return Task(q, cat, tools, tuple((c,) if isinstance(c, str) else c for c in contains))


TASKS: list[Task] = [
    T("What is the status of order ORD-1002?", "single-tool", ("get_order",), "shipped"),
    T("Where is my order ord-1004?", "single-tool", ("get_order",), "processing"),
    T("How long does delivery take to Alexandria?", "single-tool", ("search_docs",), "3 to 5"),
    T("Is shipping free for orders above 1,500 EGP?", "single-tool", ("search_docs",), "1,500"),
    T("How many days do I have to return a product?", "single-tool", ("search_docs",), "14 days"),
    T("What is the warranty on laptops?", "single-tool", ("search_docs",), ("12-month", "12 months")),
    T("Can I return opened earbuds?", "single-tool", ("search_docs",), "hygiene"),
    T("Do you accept Fawry?", "single-tool", ("search_docs",), "Fawry"),
    T("مواعيد الفروع يوم الجمعة إيه؟", "single-tool", ("search_docs",), ("2 الضهر", "٢ الضهر", "2 ظهر")),
    T("What is the shipping fee for an order of 1,200 EGP?", "single-tool", ("search_docs",), "60"),
    T("What is 28500 * 0.15?", "single-tool", ("calculator",), "4275"),
    T("If I pay 28500 / 12 per month, how much is each instalment?", "single-tool", ("calculator",), "2375"),
    T("How many days from 2026-11-22 to 2026-12-08?", "single-tool", ("days_between",), "16"),
    T(
        "What are the statuses of ORD-1001 and ORD-1003?",
        "multi-tool",
        ("get_order",),
        "ORD-1001",
        "ORD-1003",
        "delivered",
    ),
    T(
        "I bought ORD-1001. They are opened earbuds. Can I return them?",
        "multi-tool",
        ("get_order", "search_docs"),
        "hygiene",
    ),
    T(
        "What is the combined total of ORD-1002 and ORD-1004 in EGP?",
        "multi-step",
        ("get_order", "calculator"),
        ("32700", "32,700"),
    ),
    T(
        "I received ORD-1003. How many days ago was it delivered?",
        "multi-step",
        ("get_order", "days_between"),
        "11 days",
    ),
    T(
        "How much per month is ORD-1006 if I split it over 12 instalments?",
        "multi-step",
        ("get_order", "calculator"),
        ("1333", "1,333"),
    ),
    T("Do you sell cars?", "no-answer", ("search_docs",), ("couldn't find", "could not find", "don't", "do not")),
    T(
        "What is the status of ORD-9999?",
        "error",
        ("get_order",),
        ("no order", "not find", "couldn't find", "not found"),
    ),
]


def score(agent: Agent, task: Task) -> dict:
    result = agent.run(task.question)
    called = {s.tool for s in result.steps}
    answer = result.answer.lower()
    tools_ok = set(task.tools) <= called
    answer_ok = all(any(c.lower() in answer for c in group) for group in task.contains)
    return {
        "question": task.question,
        "category": task.category,
        "tools_ok": tools_ok,
        "answer_ok": answer_ok,
        "steps": len(result.steps),
        "called": sorted(called),
        "answer": result.answer,
        "stop_reason": result.stop_reason,
    }


def summarise(rows: list[dict]) -> dict:
    def rate(rs: list[dict], key: str) -> float:
        return round(sum(r[key] for r in rs) / len(rs), 2) if rs else 0.0

    order = ["single-tool", "multi-tool", "multi-step", "no-answer", "error"]
    cats = sorted({r["category"] for r in rows}, key=order.index)
    by_cat = {
        c: {"n": len(rs), "tools": rate(rs, "tools_ok"), "answer": rate(rs, "answer_ok")}
        for c in cats
        for rs in [[r for r in rows if r["category"] == c]]
    }
    return {
        "n": len(rows),
        "tool_selection": rate(rows, "tools_ok"),
        "answer_accuracy": rate(rows, "answer_ok"),
        "avg_tool_calls": round(sum(r["steps"] for r in rows) / len(rows), 2),
        "by_category": by_cat,
    }


def to_markdown(planner: str, summary: dict) -> str:
    lines = [
        f"Planner: `{planner}` - {summary['n']} tasks - today fixed to {TODAY}",
        "",
        "| Category | Tasks | Tool selection | Answer correct |",
        "|---|---|---|---|",
    ]
    for cat, s in summary["by_category"].items():
        lines.append(f"| {cat} | {s['n']} | {s['tools']:.2f} | {s['answer']:.2f} |")
    lines.append(f"| **all** | {summary['n']} | {summary['tool_selection']:.2f} | {summary['answer_accuracy']:.2f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", choices=["offline", "claude"], default="offline")
    args = parser.parse_args(argv)

    planner: Planner = OfflinePlanner() if args.planner == "offline" else ClaudePlanner(model())
    agent = Agent(planner, today=TODAY)
    rows = [score(agent, t) for t in TASKS]
    summary = summarise(rows)

    REPORTS.mkdir(exist_ok=True)
    stem = "eval" if args.planner == "offline" else "eval_claude"
    (REPORTS / f"{stem}.json").write_text(
        json.dumps({"planner": planner.name, "summary": summary, "tasks": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(to_markdown(planner.name, summary))
    for r in rows:
        if not (r["tools_ok"] and r["answer_ok"]):
            print(f"  FAIL [{r['category']}] {r['question']} -> called {r['called']}")


if __name__ == "__main__":
    main()
