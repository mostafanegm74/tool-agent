"""Tools the agent can call.

Each tool has a JSON schema (sent to the model) and a Python function. Inputs are
validated before the function runs, and every failure is returned to the model as an
error message instead of crashing the agent.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import os
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any


def _data_dir() -> Path:
    """TOOLAGENT_DATA_DIR, else the repo's data/ (editable install), else ./data (Docker)."""
    if env := os.getenv("TOOLAGENT_DATA_DIR"):
        return Path(env)
    repo = Path(__file__).resolve().parents[2] / "data"
    return repo if repo.is_dir() else Path.cwd() / "data"


DATA_DIR = _data_dir()


class ToolError(Exception):
    """A problem the model can fix (bad input, unknown id, ...)."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[..., Any]

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}

    def run(self, args: dict[str, Any]) -> Any:
        validate_args(self.input_schema, args)
        return self.fn(**args)


_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}


def validate_args(schema: dict[str, Any], args: Any) -> None:
    """Small JSON-schema subset: object, required, property types, no extra keys."""
    if not isinstance(args, dict):
        raise ToolError("arguments must be a JSON object")
    props = schema.get("properties", {})
    missing = [k for k in schema.get("required", []) if k not in args]
    if missing:
        raise ToolError(f"missing required argument(s): {', '.join(missing)}")
    extra = [k for k in args if k not in props]
    if extra:
        raise ToolError(f"unknown argument(s): {', '.join(extra)}")
    for key, value in args.items():
        expected = _TYPES[props[key]["type"]]
        if isinstance(value, bool) and props[key]["type"] in ("integer", "number"):
            raise ToolError(f"argument '{key}' must be a {props[key]['type']}")
        if not isinstance(value, expected):
            raise ToolError(f"argument '{key}' must be a {props[key]['type']}")


# --- calculator -------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "sqrt": math.sqrt}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ToolError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    raise ToolError("only numbers, + - * / // % **, parentheses and round/abs/min/max/sqrt are allowed")


_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


def calculator(expression: str) -> dict[str, Any]:
    if len(expression) > 200:
        raise ToolError("expression too long")
    try:
        tree = ast.parse(_THOUSANDS.sub("", expression), mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"not a valid expression: {expression!r}") from exc
    try:
        value = _eval_node(tree.body)
    except ZeroDivisionError as exc:
        raise ToolError("division by zero") from exc
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    elif isinstance(value, float):
        value = round(value, 6)
    return {"expression": expression, "result": value}


# --- dates -------------------------------------------------------------------


def _parse_date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ToolError(f"dates must be YYYY-MM-DD, got {text!r}") from exc


def days_between(start: str, end: str) -> dict[str, Any]:
    d1, d2 = _parse_date(start), _parse_date(end)
    return {"start": start, "end": end, "days": (d2 - d1).days}


# --- orders (a stand-in for a database or an internal API) -------------------


def _load_orders() -> dict[str, dict[str, Any]]:
    return json.loads((DATA_DIR / "orders.json").read_text(encoding="utf-8"))


ORDER_ID = re.compile(r"^ORD-\d{4}$")


def get_order(order_id: str) -> dict[str, Any]:
    order_id = order_id.strip().upper()
    if not ORDER_ID.match(order_id):
        raise ToolError("order ids look like ORD-1234")
    orders = _load_orders()
    if order_id not in orders:
        raise ToolError(f"no order with id {order_id}")
    return {"order_id": order_id, **orders[order_id]}


# --- document search ---------------------------------------------------------

_TOKEN = re.compile(r"[\w؀-ۿ]+")
_STOP = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "of",
    "to",
    "in",
    "on",
    "for",
    "and",
    "or",
    "do",
    "does",
    "can",
    "i",
    "you",
    "what",
    "how",
    "my",
    "your",
    "with",
    "it",
    "be",
    "if",
    "we",
    "there",
    "any",
    "much",
    "long",
    "من",
    "في",
    "على",
}


_SUFFIXES = ("ing", "ies", "ed", "es", "s", "y")


def _stem(word: str) -> str:
    """Tiny English suffix stripper so 'delivery'/'delivered' and 'returns'/'returned' match."""
    for suffix in _SUFFIXES:
        if word.isascii() and word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _tokens(text: str) -> list[str]:
    return [_stem(t) for t in (w.lower() for w in _TOKEN.findall(text)) if t not in _STOP]


@dataclass(frozen=True)
class Passage:
    doc: str
    text: str


def _load_passages() -> list[Passage]:
    passages = []
    for path in sorted((DATA_DIR / "kb").glob("*.md")):
        for block in path.read_text(encoding="utf-8").split("\n\n"):
            block = block.strip()
            if block and not block.startswith("#"):
                passages.append(Passage(path.stem, block))
    return passages


def _bm25(query: list[str], passages: list[Passage], k1: float = 1.5, b: float = 0.75) -> list[float]:
    docs = [_tokens(p.text) for p in passages]
    avg_len = sum(map(len, docs)) / max(len(docs), 1)
    df = Counter(t for d in docs for t in set(d))
    n = len(docs)
    scores = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for t in set(query):
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg_len))
        scores.append(s)
    return scores


def search_docs(query: str, top_k: int = 2) -> dict[str, Any]:
    if not 1 <= top_k <= 5:
        raise ToolError("top_k must be between 1 and 5")
    passages = _load_passages()
    scores = _bm25(_tokens(query), passages)
    ranked = sorted(zip(scores, passages, strict=True), key=lambda x: -x[0])
    hits = [{"doc": p.doc, "text": p.text, "score": round(s, 3)} for s, p in ranked[:top_k] if s > 0]
    return {"query": query, "results": hits}


# --- registry ----------------------------------------------------------------

TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            "search_docs",
            "Search the store's policy documents (shipping, returns, warranty, payment, branch hours). "
            "Returns the best matching passages with their document name.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for."},
                    "top_k": {"type": "integer", "description": "Number of passages, 1-5. Default 2."},
                },
                "required": ["query"],
            },
            search_docs,
        ),
        Tool(
            "get_order",
            "Look up one order by id (e.g. ORD-1001): status, item, total in EGP, order and delivery dates.",
            {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "Order id like ORD-1001."}},
                "required": ["order_id"],
            },
            get_order,
        ),
        Tool(
            "calculator",
            "Evaluate an arithmetic expression exactly. Use it for any math instead of computing in your head.",
            {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "For example (1250 + 60) * 0.9"}},
                "required": ["expression"],
            },
            calculator,
        ),
        Tool(
            "days_between",
            "Number of days from start to end (end minus start). Dates are YYYY-MM-DD.",
            {
                "type": "object",
                "properties": {
                    "start": {"type": "string", "description": "YYYY-MM-DD"},
                    "end": {"type": "string", "description": "YYYY-MM-DD"},
                },
                "required": ["start", "end"],
            },
            days_between,
        ),
    ]
}
