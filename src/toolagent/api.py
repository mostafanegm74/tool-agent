"""FastAPI service: POST /ask runs the agent and returns the answer with a step trace."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .agent import Agent
from .config import build_planner, max_steps
from .tools import TOOLS

app = FastAPI(title="tool-agent", version="0.1.0")
_agent = Agent(build_planner(), max_steps=max_steps())


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "planner": _agent.planner.name, "tools": list(TOOLS)}


@app.get("/tools")
def tools() -> list[dict[str, Any]]:
    return [t.spec() for t in TOOLS.values()]


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    return _agent.run(req.question).to_dict()
