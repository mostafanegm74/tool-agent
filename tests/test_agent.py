import json
from datetime import date
from types import SimpleNamespace

from toolagent.agent import Agent
from toolagent.llm import ClaudePlanner, OfflinePlanner, ToolCall, Turn
from toolagent.tools import TOOLS, Tool


class Scripted:
    """Replays fixed turns and records what the agent sent back."""

    name = "scripted"

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []

    def next_turn(self, system, messages, tools):
        self.seen.append(json.loads(json.dumps(messages)))
        return self.turns.pop(0)


def test_chains_two_tools_then_answers():
    planner = Scripted(
        [
            Turn(tool_calls=[ToolCall("a", "get_order", {"order_id": "ORD-1002"})]),
            Turn(tool_calls=[ToolCall("b", "calculator", {"expression": "28500 + 4200"})]),
            Turn(text="Together they cost 32,700 EGP."),
        ]
    )
    result = Agent(planner).run("total?")
    assert result.stop_reason == "answered"
    assert result.answer == "Together they cost 32,700 EGP."
    assert [s.tool for s in result.steps] == ["get_order", "calculator"]
    # the tool result is fed back with the matching id
    last = planner.seen[-1][-1]["content"][0]
    assert last["tool_use_id"] == "b" and json.loads(last["content"])["result"] == 32700


def test_tool_errors_go_back_to_the_model_instead_of_crashing():
    planner = Scripted(
        [
            Turn(tool_calls=[ToolCall("a", "get_order", {"order_id": "ORD-9999"})]),
            Turn(tool_calls=[ToolCall("b", "no_such_tool", {})]),
            Turn(text="I could not find that order."),
        ]
    )
    result = Agent(planner).run("status of ORD-9999")
    assert [s.ok for s in result.steps] == [False, False]
    first_result = planner.seen[1][-1]["content"][0]
    assert first_result["is_error"] is True and "no order" in first_result["content"]
    assert "unknown tool" in result.steps[1].output


def test_a_crashing_tool_is_contained():
    def boom(**_):
        raise RuntimeError("secret internal detail")

    tools = {"boom": Tool("boom", "always fails for testing", {"type": "object", "properties": {}}, boom)}
    planner = Scripted([Turn(tool_calls=[ToolCall("a", "boom", {})]), Turn(text="done")])
    result = Agent(planner, tools=tools).run("x")
    assert result.steps[0].output == "tool failed: RuntimeError"


def test_step_limit_stops_a_looping_model():
    planner = Scripted([Turn(tool_calls=[ToolCall(str(i), "calculator", {"expression": "1+1"})]) for i in range(10)])
    result = Agent(planner, max_steps=3).run("loop")
    assert result.stop_reason == "max_steps" and len(result.steps) == 3


def test_planner_failure_returns_a_safe_answer():
    class Broken:
        name = "broken"

        def next_turn(self, *_):
            raise TimeoutError("api down")

    result = Agent(Broken()).run("hi")
    assert result.stop_reason == "planner_error"
    assert "unavailable" in result.answer


def test_system_prompt_includes_today():
    planner = Scripted([Turn(text="ok")])
    captured = {}

    def spy(system, messages, tools):
        captured["system"] = system
        captured["tools"] = [t["name"] for t in tools]
        return Turn(text="ok")

    planner.next_turn = spy
    Agent(planner, today=date(2026, 12, 8)).run("hi")
    assert "2026-12-08" in captured["system"]
    assert captured["tools"] == list(TOOLS)


def test_offline_planner_end_to_end():
    agent = Agent(OfflinePlanner())
    r = agent.run("What is the status of order ORD-1002?")
    assert "shipped" in r.answer and r.steps[0].tool == "get_order"
    r = agent.run("Do you sell cars?")
    assert "couldn't find" in r.answer
    r = agent.run("What is 1250 * 2 + 60?")
    assert "2560" in r.answer


def _block(**kw):
    return SimpleNamespace(**kw)


def test_claude_planner_maps_sdk_blocks_and_sends_tools():
    calls = []

    class FakeMessages:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                content=[
                    _block(type="text", text="Let me check."),
                    _block(type="tool_use", id="tu_1", name="get_order", input={"order_id": "ORD-1001"}),
                ]
            )

    planner = ClaudePlanner("test-model", client=SimpleNamespace(messages=FakeMessages()))
    turn = planner.next_turn("sys", [{"role": "user", "content": "hi"}], [TOOLS["get_order"].spec()])
    assert turn.text == "Let me check."
    assert turn.tool_calls == [ToolCall("tu_1", "get_order", {"order_id": "ORD-1001"})]
    assert calls[0]["model"] == "test-model" and calls[0]["tools"][0]["name"] == "get_order"
    assert turn.content_blocks()[1] == {
        "type": "tool_use",
        "id": "tu_1",
        "name": "get_order",
        "input": {"order_id": "ORD-1001"},
    }
