from fastapi.testclient import TestClient

from toolagent.api import app

client = TestClient(app)


def test_health_and_tools():
    h = client.get("/health").json()
    assert h["status"] == "ok" and "calculator" in h["tools"]
    assert {t["name"] for t in client.get("/tools").json()} == set(h["tools"])


def test_ask_returns_answer_and_trace():
    body = client.post("/ask", json={"question": "What is the warranty on laptops?"}).json()
    assert "12-month" in body["answer"]
    assert body["steps"][0]["tool"] == "search_docs"
    assert body["stop_reason"] == "answered"


def test_ask_validates_input():
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 1001}).status_code == 422
