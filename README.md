# tool-agent

[![CI](https://github.com/mostafanegm74/tool-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/mostafanegm74/tool-agent/actions/workflows/ci.yml)

A small, tested **tool-using AI agent**. A customer asks a question; the agent decides which tools to call (search the policy documents, look up an order, do exact math, count days), runs them, feeds the results back, and answers. Every answer comes with a trace of the tools it used.

It is a demo built on a fictional electronics store ("Nile Electronics"), so the tools and data are easy to swap for a real database or API.

![How it works](docs/architecture.png)

## What it shows

- **Claude tool use** (Anthropic Messages API): tool specs, `tool_use` / `tool_result` blocks, multi-step loops.
- **Safe tools**: inputs are validated against each tool's schema; the calculator evaluates a whitelist of AST nodes instead of `eval`; order ids are checked.
- **Failure handling**: tool errors, unknown tools and crashing tools go back to the model as error messages; a step limit stops loops; an API outage returns a safe answer.
- **Traceability**: every run returns the tools called, their inputs, outputs, success flag and timing.
- **Measured**: a labelled set of 20 tasks scores tool selection and answer correctness.
- **Runs without a key**: a transparent rule-based planner is used when `ANTHROPIC_API_KEY` is not set, so tests and CI need no secrets.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,llm]"
pytest -q                                   # 31 tests
uvicorn toolagent.api:app --reload          # http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Where is my order ORD-1002, and what is 28500 / 12?"}'
```

```json
{
  "answer": "Order ORD-1002 (Laptop 14-inch, 28,500 EGP) is shipped. 28500 / 12 = 2375.",
  "steps": [
    {"tool": "get_order", "input": {"order_id": "ORD-1002"}, "output": {"status": "shipped", "...": "..."}, "ok": true, "ms": 0.17},
    {"tool": "calculator", "input": {"expression": "28500 / 12"}, "output": {"result": 2375}, "ok": true, "ms": 0.05}
  ],
  "stop_reason": "answered",
  "planner": "offline-rules"
}
```

To use Claude as the planner, copy `.env.example` to `.env`, set `ANTHROPIC_API_KEY`, and restart. `GET /health` shows which planner is active.

## Tools

| Tool | What it does |
|---|---|
| `search_docs` | BM25 search over the policy documents (English and Arabic), returns passages with their source |
| `get_order` | Looks up an order by id (stand-in for a database or internal API) |
| `calculator` | Exact arithmetic with a safe AST evaluator |
| `days_between` | Days between two dates |

Adding a tool means writing a function and a JSON schema in `src/toolagent/tools.py`.

## Evaluation

`python -m toolagent.evaluate` runs 20 labelled tasks (today's date is fixed so results are reproducible). A task passes tool selection if every expected tool was called, and passes the answer check if the answer contains every expected fact.

Offline rule-based planner (this runs in CI):

| Category | Tasks | Tool selection | Answer correct |
|---|---|---|---|
| single-tool | 13 | 1.00 | 1.00 |
| multi-tool | 2 | 0.50 | 0.50 |
| multi-step | 3 | 0.00 | 0.00 |
| no-answer | 1 | 1.00 | 1.00 |
| error | 1 | 1.00 | 1.00 |
| **all** | 20 | 0.80 | 0.80 |

The rule-based planner does one round of tool calls, so it **cannot chain steps** (for example: look up two orders, then add their totals). That is the job of the model. To measure Claude on the same tasks:

```bash
python -m toolagent.evaluate --planner claude   # writes reports/eval_claude.json
```

Honest notes:
- **The Claude numbers have not been measured yet**; they need an API key. The table above only measures the offline planner and the harness.
- The tasks, documents and orders are written by me and are fictional, so the scores show the method, not production accuracy.
- The answer check is substring matching, which can miss correct answers phrased differently.

## Project layout

```
src/toolagent/
  tools.py      tools, schemas, input validation, BM25 search, safe calculator
  llm.py        ClaudePlanner (tool use) and OfflinePlanner (rules)
  agent.py      the loop: step limit, error handling, trace
  api.py        FastAPI: /ask, /tools, /health
  evaluate.py   20 labelled tasks and the scoring
data/           policy documents (kb/) and orders.json
tests/          31 tests (tools, agent loop with scripted planners, Claude adapter with a fake client, API)
```

## Docker

```bash
docker build -t tool-agent .
docker run -p 8000:8000 --env-file .env tool-agent
```

## Next steps

- Measure Claude on the task set and add the results here.
- Add a write action (e.g. open a return request) behind a confirmation step.
- Stream answers and log traces to a file or database.

## License

MIT
