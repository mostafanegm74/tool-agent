from toolagent.evaluate import TASKS, main, summarise


def test_task_set_is_valid():
    from toolagent.tools import TOOLS

    assert len(TASKS) == 20
    assert len({t.question for t in TASKS}) == len(TASKS)
    for t in TASKS:
        assert set(t.tools) <= set(TOOLS)
        assert t.contains


def test_summary_math():
    rows = [
        {"category": "single-tool", "tools_ok": True, "answer_ok": True, "steps": 1},
        {"category": "multi-step", "tools_ok": False, "answer_ok": False, "steps": 3},
    ]
    s = summarise(rows)
    assert s["tool_selection"] == 0.5 and s["avg_tool_calls"] == 2.0
    assert s["by_category"]["multi-step"]["answer"] == 0.0


def test_offline_run_writes_report(tmp_path, monkeypatch, capsys):
    import toolagent.evaluate as ev

    monkeypatch.setattr(ev, "REPORTS", tmp_path)
    main([])
    assert (tmp_path / "eval.json").exists()
    assert "| **all** | 20 |" in capsys.readouterr().out
