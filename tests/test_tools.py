import pytest

from toolagent.tools import TOOLS, ToolError, calculator, days_between, get_order, search_docs, validate_args


def test_calculator_basic_and_formatting():
    assert calculator("(1250 + 60) * 0.9")["result"] == 1179
    assert calculator("28500 / 12")["result"] == 2375
    assert calculator("10 / 3")["result"] == 3.333333
    assert calculator("1,250 + 50")["result"] == 1300
    assert calculator("round(sqrt(2), 2)")["result"] == 1.41
    assert calculator("max(1, 2)")["result"] == 2


@pytest.mark.parametrize(
    "expr",
    ["__import__('os').system('ls')", "open('x')", "a + 1", "[1, 2]", "2 ** 1000", "1 / 0", "True + 1", "x" * 300],
)
def test_calculator_rejects_unsafe_or_bad_input(expr):
    with pytest.raises(ToolError):
        calculator(expr)


def test_days_between():
    assert days_between("2026-11-22", "2026-12-08")["days"] == 16
    assert days_between("2026-12-08", "2026-11-22")["days"] == -16
    with pytest.raises(ToolError):
        days_between("08/12/2026", "2026-12-08")


def test_get_order_normalises_and_validates():
    assert get_order("ord-1002")["status"] == "shipped"
    with pytest.raises(ToolError, match="ORD-1234"):
        get_order("1002")
    with pytest.raises(ToolError, match="no order"):
        get_order("ORD-9999")


def test_search_finds_the_right_policy():
    assert search_docs("return window for a product")["results"][0]["doc"] == "returns"
    assert search_docs("warranty on laptops")["results"][0]["doc"] == "warranty"
    assert search_docs("how long does delivery take to Alexandria")["results"][0]["doc"] == "shipping"
    assert search_docs("مواعيد الفروع يوم الجمعة")["results"][0]["doc"] == "ar_store_hours"


def test_search_returns_nothing_for_unrelated_query():
    assert search_docs("quantum spaceship")["results"] == []


def test_search_top_k_bounds():
    with pytest.raises(ToolError):
        search_docs("returns", top_k=9)


def test_validate_args():
    schema = TOOLS["get_order"].input_schema
    validate_args(schema, {"order_id": "ORD-1001"})
    for bad in [{}, {"order_id": 5}, {"order_id": "ORD-1001", "x": 1}, "ORD-1001"]:
        with pytest.raises(ToolError):
            validate_args(schema, bad)
    with pytest.raises(ToolError):
        validate_args(TOOLS["search_docs"].input_schema, {"query": "x", "top_k": True})


def test_every_tool_spec_is_well_formed():
    for tool in TOOLS.values():
        spec = tool.spec()
        assert spec["input_schema"]["type"] == "object"
        assert set(spec["input_schema"]["required"]) <= set(spec["input_schema"]["properties"])
        assert len(spec["description"]) > 20


def test_data_dir_env_override(monkeypatch, tmp_path):
    import toolagent.tools as t

    monkeypatch.setenv("TOOLAGENT_DATA_DIR", str(tmp_path))
    assert t._data_dir() == tmp_path
