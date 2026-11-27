from types import SimpleNamespace

from heracles_agents.pipelines.cypher_execution import summarize_last_cypher_tool_call


def test_execution_summary_uses_last_cypher_call_across_contexts():
    result = summarize_last_cypher_tool_call([
        SimpleNamespace(tool_executions=[{
            "tool_name": "run_cypher_query",
            "tool_args": {"cypher_string": "bad"},
            "output": "syntax error",
            "executable": False,
        }]),
        SimpleNamespace(tool_executions=[
            {
                "tool_name": "run_cypher_query",
                "tool_args": {"cypher_string": "MATCH (n) RETURN n"},
                "output": "[{'n': 'O1'}]",
                "executable": True,
            },
            {"tool_name": "submit_answer", "output": "O2"},
        ]),
    ])

    assert result == {
        "tool_executable": True,
        "generated_cypher": "MATCH (n) RETURN n",
        "cypher_tool_output": "[{'n': 'O1'}]",
    }


def test_execution_summary_preserves_failed_call_output():
    result = summarize_last_cypher_tool_call([
        SimpleNamespace(tool_executions=[{
            "tool_name": "run_cypher_query",
            "tool_args": {"cypher_string": "bad"},
            "output": "syntax error",
            "executable": False,
        }]),
    ])

    assert result == {
        "tool_executable": False,
        "generated_cypher": "bad",
        "cypher_tool_output": "syntax error",
    }


def test_execution_summary_without_cypher_calls_is_unknown():
    assert summarize_last_cypher_tool_call([
        SimpleNamespace(),
        SimpleNamespace(tool_executions=[{"tool_name": "submit_answer"}]),
    ]) == {
        "tool_executable": None,
        "generated_cypher": None,
        "cypher_tool_output": None,
    }


def test_read_scene_query_rejects_mutations_external_loads_and_procedures():
    import pytest

    from heracles_agents.tools.cypher_query_tool import read_scene_query

    for query in (
        "MATCH (n) SET n.name = 'new' RETURN n",
        "MATCH (n) RETURN n; MATCH (n) DETACH DELETE n",
        "CALL db.labels()",
        "LOAD CSV FROM 'file:///input.csv' AS row RETURN row",
        "MATCH (n) /* comment */ RETURN n",
    ):
        with pytest.raises(ValueError, match="single read-only"):
            read_scene_query(None, query)


def test_read_scene_query_requires_server_read_classification():
    from unittest.mock import MagicMock

    import pytest

    from heracles_agents.tools.cypher_query_tool import read_scene_query

    db = MagicMock()
    session = db.driver.session.return_value.__enter__.return_value
    tx = session.begin_transaction.return_value.__enter__.return_value
    query = "MATCH (n) RETURN 'SET' AS word LIMIT 1"
    explanation = tx.run.return_value.consume.return_value
    explanation.query_type = "w"
    with pytest.raises(ValueError, match="did not classify"):
        read_scene_query(db, query)
    tx.run.assert_called_once_with(f"EXPLAIN {query}")

    explanation.query_type = "r"
    tx.run.return_value.fetch.return_value = [{"word": "SET"}]
    assert read_scene_query(db, query) == [{"word": "SET"}]
    tx.rollback.assert_called_once_with()
