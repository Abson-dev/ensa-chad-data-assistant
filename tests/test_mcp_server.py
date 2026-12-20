"""The MCP server: the same tools as the shell, the provenance line in each result with a table, the figure check of a
draft over the session's tool results, and real data refused without the agreement and a declared client provider. In
process, on the invented tables."""
import anyio
from mcp import Client

import mcp_server
from ensa_agent import agreement, tools


def session(work):
    async def go():
        async with Client(mcp_server.build_server()) as client:
            return await work(client)

    return anyio.run(go)


def test_lists_the_shell_tools_read_only():
    listed = session(lambda c: c.list_tools()).tools
    names = {t.name for t in listed}
    assert names == {t.name for t in tools.TOOLS} - {"publish_result"} | {"check_answer"}
    for t in listed:
        assert t.input_schema["type"] == "object"
        assert t.annotations.read_only_hint and not t.annotations.destructive_hint


def test_result_carries_caveats_and_provenance():
    r = session(lambda c: c.call_tool("rank_regions", {"indicator": "rcsi_phase3", "round_id": "2025-10"}))
    text = r.content[0].text
    assert not r.is_error
    assert text.startswith("result_id:")
    assert "SYNTHETIC DEMO DATA" in text and "# Caveat:" in text
    assert "# Provenance. Tables: rank_regions(" in text


def test_bad_arguments_and_unknown_tool_are_errors_the_model_can_read():
    r = session(lambda c: c.call_tool("rank_regions", {"nope": "1"}))
    assert r.is_error and "indicator" in r.content[0].text
    r = session(lambda c: c.call_tool("publish_result", {}))
    assert r.is_error and "Unknown tool" in r.content[0].text


def test_rules_prompt():
    got = session(lambda c: c.get_prompt("ensa_rules"))
    assert "publish_result" in got.messages[0].content.text


def test_real_data_need_agreement_and_declared_provider(monkeypatch, tmp_path):
    monkeypatch.setattr(agreement, "is_synthetic", lambda data: False)
    monkeypatch.setenv(agreement.ENV, str(tmp_path / "none.json"))
    r = session(lambda c: c.call_tool("list_rounds", {}))
    assert r.is_error and "Refused" in r.content[0].text

    monkeypatch.setattr(agreement, "check_agreement", lambda: {"allowed_model_providers": ["local"]})
    monkeypatch.delenv(mcp_server.CLIENT_ENV, raising=False)
    assert mcp_server.CLIENT_ENV in mcp_server.client_refusal()
    monkeypatch.setenv(mcp_server.CLIENT_ENV, "anthropic")
    assert "does not allow the provider anthropic" in mcp_server.client_refusal()
    monkeypatch.setenv(mcp_server.CLIENT_ENV, "local")
    assert mcp_server.client_refusal() == ""


def test_check_answer_verifies_figures_from_the_session_tool_results():
    mcp_server.DATA_OUTPUTS.clear()
    mcp_server.DOC_OUTPUTS.clear()

    async def work(c):
        ranked = await c.call_tool("rank_regions", {"indicator": "rcsi_phase3", "round_id": "2025-10"})
        # A later call starts a new question in the tools; the server still has the ranking for the check.
        await c.call_tool("list_rounds", {})
        text = ranked.content[0].text
        value = text[text.index("region,value,"):].splitlines()[1].split(",")[1]
        good = await c.call_tool("check_answer", {"text": f"In Oct 2025 the highest region had {value}% of households in phase 3+.",
                                                  "question": "Which region ranks first?"})
        bad = await c.call_tool("check_answer", {"text": f"It was {value}% there and 87654.3% elsewhere.",
                                                 "question": "Was it 4321.5 or 87654.3?"})
        return value, good, bad

    value, good, bad = session(work)
    assert not good.is_error and "Verified: the figure looked for was found in the tool results" in good.content[0].text
    assert "Result: every figure checked was found" in good.content[0].text
    text = bad.content[0].text
    assert not bad.is_error and "Found only in the question, not a source" in text and "87654.3" in text
    assert "Result: fix what is listed above" in text and value not in text.split("Figures looked for")[1]


def test_check_answer_reports_an_invented_figure_and_a_wrong_direction():
    async def work(c):
        await c.call_tool("list_rounds", {})
        return await c.call_tool("check_answer", {"text": "It rose from 45.2% to 41.5%, and 12345.6 households."})

    text = session(work).content[0].text
    assert "Not found in the tool results" in text and "12345.6" in text
    assert "Direction does not match" in text and "It rose from 45.2% to 41.5%" in text


def test_check_answer_needs_a_draft_and_keeps_a_bounded_store():
    r = session(lambda c: c.call_tool("check_answer", {"text": "  "}))
    assert r.is_error
    assert mcp_server.DATA_OUTPUTS.maxlen == mcp_server.DOC_OUTPUTS.maxlen == mcp_server.RECENT == 40
    assert "check_answer" in mcp_server.INSTRUCTIONS
