"""The MCP server: the same tools as the shell, the provenance line in each result with a table, and real data refused
without the agreement and a declared client provider. In process, on the invented tables."""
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
    assert names == {t.name for t in tools.TOOLS} - {"publish_result"}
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
