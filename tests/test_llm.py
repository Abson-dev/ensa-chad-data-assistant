"""The model provider layer: settings, the OpenAI-compatible path through a mock HTTP transport (tool call round trip,
malformed tool call, timeout, errors), tool errors in the loop, and the agreement's check of the provider."""
import datetime as dt
import json

import httpx
import pytest
from scripted_model import ScriptedClient
from test_agreement import valid

from ensa_agent import agreement, llm, tools
from ensa_agent.agent import EnsaAgent

LOCAL = {"ENSA_AGENT_PROVIDER": "openai_compatible", "ENSA_AGENT_MODEL": "local-test-model",
         "ENSA_AGENT_BASE_URL": "http://localhost:8080/v1"}
ENV = ("ENSA_AGENT_PROVIDER", "ENSA_AGENT_MODEL", "ENSA_AGENT_BASE_URL", "ENSA_AGENT_API_KEY_VAR", "ENSA_AGENT_TIMEOUT")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)


def local_settings(monkeypatch, **extra):
    for k, v in {**LOCAL, **extra}.items():
        monkeypatch.setenv(k, v)
    return llm.settings()


def chat(content=None, tool_calls=None, finish="stop", prompt=100, completion=20):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}


def call(name, arguments, id="call_1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


class Server:
    """A fake Chat Completions server: replies in order and keeps the requests."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        self.headers = request.headers
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, httpx.Response) else httpx.Response(200, json=r)


def agent_on(server, cfg):
    return EnsaAgent(provider=llm.OpenAICompatibleProvider(cfg, transport=httpx.MockTransport(server)))


# ---- Settings ------------------------------------------------------------------------------------------------------

def test_default_settings_are_anthropic_as_before():
    cfg = llm.settings(default_timeout=180)
    assert (cfg.provider, cfg.model, cfg.host, cfg.api_key_var, cfg.timeout) == (
        "anthropic", "claude-opus-5-5", "api.anthropic.com", "ANTHROPIC_API_KEY", 180)


def test_settings_from_the_environment(monkeypatch):
    cfg = local_settings(monkeypatch, ENSA_AGENT_TIMEOUT="30", ENSA_AGENT_API_KEY_VAR="MY_KEY")
    assert (cfg.provider, cfg.model, cfg.host, cfg.timeout, cfg.api_key_var) == (
        "openai_compatible", "local-test-model", "localhost", 30.0, "MY_KEY")


@pytest.mark.parametrize(("env", "why"), [
    ({"ENSA_AGENT_PROVIDER": "other"}, "must be one of"),
    ({"ENSA_AGENT_PROVIDER": "openai_compatible", "ENSA_AGENT_MODEL": "m"}, "ENSA_AGENT_BASE_URL"),
    ({"ENSA_AGENT_PROVIDER": "openai_compatible", "ENSA_AGENT_BASE_URL": "http://localhost:1/v1"}, "ENSA_AGENT_MODEL"),
    ({"ENSA_AGENT_TIMEOUT": "soon"}, "number of seconds"),
])
def test_incomplete_settings_are_refused(monkeypatch, env, why):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(llm.ProviderError, match=why):
        llm.settings()


# ---- The OpenAI-compatible path ----------------------------------------------------------------------------------------

def test_a_tool_call_round_trip(monkeypatch):
    server = Server(chat(tool_calls=[call("get_indicator", '{"indicator": "fcs_poor_borderline", "rounds": "2025-10"}')],
                         finish="tool_calls"),
                    chat("Done: see the table."))
    a = agent_on(server, local_settings(monkeypatch)).ask("Poor or borderline consumption in Oct 2025?")
    assert a.text == "Done: see the table." and [c["tool"] for c in a.tool_calls] == ["get_indicator"]
    assert (a.input_tokens, a.output_tokens) == (200, 40) and a.published["row_count"] == 1
    first, second = server.requests
    assert first["model"] == "local-test-model" and first["messages"][0]["role"] == "system"
    assert {t["function"]["name"] for t in first["tools"]} == {t.name for t in tools.TOOLS}
    assert first["tools"][0]["type"] == "function" and "properties" in first["tools"][0]["function"]["parameters"]
    assistant, result = second["messages"][-2:]
    assert assistant["tool_calls"][0]["id"] == "call_1" and result["role"] == "tool" and result["tool_call_id"] == "call_1"
    assert "fcs_poor_borderline" in result["content"] and "result_id: R1" in result["content"]


def test_a_tool_call_ended_with_stop_still_runs(monkeypatch):
    server = Server(chat(tool_calls=[call("list_rounds", "{}")], finish="stop"), chat("Done."))
    a = agent_on(server, local_settings(monkeypatch)).ask("Rounds?")
    assert [c["tool"] for c in a.tool_calls] == ["list_rounds"] and len(server.requests) == 2


@pytest.mark.parametrize("arguments", ['{"indicator": ', '["a list"]'])
def test_a_malformed_tool_call_goes_back_to_the_model(monkeypatch, arguments):
    server = Server(chat(tool_calls=[call("get_indicator", arguments)], finish="tool_calls"), chat("Sorry."))
    a = agent_on(server, local_settings(monkeypatch)).ask("q")
    assert a.text == "Sorry." and not a.tool_calls  # the tool did not run
    result = server.requests[1]["messages"][-1]
    assert result["role"] == "tool" and "not a JSON object" in result["content"]


def test_an_unknown_tool_goes_back_to_the_model(monkeypatch):
    server = Server(chat(tool_calls=[call("delete_files", "{}")], finish="tool_calls"), chat("Sorry."))
    agent_on(server, local_settings(monkeypatch)).ask("q")
    assert "no tool named 'delete_files'" in server.requests[1]["messages"][-1]["content"]


def test_a_timeout_is_reported(monkeypatch):
    server = Server(httpx.ReadTimeout("slow"))
    with pytest.raises(llm.ProviderError, match="did not answer within 7 seconds"):
        agent_on(server, local_settings(monkeypatch, ENSA_AGENT_TIMEOUT="7")).ask("q")


@pytest.mark.parametrize(("reply", "why"), [
    (httpx.Response(500, text="boom"), "HTTP 500"),
    (httpx.Response(200, json={"error": "no"}), "not a Chat Completion"),
    (httpx.ConnectError("refused"), "Could not reach"),
])
def test_server_errors_are_reported(monkeypatch, reply, why):
    with pytest.raises(llm.ProviderError, match=why):
        agent_on(Server(reply), local_settings(monkeypatch)).ask("q")


def test_limits_hold_on_the_local_path(monkeypatch):
    replies = [chat(tool_calls=[call("list_rounds", "{}", f"c{i}")], finish="tool_calls") for i in range(20)]
    server = Server(*replies)
    a = agent_on(server, local_settings(monkeypatch)).ask("q")
    assert len(server.requests) == tools.LIMITS["max_tool_rounds"] and "limit for one question" in a.text


def test_length_and_content_filter_map_to_the_same_endings(monkeypatch):
    assert "cut off" in agent_on(Server(chat("Part", finish="length")), local_settings(monkeypatch)).ask("q").text
    assert agent_on(Server(chat(None, finish="content_filter")), local_settings(monkeypatch)).ask("q").refused


def test_the_api_key_is_sent_from_the_named_variable_only(monkeypatch):
    monkeypatch.setenv("MY_KEY", "test-key-123")
    server = Server(chat("ok"))
    agent_on(server, local_settings(monkeypatch, ENSA_AGENT_API_KEY_VAR="MY_KEY")).ask("q")
    assert server.headers["authorization"] == "Bearer test-key-123"
    monkeypatch.delenv("ENSA_AGENT_API_KEY_VAR")
    monkeypatch.delenv("ENSA_AGENT_API_KEY", raising=False)
    server = Server(chat("ok"))
    agent_on(server, local_settings(monkeypatch)).ask("q")
    assert "authorization" not in server.headers


# ---- The loop, on the Anthropic path ------------------------------------------------------------------------------------

def test_a_tool_error_goes_back_to_the_model_as_an_error():
    client = ScriptedClient([[("get_indicator", {})]])  # the required indicator is missing
    EnsaAgent(client=client).ask("q")
    block = client.calls[1]["messages"][-1]["content"][0]
    assert block["type"] == "tool_result" and block["is_error"] and block["tool_use_id"] == "toolu_0_0"


def test_the_anthropic_path_counts_the_cache_apart_over_every_call():
    from scripted_model import NS, text

    client = ScriptedClient([])
    use = NS(input_tokens=100, output_tokens=7, cache_read_input_tokens=900, cache_creation_input_tokens=50)
    call = NS(type="tool_use", id="toolu_x", name="list_rounds", input={})
    client.replies = [NS(content=[call], stop_reason="tool_use", usage=use), NS(content=[text("ok")], stop_reason="end_turn", usage=use)]
    a = EnsaAgent(client=client).ask("q")
    assert (a.input_tokens, a.output_tokens, a.cache_read_tokens, a.cache_creation_tokens) == (2100, 14, 1800, 100)


def test_a_paused_turn_is_sent_back_to_continue():
    from scripted_model import NS, text, usage

    client = ScriptedClient([])
    client.replies = [NS(content=[text("Working")], stop_reason="pause_turn", usage=usage()),
                      NS(content=[text("Final.")], stop_reason="end_turn", usage=usage())]
    assert EnsaAgent(client=client).ask("q").text == "Final."
    assert client.calls[1]["messages"][-1]["role"] == "assistant"


# ---- The agreement checks the provider -------------------------------------------------------------------------------

TODAY = dt.date.today()


def agreement_with(tmp_path, **change):
    a = json.loads(valid(tmp_path, signed_on=str(TODAY - dt.timedelta(days=1)),
                         expires_on=str(TODAY + dt.timedelta(days=30))).read_text(encoding="utf-8"))
    return {**a, **change}


@pytest.mark.parametrize(("env", "change", "ok"), [
    ({}, {"allowed_model_providers": ["anthropic"]}, True),
    ({}, {"allowed_model_providers": ["local"]}, False),
    ({}, {}, False),  # no list: refused
    ({"ENSA_AGENT_BASE_URL": "https://proxy.example.org"}, {"allowed_model_providers": ["anthropic"]}, False),
    ({"ENSA_AGENT_BASE_URL": "https://proxy.example.org"},
     {"allowed_model_providers": ["anthropic"], "allowed_model_hosts": ["proxy.example.org"]}, True),
    (LOCAL, {"allowed_model_providers": ["local"]}, True),
    (LOCAL, {"allowed_model_providers": ["anthropic"]}, False),
    ({**LOCAL, "ENSA_AGENT_BASE_URL": "http://gpu.example.org:8000/v1"}, {"allowed_model_providers": ["local"]}, False),
    ({**LOCAL, "ENSA_AGENT_BASE_URL": "http://gpu.example.org:8000/v1"},
     {"allowed_model_providers": ["local"], "allowed_model_hosts": ["gpu.example.org"]}, True),
])
def test_the_agreement_must_allow_the_provider(tmp_path, monkeypatch, env, change, ok):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    a = agreement_with(tmp_path, **change)
    if ok:
        agreement.check_provider(a)
    else:
        with pytest.raises(agreement.AgreementError, match="model provider"):
            agreement.check_provider(a)


def test_real_tables_refuse_the_agent_when_the_provider_is_not_allowed(tmp_path, monkeypatch):
    path = tmp_path / "agreement.local.json"
    path.write_text(json.dumps(agreement_with(tmp_path, allowed_model_providers=["local"])), encoding="utf-8")
    monkeypatch.setenv(agreement.ENV, str(path))
    data = tmp_path / "data"
    data.mkdir()
    (data / "build_info.json").write_text(json.dumps({"synthetic": False}), encoding="utf-8")
    agreement.require(data)  # the tables alone are covered
    with pytest.raises(agreement.AgreementError, match="anthropic is not in"):
        agreement.require_for_model(data)
    for k, v in LOCAL.items():
        monkeypatch.setenv(k, v)
    agreement.require_for_model(data)
    monkeypatch.setattr(tools, "DATA", data)
    remote = llm.Settings("openai_compatible", "m", "http://10.0.0.5/v1", "K", 5, "high")
    with pytest.raises(agreement.AgreementError, match="neither this computer"):
        EnsaAgent(provider=llm.OpenAICompatibleProvider(remote))


def test_the_web_app_refuses_to_start_with_a_provider_the_agreement_does_not_allow(tmp_path, monkeypatch):
    import app as webapp
    from webutil import store

    path = tmp_path / "agreement.local.json"
    path.write_text(json.dumps(agreement_with(tmp_path, allowed_model_providers=["local"])), encoding="utf-8")
    monkeypatch.setenv(agreement.ENV, str(path))
    data = tmp_path / "data"
    data.mkdir()
    (data / "build_info.json").write_text(json.dumps({"synthetic": False}), encoding="utf-8")
    monkeypatch.setattr(tools, "DATA", data)
    accounts = store(tmp_path / "state")
    with pytest.raises(SystemExit, match="anthropic is not in"):
        webapp.check_startup(accounts)
    for k, v in LOCAL.items():
        monkeypatch.setenv(k, v)
    webapp.check_startup(accounts)
