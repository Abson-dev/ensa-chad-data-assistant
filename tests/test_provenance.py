"""Where an answer and a published table come from: the tables used, the rounds, the version of the data and of the
assistant. Names, dates, hashes and versions only."""
import json
import re
import shutil
import tomllib

import pytest
from scripted_model import ScriptedClient
from webutil import chat_client as client
from webutil import sse

import ask
from ensa_agent import provenance, tools
from ensa_agent.agent import EnsaAgent

INDICATOR = ("get_indicator", {"indicator": "fcs_poor_borderline", "rounds": "2023-10,2025-10"})


def _leaves(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _leaves(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _leaves(v)
    else:
        yield obj


def test_the_provenance_names_tables_rounds_and_versions():
    tools.get_indicator.call(INDICATOR[1])
    tools.compare_rounds.call({"indicator": "rcsi_phase3", "round_a": "Oct 2023", "round_b": "2025-10"})
    p = tools.provenance()
    assert [t["tool"] for t in p["tables"]] == ["get_indicator", "compare_rounds"]
    assert p["tables"][0]["args"]["indicator"] == "fcs_poor_borderline"
    assert p["tables"][1]["rounds"] == ["Oct 2023", "Oct 2025"]  # from the arguments: the table has no round column
    assert p["rounds"] == ["Oct 2023", "Oct 2025"]
    d = p["data"]
    assert set(d) == {"mode", "built_at", "pipeline_run", "stata_checked_at", "fingerprint"}
    assert d["mode"] == ("demo" if tools._is_demo() else "real") and re.fullmatch(r"[0-9a-f]{12}", d["fingerprint"])
    version = tomllib.loads((tools.AGENT_DIR / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert p["assistant"]["version"] == version and p["assistant"]["commit"]
    # Names, dates, hashes and versions: no number of the data.
    assert all(v is None or isinstance(v, str) for v in _leaves(p))
    assert tools.provenance("R1")["tables"] == p["tables"][:1]


def test_the_rounds_of_a_table_follow_the_survey_order():
    rows = tools.rank_regions.call({"indicator": "fcs_poor_borderline", "round_id": "Oct 2025"})
    assert tools.provenance(rows.split()[1])["rounds"] == ["Oct 2025"]
    tools.begin_question()
    tools.get_indicator.call({"indicator": "fcs_poor_borderline"})
    labels = tools._table("rounds.csv")["round"].tolist()
    assert tools.provenance()["rounds"] == labels
    assert provenance.span(labels) == f"{labels[0]} to {labels[-1]} ({len(labels)} rounds)"
    assert provenance.span(labels[:2]) == ", ".join(labels[:2])


def test_the_fingerprint_changes_with_any_table(tmp_path):
    folder = tmp_path / "data"
    shutil.copytree(tools.DATA, folder)
    first = provenance.data(folder)
    (folder / "rounds.csv").write_text((folder / "rounds.csv").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    provenance.data.cache_clear()
    second = provenance.data(folder)
    assert first["fingerprint"] != second["fingerprint"] and first["built_at"] == second["built_at"]
    (folder / "build_info.json").unlink()
    provenance.data.cache_clear()
    assert provenance.data(folder)["mode"] == "unknown"
    provenance.data.cache_clear()


@pytest.mark.parametrize("layout, expected", [
    ("branch", "abcdef1"), ("detached", "1234567"), ("packed", "fedcba9"), ("worktree", "abcdef1"), ("none", "unknown"),
])
def test_the_commit_is_read_from_the_git_folder(tmp_path, layout, expected):
    git = tmp_path / ".git"
    if layout != "none":
        (git / "refs" / "heads").mkdir(parents=True)
        (git / "HEAD").write_text("ref: refs/heads/main\n")
    if layout in ("branch", "worktree"):
        (git / "refs" / "heads" / "main").write_text("abcdef1234567890\n")
    elif layout == "detached":
        (git / "HEAD").write_text("1234567890abcdef\n")
    elif layout == "packed":
        (git / "packed-refs").write_text("# pack-refs with: peeled\nfedcba9876543210 refs/heads/main\n")
    if layout == "worktree":  # a worktree: .git is a file naming its folder, whose commondir holds the refs
        wt = git / "worktrees" / "wt"
        wt.mkdir(parents=True)
        (wt / "HEAD").write_text("ref: refs/heads/main\n")
        (wt / "commondir").write_text("../..\n")
        link = tmp_path / "checkout" / ".git"
        link.parent.mkdir()
        link.write_text(f"gitdir: {wt}\n")
        git = link
    assert provenance.commit(git) == expected


def test_the_answer_and_its_published_table_carry_their_provenance_and_caveats():
    agent = EnsaAgent(client=ScriptedClient([[INDICATOR], [("publish_result", {"result_id": "R1", "chart": "line", "x": "round",
                                                                               "y": "value", "series": "season"})]]))
    a = agent.ask("Trend?")
    assert a.provenance["tables"][0]["tool"] == "get_indicator" and a.provenance["rounds"] == ["Oct 2023", "Oct 2025"]
    pub = a.published
    assert pub["provenance"]["tables"][0]["result_id"] == "R1" and pub["provenance"]["data"] == a.provenance["data"]
    assert pub["caveats"] == tools.RESULTS["R1"]["caveats"] and any("Point estimates" in c for c in pub["caveats"])
    assert tools.PUBLISHED[0].get("provenance") is None  # added to the answer's copy only


def test_a_table_shown_without_publishing_also_carries_them():
    a = EnsaAgent(client=ScriptedClient([[INDICATOR]], "See the table.")).ask("q")
    assert a.published["provenance"]["tables"][0]["tool"] == "get_indicator" and a.published["caveats"]


def test_no_table_no_provenance():
    assert EnsaAgent(client=ScriptedClient([], "I cannot answer that.")).ask("q").provenance == {}


@pytest.mark.parametrize("note, title, published", [
    ("Hollow points: unweighted rounds.", "", True),
    ("", "Poor or borderline consumption rose to 987.6% in 2025", False),   # a figure the tools did not return
    ("Down from 99.9 points.", "", False),
])
def test_the_title_and_note_of_a_publication_are_checked(note, title, published):
    tools.get_indicator.call(INDICATOR[1])
    out = tools.publish_result.call({"result_id": "R1", "title": title, "note": note})
    assert out.startswith("Published") == published, out
    if not published:
        assert "Not published" in out and "tool results" in out and not tools.PUBLISHED


def test_a_note_with_a_figure_from_the_tools_is_published():
    rid = tools.get_indicator.call(INDICATOR[1]).split()[1]
    value = tools.RESULTS[rid]["rows"]["value"].iloc[-1]
    out = tools.publish_result.call({"result_id": rid, "note": f"{value:.1f}% in the last round."})
    assert out.startswith("Published") and tools.PUBLISHED[0]["note"].startswith(f"{value:.1f}%")


def test_the_web_answer_and_the_command_line_show_the_provenance(capsys):
    events = sse(client(script=[[INDICATOR]], answer="See the table.").post("/api/chat/stream", json={"question": "q?"}))
    last = events[-1]
    assert last["provenance"]["tables"][0]["tool"] == "get_indicator" and last["published"]["provenance"]["data"]["fingerprint"]
    a = EnsaAgent(client=ScriptedClient([[INDICATOR]], "See the table.")).ask("q")
    ask.show(a, sources=False)
    out = capsys.readouterr().out
    assert "Provenance. Tables: get_indicator(indicator=fcs_poor_borderline" in out and "Rounds: Oct 2023, Oct 2025" in out
    assert f"fingerprint {a.provenance['data']['fingerprint']}" in out and "Assistant: " in out


def test_the_shell_tools_print_the_provenance(capsys):
    import ensa_cli

    assert ensa_cli.main(["get_indicator", "indicator=fcs_poor_borderline", "rounds=Oct 2025"]) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("# Provenance. Tables: get_indicator(") and "Rounds: Oct 2025" in last
    assert ensa_cli.main(["list_indicators"]) == 0
    assert "Provenance" not in capsys.readouterr().out  # no table kept, nothing to name


def test_the_provenance_holds_no_value_of_the_data():
    rid = tools.get_indicator.call({"indicator": "fcs_poor_borderline", "breakdown": "region", "rounds": "2025-10"}).split()[1]
    text = json.dumps(tools.provenance(rid))
    for v in tools.RESULTS[rid]["rows"]["value"].dropna():
        assert f"{v:.1f}" not in text and f"{v:.4f}" not in text
