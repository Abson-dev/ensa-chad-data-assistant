"""The automatic check of the answer's figures, and the caveats each tool stores with its result, which reach the
reader whatever the model writes or publishes."""
import pytest
from scripted_model import ScriptedClient
from test_web import client, sse

import ask
from ensa_agent import grounding, tools
from ensa_agent.agent import EnsaAgent

SRC = ["result_id: R1\nround_id,round,season,group,value,n,weighted,suppressed\n"
       "2025-10,Oct 2025,Oct,Chad,41.5,3979,True,False\n2024-10,Oct 2024,Oct,Chad,5.80,1747,False,False",
       "The surveys cover 197,947 households; 1.25 billion XAF."]


# ---- The check of the figures -------------------------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    "En Oct 2025 (2025-10), 41,5 % des ménages ; 5,8 % en Oct 2024 (3 979 et 1 747 ménages).",
    "Poor or borderline: 41.5% against 5.80% in 2024; 197,947 households; 1,25 milliard de XAF.",
    "197 947 ménages, 1.25 billion XAF, 42 % en 2025.",
])
def test_figures_from_the_tools_are_found(answer):
    g = grounding.check(answer, SRC)
    assert g["ok"] and g["checked"] >= 3 and not g["unverified"] and not g["from_question"], g


def test_an_invented_or_recomputed_figure_is_reported():
    g = grounding.check("Une hausse de 35,7 points, à 41,5 %, et 42.0 % ailleurs.", SRC)
    assert g["unverified"] == ["35,7", "42.0"] and not g["ok"]


def test_the_precision_written_is_the_precision_checked():
    # 41.5 rounds to 41 or 42 but not to 41.6; 5.80 is 5.8 but not 5.85.
    assert grounding.check("41.5", SRC)["ok"] and not grounding.check("41.6", SRC)["ok"]
    assert not grounding.check("5.85", SRC)["ok"]


@pytest.mark.parametrize("answer", ["R10, v9, LCS_Saving, q09", "3 régions sur 12", "en 2023 et 2025", "le 2026-11-11",
                                    "Oct 2025 (2025-10)"])
def test_names_small_counts_years_and_dates_are_not_checked(answer):
    assert grounding.check(answer, [])["checked"] == 0


def test_a_figure_found_only_in_the_question_is_not_a_source():
    g = grounding.check("Oui, 987,6 ménages, et 41,5 %.", SRC, unchecked=["Est-ce bien 987,6 ménages ?"])
    assert g == {"checked": 2, "unverified": [], "from_question": ["987,6"], "ok": False}
    assert grounding.check("Oui, 987,6 ménages.", SRC)["unverified"] == ["987,6"]


def _value_in_2025():
    rid = tools.get_indicator.call({"indicator": "fcs_poor_borderline", "rounds": "2025-10"}).split()[1]
    value = tools.RESULTS[rid]["rows"]["value"].iloc[0]
    tools.begin_question()
    return f"{value:.1f}"


def test_the_agent_reports_the_check_with_its_answer():
    written = _value_in_2025().replace(".", ",")
    agent = EnsaAgent(client=ScriptedClient([[("get_indicator", {"indicator": "fcs_poor_borderline", "rounds": "2025-10"})]],
                                            f"{written} % des ménages, contre 987,6 % ailleurs."))
    a = agent.ask("Consommation pauvre ou limite ?")
    assert a.grounding == {"checked": 2, "unverified": ["987,6"], "from_question": [], "ok": False}


def test_the_question_does_not_vouch_for_a_figure():
    agent = EnsaAgent(client=ScriptedClient([[("list_rounds", {})]], "Oui, 63.7% des ménages."))
    g = agent.ask("Is it true that 63.7% of households are poor?").grounding
    assert g["from_question"] == ["63.7"] and not g["unverified"] and not g["ok"]


def test_a_follow_up_figure_from_an_earlier_turn_is_not_rechecked():
    agent = EnsaAgent(client=ScriptedClient([], "There are 987.6 households."))
    first = agent.ask("How many?")
    agent.client.answer = "Yes, 987.6 households."
    second = agent.ask("Sure?")
    assert first.grounding["unverified"] == ["987.6"] and second.grounding["from_question"] == ["987.6"]


def test_documented_facts_of_the_instructions_count_as_sources():
    assert EnsaAgent(client=ScriptedClient([], "The surveys cover 197,947 households.")).ask("Size?").grounding["ok"]


def test_a_refusal_is_not_checked():
    from scripted_model import NS, usage

    c = ScriptedClient([])
    c.beta.messages.tool_runner = lambda **kw: iter([NS(content=[], stop_reason="refusal", usage=usage())])
    assert EnsaAgent(client=c).ask("q").grounding["checked"] == 0


# ---- Caveats stored with each result ------------------------------------------------------------------------

def _caveats(out):
    return tools.RESULTS[out.split()[1]]["caveats"]


def test_an_indicator_result_carries_its_caveats():
    out = tools.get_indicator.call({"indicator": "fcs_poor_borderline"})
    cav = " | ".join(_caveats(out))
    assert "Unweighted" in cav and "Oct 2021" in cav and "Feb 2024" in cav and "Oct 2018" not in cav
    assert "thresholds 28/42" in cav and "no confidence intervals" in cav and "both seasons" in cav
    if tools._is_demo():
        assert "SYNTHETIC" in cav
    # The model sees them too, in the text it is given.
    assert "# Caveat: Unweighted" in out


def test_suppressed_cells_are_a_caveat():
    out = tools.get_indicator.call({"indicator": "fcs_poor_borderline", "breakdown": "region"})
    rows = tools.RESULTS[out.split()[1]]["rows"]
    assert rows["suppressed"].any()  # the invented survey has small regions
    assert any("fewer than 30 households" in c for c in _caveats(out))


def test_comparing_seasons_is_a_caveat_only_across_seasons():
    across = tools.compare_rounds.call({"indicator": "fcs_poor_borderline", "round_a": "2024-02", "round_b": "2025-10"})
    same = tools.compare_rounds.call({"indicator": "fcs_poor_borderline", "round_a": "2023-10", "round_b": "2025-10"})
    assert any("different seasons" in c for c in _caveats(across))
    assert not any("different seasons" in c for c in _caveats(same))
    assert any("Unweighted" in c and "Feb 2024" in c for c in _caveats(across))


def test_relating_indicators_says_it_is_not_causation():
    out = tools.relate_indicators.call({"indicator_x": "fcs_poor_borderline", "indicator_y": "rcsi_phase3", "round_id": "2025-10"})
    assert any("not causation" in c for c in _caveats(out))


def test_a_round_specific_indicator_is_not_comparable_across_rounds():
    out = tools.get_indicator.call({"indicator": "lcs_crisis_emergency_round"})
    assert any("not comparable across rounds" in c for c in _caveats(out))


def test_the_merge_check_names_its_stata_run():
    assert any("Stata" in c for c in _caveats(tools.get_merge_status.call({})))


def test_caveats_reach_the_reader_when_the_model_publishes_nothing():
    # The model calls a tool with a caveat, then answers without publishing and without repeating it.
    agent = EnsaAgent(client=ScriptedClient(
        [[("compare_rounds", {"indicator": "fcs_poor_borderline", "round_a": "2024-02", "round_b": "2025-10"}),
          ("list_rounds", {})]], "It went down."))
    a = agent.ask("Did it improve?")
    assert a.published is None and "season" not in a.text
    assert any("different seasons" in c for c in a.caveats)
    assert any("Unweighted" in c for c in a.caveats)


def test_caveats_are_the_union_without_duplicates():
    agent = EnsaAgent(client=ScriptedClient(
        [[("get_indicator", {"indicator": "fcs_poor_borderline"}), ("get_indicator", {"indicator": "fcs_poor_borderline", "rounds": "2024-10"})],
         [("relate_indicators", {"indicator_x": "fcs_poor_borderline", "indicator_y": "rcsi_phase3", "round_id": "2025-10"})]]))
    cav = agent.ask("?").caveats
    assert len(cav) == len(set(cav)) and any("not causation" in c for c in cav) and any("both seasons" in c for c in cav)


def test_the_unweighted_rounds_of_all_results_are_named_once():
    tools.get_indicator.call({"indicator": "fcs_poor_borderline", "rounds": "2024-10"})
    tools.compare_rounds.call({"indicator": "fcs_poor_borderline", "round_a": "2021-10", "round_b": "2022-10"})
    unweighted = [c for c in tools.caveats() if c.startswith("Unweighted")]
    assert unweighted == ["Unweighted (no usable sampling weight): Oct 2021, Oct 2024."]


def test_a_new_question_forgets_earlier_caveats():
    agent = EnsaAgent(client=ScriptedClient([[("get_indicator", {"indicator": "fcs_poor_borderline"})]]))
    assert agent.ask("one").caveats
    agent.client.script = []
    assert agent.ask("two").caveats == []


# ---- What the web app and the command line show -------------------------------------------------------------

def test_the_web_answer_carries_the_check_and_the_caveats():
    events = sse(client(script=[[("compare_rounds", {"indicator": "fcs_poor_borderline", "round_a": "2024-02", "round_b": "2025-10"}),
                                 ("list_rounds", {})]], answer="Down by 987.6 points.").post("/api/chat/stream", json={"question": "q?"}))
    last = events[-1]
    assert last["type"] == "answer" and last["published"] is None
    assert any("different seasons" in c for c in last["caveats"])
    assert last["grounding"]["unverified"] == ["987.6"]


def test_the_command_line_shows_unverified_figures_and_caveats(capsys):
    agent = EnsaAgent(client=ScriptedClient(
        [[("compare_rounds", {"indicator": "fcs_poor_borderline", "round_a": "2024-02", "round_b": "2025-10"})]], "Down to 987.6%, as 63.7 said."))
    ask.show(agent.ask("Was it 63.7?"), sources=False)
    out = capsys.readouterr().out
    assert "Not found in the tool results, check before use: 987.6" in out
    assert "From the question or an earlier turn, not checked: 63.7" in out
    assert "Caveats:" in out and "different seasons" in out


def test_the_shell_tools_print_their_caveats(capsys):
    import ensa_cli

    assert ensa_cli.main(["get_indicator", "indicator=fcs_poor_borderline"]) == 0
    assert "# Caveat: Unweighted" in capsys.readouterr().out
