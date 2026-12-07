"""The automatic check of the answer's figures, and the caveats each tool stores with its result, which reach the
reader whatever the model writes or publishes."""
import pytest
from scripted_model import ScriptedClient
from webutil import chat_client as client
from webutil import sse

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


# Each case: an answer, the tool output it is checked against, and the figures expected not found.
NB, MINUS, EN_DASH = "\N{NO-BREAK SPACE}", "\N{MINUS SIGN}", "\N{EN DASH}"


@pytest.mark.parametrize("answer, source, unverified", [
    # A decimal followed by letters keeps its decimals, and scale suffixes apply with or without a space.
    ("A rise of 45.9pp.", "change\n45.9", []),
    ("A rise of 45.9pp.", "change\n45.0", ["45.9"]),
    ("A budget of 2.5M XAF.", "budget\n2500000", []),
    ("A budget of 2.5M XAF.", "budget\n2.0", ["2.5M"]),
    ("Costs of 1.2bn and 1.2 bn.", "cost\n1200000000", []),
    ("Costs of 1.2bn.", "cost\n1.0", ["1.2bn"]),
    ("About 3k households.", "n\n3000", []),
    # A group of thousands starts with 1 to 3 digits: a year is not joined to the next number.
    ("In 2024 312 households.", "n\n312", []),
    ("In 2024 312 households.", "n\n2024312", ["312"]),
    ("12 345 678 people, 1" + NB + "234 cases.", "a,b\n12345678,1234", []),
    # A source never splits a grouped number into its groups.
    ("17 or 255 households.", "The surveys cover 17,255 households.", ["17", "255"]),
    ("17,255 households.", "The surveys cover 17,255 households.", []),
    # "12,000" is twelve thousand; its decimal reading counts only if a source writes it with three decimals.
    ("12,000 households.", "n\n12000", []),
    ("12,000 households.", "value\n12.0", ["12,000"]),
    ("A ratio of 4,250.", "ratio\n4.250", []),
    ("A ratio of 4,250.", "ratio\n4.25", ["4,250"]),
    # Household counts that look like years, and whole percentages up to 12, are checked.
    ("2,010 households.", "n\n999", ["2,010"]),
    ("1 995 ménages.", "n\n999", ["1 995"]),
    ("2 010 ménages.", "n\n2010", []),
    ("2010 households.", "n\n999", ["2010"]),
    ("12 % des ménages, 5 ménages, 7% of children.", "a\n41.5", ["12", "5", "7"]),
    ("12 % des ménages.", "value\n12.0", []),
    # A written minus must match a negative source value; a figure without a sign may match either.
    ("A change of -3.2 points.", "change\n3.2", ["-3.2"]),
    ("A change of " + MINUS + "3,2 points.", "change\n3.2", [MINUS + "3,2"]),
    ("A change of -3.2 points.", "change\n-3.2", []),
    ("A fall of 3.2 points.", "change\n-3.2", []),
    ("Between 10-20 % and 2018-2025.", "a,b\n10,20", []),
    # A year, a hyphen and two digits is one name, not a figure.
    ("In 2023-24 and 2023" + EN_DASH + "24, round 2025-10.", "", []),
])
def test_how_figures_are_read(answer, source, unverified):
    assert grounding.check(answer, [source])["unverified"] == unverified


@pytest.mark.parametrize("answer, checked, skipped", [
    ("3 régions sur 12, en 2023 et 2025.", 0, 4),
    ("41.5 % in 2025, 3 regions.", 1, 2),
    ("R10, q09, 1st, 2e, sum_cap7, 2025-10, 2026-11-11.", 0, 0),
])
def test_the_figures_not_checked_are_counted(answer, checked, skipped):
    g = grounding.check(answer, SRC)
    assert (g["checked"], g["skipped"]) == (checked, skipped) and g["ok"]


def test_a_figure_found_only_in_the_question_is_not_a_source():
    g = grounding.check("Oui, 987,6 ménages, et 41,5 %.", SRC, unchecked=["Est-ce bien 987,6 ménages ?"])
    assert g == grounding.empty() | {"checked": 2, "unverified": [], "from_question": ["987,6"], "unit_unchecked": 1,
                                     "ok": False}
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
    assert a.grounding == grounding.empty() | {"checked": 2, "unverified": ["987,6"], "ok": False}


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


def test_the_instructions_are_not_a_source():
    # The system prompt states a few facts; a figure must still come back from a tool of this question to count.
    g = EnsaAgent(client=ScriptedClient([], "The surveys cover 197,947 households, 14 rounds.")).ask("Size?").grounding
    assert g["unverified"] == ["197,947", "14"] and not g["ok"]


def test_a_fact_of_the_instructions_counts_when_a_tool_returns_it():
    first = tools._table("rounds.csv").iloc[0]
    agent = EnsaAgent(client=ScriptedClient([[("list_rounds", {})]], f"{first['households']:,} households in {first['round']}."))
    assert agent.ask("Size?").grounding["ok"]


def test_the_instructions_state_no_count_and_point_to_the_overview():
    from ensa_agent.agent import SYSTEM

    for fact in ("197,947", "197 947", "14 rounds", "23 regions", "58 indicators"):
        assert fact not in SYSTEM
    assert "dataset_overview" in SYSTEM


def test_counts_from_the_overview_are_verified():
    o = tools._table("rounds.csv")
    n, households = len(o), int(o["households"].sum())
    agent = EnsaAgent(client=ScriptedClient([[("dataset_overview", {})]], f"The surveys cover {households:,} households in {n} rounds."))
    g = agent.ask("How big is the dataset?").grounding
    assert g["ok"] and not g["unverified"] and g["checked"] >= 2


def test_a_refusal_is_not_checked():
    from scripted_model import NS, usage

    c = ScriptedClient([])
    c.replies = [NS(content=[], stop_reason="refusal", usage=usage())]
    assert EnsaAgent(client=c).ask("q").grounding["checked"] == 0


# ---- Direction of a change and unit of a figure ---------------------------------------------------------------

ARROW = "\N{RIGHTWARDS ARROW}"


@pytest.mark.parametrize("answer", [
    "Poor consumption rose from 41.5% in Oct 2023 to 38.2% in Oct 2025.",
    "The share fell from 38.2% to 41.5%.",
    f"It went down: 38.2 {ARROW} 41.5.",
    "La part a baissé, passant de 38,2 % en octobre 2023 à 41,5 % en octobre 2025.",
    "La consommation pauvre est passée de 41,5 % à 38,2 %, en hausse.",
    "Une hausse : 41,5 % -> 38,2 %.",
    "It increased from 41.5% to 41.5%.",  # equal figures: no rise
])
def test_a_change_in_the_wrong_direction_is_reported(answer):
    g = grounding.check(answer, SRC)
    assert g["directions_checked"] == 1 and g["direction_mismatch"] == [answer] and not g["ok"]


@pytest.mark.parametrize("answer", [
    "Poor consumption rose from 38.2% in Oct 2023 to 41.5% in Oct 2025.",
    "The share fell from 41.5% to 38.2%.",
    "La part a reculé, passant de 41,5 % à 38,2 %.",
    f"En hausse : 38,2 % {ARROW} 41,5 %.",
    "Le nombre est passé de 1 747 à 3 979 ménages, en hausse.",
])
def test_a_change_in_the_right_direction_passes(answer):
    g = grounding.check(answer, SRC + ["38.2"])
    assert g["directions_checked"] == 1 and g["direction_mismatch"] == []


@pytest.mark.parametrize("answer", [
    "The share went from 41.5% to 38.2%.",                          # no direction word
    "It rose, then fell, from 41.5% to 38.2%.",                     # words of both directions
    "It did not rise from 41.5% to 38.2%.",                         # a negation
    f"It rose: 41.5 {ARROW} 38.2 {ARROW} 45.0.",                    # three figures in a row
    "It rose from 30.1% to 35.2% and from 41.5% to 38.2%.",         # two changes in one sentence
    "Regional values range from 41.5% to 38.2%, a rise.",           # a range, not a change
    "Une hausse de 3,5 à 2,5 points selon les régions.",            # the size of a change, not a start value
    "It rose by 3.2 points from 2023 to 2025.",                     # years are not figures of a change
    "It rose from 41.5% in Lac to 3 979 households.",               # two different units
])
def test_an_unclear_change_is_not_checked(answer):
    g = grounding.check(answer, SRC)
    assert g["directions_checked"] == 0 and g["direction_mismatch"] == []


def test_a_figure_not_found_is_reported_apart_from_the_direction():
    g = grounding.check("It rose from 41.5% to 45.0%.", SRC)
    assert g["unverified"] == ["45.0"] and g["directions_checked"] == 1 and g["direction_mismatch"] == []


UNITS = [grounding.Source("result_id: R1\nround,value,n,note\nOct 2025,41.5,412,x\nOct 2024,38.2,3979,y\n",
                          {"value": "percent", "n": "count"}),
         "# Hidden cells: fewer than 30 households."]


@pytest.mark.parametrize("answer, mismatch", [
    ("41.5% of households, 412 households, 41,5 % des ménages, 3 979 ménages.", []),
    ("412% of households.", ["412"]),                    # a percentage found only as a count
    ("3 979 % des ménages.", ["3 979"]),
    ("41.5 households.", ["41.5"]),                      # a count found only as a percentage
    ("38,2 ménages.", ["38,2"]),
    ("30%.", ["30"]),                                    # prose of a tool output has its own unit
    ("41.5 and 412.", []),                               # no unit written: not checked for its unit
])
def test_a_figure_in_the_wrong_unit_is_reported(answer, mismatch):
    g = grounding.check(answer, UNITS)
    assert g["unit_mismatch"] == mismatch and g["unit_unchecked"] == 0 and not g["unverified"]
    assert g["ok"] == (not mismatch)


def test_a_source_of_unknown_unit_keeps_the_figure_unit_not_checked():
    # The same values with no unit for their columns: found as before, and counted as unit not checked.
    g = grounding.check("412% of households and 41.5 households.", ["round,value,n\nOct 2025,41.5,412"])
    assert g["ok"] and g["unit_mismatch"] == [] and g["unit_unchecked"] == 2
    # A value of known unit and one of unknown unit: not a mismatch.
    g = grounding.check("412%.", UNITS + ["412"])
    assert g["unit_mismatch"] == [] and g["unit_unchecked"] == 1


def test_the_tools_say_which_columns_are_percentages_and_counts():
    def units(out):
        return tools.RESULTS[out.split()[1]]["units"]

    share = units(tools.get_indicator.call({"indicator": "fcs_poor_borderline", "rounds": "2025-10"}))
    assert share["value"] == "percent" and share["n"] == "count"
    assert "value" not in units(tools.get_indicator.call({"indicator": "fcs_mean"}))  # a score: unit unknown
    change = units(tools.compare_rounds.call({"indicator": "rcsi_phase3", "round_a": "2023-10", "round_b": "2025-10"}))
    assert change["change"] == change["value_a"] == "percent" and change["n_b"] == "count"
    ranked = units(tools.rank_regions.call({"indicator": "fcs_poor_borderline", "round_id": "2025-10"}))
    assert ranked["gap_to_national"] == ranked["national"] == "percent"
    related = units(tools.relate_indicators.call({"indicator_x": "fcs_poor_borderline", "indicator_y": "fcs_mean",
                                                  "round_id": "2025-10"}))
    assert related == {"fcs_poor_borderline": "percent"}
    assert units(tools.list_rounds.call({}))["households"] == "count"
    qc = units(tools.get_quality_checks.call({"domain": "fcs"}))
    assert qc["households"] == "count" and qc["vs_orig_agree_pct"] == "percent"
    assert all(isinstance(o, grounding.Source) for o in tools.OUTPUTS)


def test_the_agent_reports_a_count_written_as_a_percentage():
    rid = tools.get_indicator.call({"indicator": "fcs_poor_borderline", "rounds": "2025-10"}).split()[1]
    row = tools.RESULTS[rid]["rows"].iloc[0]
    tools.begin_question()
    agent = EnsaAgent(client=ScriptedClient([[("get_indicator", {"indicator": "fcs_poor_borderline", "rounds": "2025-10"})]],
                                            f"{row['value']:.1f} % des ménages ; {int(row['n'])} % ailleurs."))
    g = agent.ask("Consommation pauvre ou limite ?").grounding
    assert g["unit_mismatch"] == [str(int(row["n"]))] and not g["unverified"] and not g["ok"]


# ---- The answer rules, and one chance to correct a mismatch ----------------------------------------------------

def test_the_instructions_give_the_answer_rules():
    from ensa_agent.agent import SYSTEM

    for rule in ("name the population, the place, the round and the unit", "household sample survey",
                 "no confidence intervals", "do not explain why", "do not read a correlation as an effect",
                 "make no policy recommendation", "name what is missing", "Do not approximate",
                 "correct that sentence from the tool results or remove the claim", "then the caveats", "Keep it short"):
        assert rule in SYSTEM, rule


WRONG_WAY = "It rose from 45.2% to 41.5%."


def test_a_change_in_the_wrong_direction_is_sent_back_once_to_be_corrected():
    c = ScriptedClient([[("list_rounds", {})]], WRONG_WAY)
    c.revision = "It fell from 45.2% to 41.5%."
    agent = EnsaAgent(client=c)
    a = agent.ask("Did it rise?")
    assert a.text == c.revision and a.revised and a.grounding["direction_mismatch"] == []
    assert len(c.calls) == 3  # the tool round, the first answer, the corrected answer
    request = c.calls[-1]["messages"][-1]["content"]
    assert WRONG_WAY in request and "direction word does not match" in request
    assert [t["tool"] for t in a.tool_calls] == ["list_rounds"]  # the tools are not run again
    assert agent.history[-1] == {"role": "assistant", "content": c.revision}  # only the corrected answer is kept


def test_an_answer_still_wrong_after_its_correction_is_shown_with_the_warning():
    c = ScriptedClient([], WRONG_WAY)  # the model repeats itself
    a = EnsaAgent(client=c).ask("q")
    assert len(c.calls) == 2 and a.revised and a.grounding["direction_mismatch"] == [WRONG_WAY]


def test_a_figure_in_the_wrong_unit_is_sent_back_too():
    n = int(tools._table("rounds.csv")["households"].iloc[0])
    c = ScriptedClient([[("list_rounds", {})]], f"{n}% of households.")
    c.revision = f"{n} households."
    a = EnsaAgent(client=c).ask("q")
    assert "the other unit" in c.calls[-1]["messages"][-1]["content"] and a.text == c.revision and a.grounding["ok"]


@pytest.mark.parametrize("answer", ["Nothing to report.", "Down by 987.6 points."])
def test_an_answer_without_a_mismatch_is_not_sent_back(answer):
    # A figure not found is shown to the reader, not sent back.
    c = ScriptedClient([], answer)
    a = EnsaAgent(client=c).ask("q")
    assert len(c.calls) == 1 and not a.revised


def test_no_correction_after_the_last_model_call():
    c = ScriptedClient([], WRONG_WAY)
    a = EnsaAgent(client=c, max_iterations=1).ask("q")
    assert len(c.calls) == 1 and not a.revised and a.grounding["direction_mismatch"] == [WRONG_WAY]


def test_a_follow_up_question_still_starts_the_script_again():
    c = ScriptedClient([[("list_rounds", {})]], "Fine.")
    agent = EnsaAgent(client=c)
    agent.ask("one")
    agent.ask("two")
    assert [t["tool"] for t in agent.ask("three").tool_calls] == ["list_rounds"]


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


def test_the_web_answer_carries_the_direction_and_unit_checks():
    n = int(tools._table("rounds.csv")["households"].iloc[0])
    events = sse(client(script=[[("list_rounds", {})]], answer=f"It rose from 45.2% to 41.5%. {n}%.")
                 .post("/api/chat/stream", json={"question": "q?"}))
    g = events[-1]["grounding"]
    assert g["direction_mismatch"] == ["It rose from 45.2% to 41.5%."] and g["unit_mismatch"] == [str(n)]


def test_the_command_line_shows_direction_and_unit_mismatches(capsys):
    answer = EnsaAgent(client=ScriptedClient([], "x")).ask("q")
    answer.grounding = grounding.check("It fell from 38.2% to 41.5%; 3979%.", UNITS)
    ask.show(answer, sources=False)
    out = capsys.readouterr().out
    assert 'The direction does not match the figures, check before use: "It fell from 38.2% to 41.5%;"' in out
    assert "Wrong unit, check before use" in out and "3979" in out


def test_the_command_line_says_how_many_figures_were_not_checked(capsys):
    answer = EnsaAgent(client=ScriptedClient([], "41.5")).ask("q")
    answer.grounding = grounding.check("41.5 % of 3 regions in 2025.", SRC)
    ask.show(answer, sources=False)
    out = capsys.readouterr().out
    # SRC gives no unit for its columns: the unit of "41.5 %" is not checked, and the line says so.
    assert ("The figure of this answer was found in the tool results (2 not checked: small whole numbers and years; "
            "1 with a unit not checked).") in out


def test_the_shell_tools_print_their_caveats(capsys):
    import ensa_cli

    assert ensa_cli.main(["get_indicator", "indicator=fcs_poor_borderline"]) == 0
    assert "# Caveat: Unweighted" in capsys.readouterr().out
