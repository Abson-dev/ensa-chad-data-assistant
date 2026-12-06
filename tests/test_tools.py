"""The read-only tools: the merge, the analysis, and the draft mapping of a new round."""
import pandas as pd

from ensa_agent import tools
from ensa_cli import main as cli

# ---- Merge --------------------------------------------------------------------------------------------------

def test_trace_shows_source_and_check_for_every_round(rows):
    t, _ = rows(tools.trace_variable, target="HHHSex")
    n_rounds = len(pd.read_csv(tools.DATA / "rounds.csv"))
    assert len(t) == n_rounds and t["mismatch"].fillna(0).eq(0).all()
    assert set(t["status"]) <= {"OK", "NOT COLLECTED"}
    cw = pd.read_csv(tools.DATA / "crosswalk.csv", dtype=str)
    first = t[t["round_id"] == "2018-10"].iloc[0]
    assert first["sources"] == cw[(cw.target == "HHHSex") & (cw.round_id == "2018-10")]["sources"].iloc[0]
    assert "sexe" in str(first["label"]).lower()


def test_trace_follows_a_variable_renamed_in_the_final_file(rows):
    t, _ = rows(tools.trace_variable, target="edu_filter", round_id="2025-10")
    assert t["status"].iloc[0] != "not checked"


def test_trace_marks_a_module_not_collected(rows):
    t, _ = rows(tools.trace_variable, target="LCS_BorrowCash", round_id="2018-10")
    assert t["method"].iloc[0] == "missing" and t["status"].iloc[0] == "NOT COLLECTED"
    assert pd.isna(t["label"].iloc[0])


def test_trace_unknown_variable_points_to_search():
    assert "search_variables" in tools.trace_variable.call({"target": "nope"})


def test_merge_status_matches_the_stata_check(rows):
    t, text = rows(tools.get_merge_status)
    st = pd.read_csv(tools.DATA / "stata_by_round.csv")
    mg = pd.read_csv(tools.DATA / "stata_merge.csv", dtype={"round_id": str})
    assert len(t) == st["domain"].nunique() and t["ok"].sum() == st["status"].eq("OK").sum()
    assert t["in_mismatch"].sum() == st["status"].eq("MISMATCH").sum()
    assert f"{mg.drop_duplicates('round_id').source_rows.sum():,}" in text


def test_merge_status_by_domain_and_round(rows):
    t, _ = rows(tools.get_merge_status, domain="lcs", round_id="Oct 2018")
    assert "variable" in t.columns and (t[["ok", "not_collected", "input_only", "in_mismatch"]].sum(axis=1) == 1).all()
    assert "Unknown domain" in tools.get_merge_status.call({"domain": "xyz"})


def test_recode_tables(rows):
    sex, _ = rows(tools.get_recode_table, variable="HHHSex", round_id="2021-10")
    assert len(sex) >= 2 and set(sex["round_id"]) == {"2021-10"}
    lcs, _ = rows(tools.get_recode_table, variable="LCS_Saving", round_id="2023-10")
    assert {"response", "severity"} <= set(lcs.columns)
    assert "weights" in tools.get_recode_table.call({"variable": "FCSStap"})
    assert "No recode table" in tools.get_recode_table.call({"variable": "unknown_variable"})


def test_search_ignores_accents_and_case(rows):
    assert not rows(tools.search_variables, term="SEXE")[0].empty
    assert len(rows(tools.search_variables, term="région")[0]) == len(rows(tools.search_variables, term="region")[0]) > 0
    assert "No variable matches" in tools.search_variables.call({"term": "zzz-no-such"})


def test_crosswalk_and_quality_tools():
    assert "LCS_FemAnimal" in tools.get_crosswalk.call({"domain": "lcs", "target": "LCS_FemAnimal"})
    assert "No rules match" in tools.get_crosswalk.call({"domain": "nope"})
    assert "vs_orig_agree_pct" in tools.get_quality_checks.call({"domain": "hhs"})
    assert "Unknown domain" in tools.get_quality_checks.call({"domain": "xyz"})
    assert "No documented issue" in tools.search_data_issues.call({"keyword": "zzzz-no-match"})
    assert "weight" in tools.search_data_issues.call({"keyword": "weight"}).lower()


# ---- New round ----------------------------------------------------------------------------------------------

def test_mapping_uses_only_earlier_rounds():
    scan = pd.DataFrame({"variable": ["HHHSex", "AutreVar"], "label": ["Sexe du chef", "Sans rapport"], "type": ["double", "double"]})
    # In the first round nothing earlier exists to learn the name from: a later name must not leak back.
    assert tools.suggest_candidates(scan, "HHHSex", "2018-10").empty
    late = tools.suggest_candidates(scan, "HHHSex", "2026-02")
    assert late.iloc[0]["candidate"] == "HHHSex" and late.iloc[0]["match"] == "same name"


def test_mapping_is_a_draft_and_lists_what_it_cannot_map(rows):
    if not (tools.DATA / "new_rounds" / "2026-02.csv").exists():
        return  # real tables have no invented round
    t, text = rows(tools.suggest_mapping, new_round="2026-02", domain="demo")
    assert "DRAFT" in text and "HHHSex" in set(t["target"]) and "edu_filter" in text


def test_mapping_asks_for_a_scan_first():
    assert "scan_round.py" in tools.suggest_mapping.call({"new_round": "1999-01", "domain": "fcs"})


def test_scan_lookup_stays_in_the_scan_folder():
    """The round id comes from the model: it may only name a scan in data/new_rounds/, never a path."""
    outside = tools.DATA / "outside_scan.csv"
    outside.write_text("variable,label,type\nHHHSex,Sex,categorical\n", encoding="utf-8")
    try:
        assert tools._scanned("../outside_scan") is None
        assert tools._scanned(str(outside.with_suffix(""))) is None
    finally:
        outside.unlink()


def test_new_round_scan_holds_no_values():
    for f in (tools.DATA / "new_rounds").glob("*.csv"):
        assert list(pd.read_csv(f, nrows=0).columns) == ["variable", "label", "type"]


# ---- Analysis -----------------------------------------------------------------------------------------------

def test_indicator_and_round_labels():
    out = tools.get_indicator.call({"indicator": "fcs_poor_borderline", "rounds": "Oct 2025, 2024-10"})
    assert "2025-10" in out and "2024-10" in out and "2023-10" not in out
    assert "Unknown indicator" in tools.get_indicator.call({"indicator": "nope"})
    assert "Batha" in tools.get_indicator.call({"indicator": "fcs_poor", "breakdown": "region", "rounds": "2025-10", "groups": "batha"})
    assert "Valid names" in tools.get_indicator.call({"indicator": "fcs_poor", "breakdown": "region", "groups": "Atlantis"})


def test_dataset_overview_is_one_row_of_counts_with_its_caveats(rows):
    t, text = rows(tools.dataset_overview)
    r = pd.read_csv(tools.DATA / "rounds.csv")
    assert len(t) == 1 and t["rounds"].iloc[0] == len(r) and t["households"].iloc[0] == r["households"].sum()
    assert "# Caveat: Households" in text and "# Caveat: Unweighted" in text
    assert tools.TRACE[-1]["tool"] == "dataset_overview"


def test_not_collected_rounds_are_empty():
    out = tools.get_indicator.call({"indicator": "fes_median", "rounds": "2024-10"})
    assert ",,0," in next(line for line in out.splitlines() if line.startswith("2024-10"))


def test_compare_rounds_warns_across_seasons():
    out = tools.compare_rounds.call({"indicator": "rcsi_phase3", "round_a": "2024-10", "round_b": "Oct 2025"})
    assert "change" in out and "Chad" in out and "different seasons" not in out
    assert "different seasons" in tools.compare_rounds.call({"indicator": "rcsi_phase3", "round_a": "2024-02", "round_b": "2024-10"})
    assert "exactly one round" in tools.compare_rounds.call({"indicator": "rcsi_phase3", "round_a": "", "round_b": "2025-10"})


def test_rank_regions_gap_to_national(rows):
    t, _ = rows(tools.rank_regions, indicator="fcs_poor_borderline", round_id="Oct 2025")
    assert t["value"].is_monotonic_decreasing and t["value"].notna().all()
    assert (t["value"] - t["national"] - t["gap_to_national"]).abs().max() < 1e-9
    assert "not collected" in tools.rank_regions.call({"indicator": "fes_median", "round_id": "2024-10"})


def test_relate_indicators_reports_correlation(rows):
    t, text = rows(tools.relate_indicators, indicator_x="fcs_poor_borderline", indicator_y="rcsi_phase3", round_id="2025-10")
    assert f"Pearson r = {t['fcs_poor_borderline'].corr(t['rcsi_phase3']):.2f}" in text and len(t) >= 5


def test_relate_refuses_when_it_cannot_relate():
    assert "too few" in tools.relate_indicators.call({"indicator_x": "fes_median", "indicator_y": "fcs_poor", "round_id": "2024-10"})
    assert "two different" in tools.relate_indicators.call({"indicator_x": "fcs_poor", "indicator_y": "fcs_poor", "round_id": "2025-10"})


# ---- Command line -------------------------------------------------------------------------------------------

def test_cli_lists_tools_without_publishing(capsys):
    assert cli(["list"]) == 0
    out = capsys.readouterr().out
    assert "trace_variable" in out and "publish_result" not in out


def test_cli_runs_a_tool_and_reports_errors(capsys):
    assert cli(["trace_variable", "target=HHHSex"]) == 0
    assert "HHHSex" in capsys.readouterr().out
    assert cli(["nope"]) == 2
    assert cli(["trace_variable", "HHHSex"]) == 2
