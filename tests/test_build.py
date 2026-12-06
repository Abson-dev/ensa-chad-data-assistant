"""The build step: the only one that reads household files. Estimates are checked against values computed by hand
from the invented household files, and no household identifier may reach the tables."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ensa_agent import tools
from ensa_agent.indicators import INDICATORS, weighted_median

inputs = os.environ.get("ENSA_TEST_INPUTS")
demo_only = pytest.mark.skipif(not inputs, reason="needs the invented survey")
HOUSEHOLD_COLUMNS = {"hh_id", "uuid", "svy_date", "weight", "weight_norm", "admin2", "admin3"}


def table(name):
    return pd.read_csv(Path(inputs) / "output" / f"ensa_{name}.csv", dtype={"round_id": str})


def cell(indicator, round_id, breakdown="national", group="Chad"):
    t = pd.read_csv(tools.DATA / "indicators.csv", dtype={"round_id": str})
    m = t[(t.indicator == indicator) & (t.round_id == round_id) & (t.breakdown == breakdown) & (t.group == group)]
    assert len(m) == 1
    return m.iloc[0]


@demo_only
def test_weighted_estimate_matches_a_hand_computation():
    d = table("core").merge(table("fcs"), on=["round_id", "hh_id"])
    r = d[d.round_id == "2018-10"]
    expected = 100 * np.average(r.FCSCat28 == 1, weights=r.weight_norm)
    assert cell("fcs_poor", "2018-10").value == pytest.approx(expected, abs=1e-3)
    assert bool(cell("fcs_poor", "2018-10").weighted) is True


@demo_only
def test_round_without_weights_is_unweighted_and_flagged():
    d = table("core").merge(table("fcs"), on=["round_id", "hh_id"])
    r = d[d.round_id == "2024-10"]
    got = cell("fcs_poor", "2024-10")
    assert got.value == pytest.approx(100 * (r.FCSCat28 == 1).mean(), abs=1e-3)
    assert bool(got.weighted) is False


@demo_only
def test_regional_estimate_matches_a_hand_computation():
    d = table("core").merge(table("rcsi"), on=["round_id", "hh_id"])
    r = d[(d.round_id == "2025-10") & (d.admin1 == "Lac")]
    expected = 100 * np.average(r.rCSI_CH == 3, weights=r.weight_norm)
    assert cell("rcsi_phase3", "2025-10", "region", "Lac").value == pytest.approx(expected, abs=1e-3)


@demo_only
def test_small_region_is_suppressed_but_counted_nationally():
    small = cell("fcs_poor", "2025-10", "region", "Tibesti")
    assert pd.isna(small.n) and pd.isna(small.value) and bool(small.suppressed) and "fewer than 30" in small.reason
    d = table("core")
    assert cell("fcs_poor", "2025-10").n == (d.round_id == "2025-10").sum()


@demo_only
def test_the_next_smallest_region_is_hidden_with_the_small_one():
    # Tibesti has 20 households a round in the invented survey, Salamat 60: the next smallest region.
    d = table("core")
    sizes = d[d.round_id == "2025-10"].groupby("admin1").size().sort_values()
    assert sizes.index[0] == "Tibesti" and sizes.iloc[0] < 30 and sizes.index[1] == "Salamat"
    other = cell("fcs_poor", "2025-10", "region", "Salamat")
    assert pd.isna(other.n) and pd.isna(other.value) and bool(other.suppressed) and "smaller cell" in other.reason
    shown = cell("fcs_poor", "2025-10", "region", "Lac")
    assert shown.n == sizes["Lac"] and not shown.suppressed


@demo_only
def test_module_not_collected_has_no_value():
    hhs = cell("hhs_mean", "2018-10")
    assert hhs.n == 0 and pd.isna(hhs.value) and not hhs.suppressed


@demo_only
def test_no_household_identifier_reaches_any_table():
    ids = table("core").hh_id.sample(300, random_state=1).tolist()
    for f in tools.DATA.rglob("*"):
        if f.is_file():
            text = f.read_text(encoding="utf-8", errors="ignore")
            assert not any(i in text for i in ids), f"household id in {f.name}"


def test_tables_have_no_household_columns():
    for f in tools.DATA.rglob("*.csv"):
        cols = set(pd.read_csv(f, nrows=0).columns)
        assert not cols & HOUSEHOLD_COLUMNS, f"{f.name} has household-level columns {cols & HOUSEHOLD_COLUMNS}"


def test_small_cells_are_suppressed_everywhere():
    ind = pd.read_csv(tools.DATA / "indicators.csv")
    small = ind[(ind.breakdown != "national") & (ind.n > 0) & (ind.n < 30)]
    assert small.value.isna().all() and small.suppressed.all()


def test_inventory_has_no_code_lists_or_ranges():
    assert not {"value_labels", "range", "candidates"} & set(pd.read_csv(tools.DATA / "variable_details.csv", nrows=0).columns)


def test_catalog_is_complete():
    cat = pd.read_csv(tools.DATA / "indicator_catalog.csv")
    assert set(cat.indicator) == {i.id for i in INDICATORS}


def test_weighted_median():
    assert weighted_median(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0])) == 2.0
    assert weighted_median(np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 5.0])) == 3.0
    assert np.isnan(weighted_median(np.array([np.nan]), np.array([1.0])))


@demo_only
def test_synthetic_tables_are_labelled():
    assert tools.build_info()["synthetic"] is True
    assert "SYNTHETIC" in tools.list_rounds.call({})


@demo_only
def test_dataset_overview_counts_match_the_household_files(rows):
    # Counted from the invented household files, not from the agent's tables.
    core = table("core")
    t, text = rows(tools.dataset_overview)
    o = t.iloc[0]
    assert o["households"] == len(core) and o["rounds"] == core["round_id"].nunique()
    assert o["regions"] == core["admin1"].nunique() and o["indicators"] == len(INDICATORS)
    assert o["first_round"] == "Oct 2018" and o["last_round"] == "Oct 2025"
    unweighted = core.groupby("round_id")["weight_flag"].apply(lambda s: not (s == "ok").any())
    assert o["unweighted_rounds"] == int(unweighted.sum())
    assert f"\n{o['rounds']}," in text
