"""Small cells: a hidden cell must not be determined by what the tools publish.

For an unweighted round the national value is the household-weighted mean of the regions, so the published figures of
one indicator and round give one linear equation: national x N = sum of the shown regions' value x n + the hidden
cells' part. These tests collect every value and count a chain of tools can return, and check that the hidden part
has at least two unknowns, and that each hidden value can still lie anywhere in an interval of positive width.
"""
import math
import os

import numpy as np
import pandas as pd
import pytest

from ensa_agent import masking, tools

inputs = os.environ.get("ENSA_TEST_INPUTS")
demo_only = pytest.mark.skipif(not inputs, reason="needs the invented survey")
RULE = masking.settings(tools.LIMITS)
CATALOG = pd.DataFrame([{"indicator": "share_a", "domain": "x", "stat": "share", "unit": "% of households"},
                        {"indicator": "share_b", "domain": "x", "stat": "share", "unit": "% of households"},
                        {"indicator": "score", "domain": "y", "stat": "mean", "unit": "score 0-10"},
                        {"indicator": "median", "domain": "z", "stat": "median", "unit": "FCFA"}])


def survey(values: dict[str, float], sizes: dict[str, int], indicator="share_a", breakdown="region") -> pd.DataFrame:
    """An unweighted round: each region's value and households, and the national value as their weighted mean."""
    n = sum(sizes.values())
    rows = [{"round_id": "2030-10", "breakdown": "national", "group": "Chad", "indicator": indicator, "weighted": False,
             "value": sum(values[g] * sizes[g] for g in sizes) / n, "n": n, "suppressed": False}]
    rows += [{"round_id": "2030-10", "breakdown": breakdown, "group": g, "indicator": indicator, "weighted": False,
              "value": values[g], "n": sizes[g], "suppressed": sizes[g] < RULE["min_households"]} for g in sizes]
    return pd.DataFrame(rows)


def interval_widths(published: pd.DataFrame, true_n: dict[str, int], lo=0.0, hi=100.0) -> dict[str, float]:
    """From the published cells of one indicator and round only, each hidden value's feasible interval, assuming the
    worst case: the reader knows every household count, the hidden ones included."""
    nat = published[published["breakdown"] == "national"].iloc[0]
    parts = published[published["breakdown"] != "national"]
    shown = parts[parts["value"].notna()]
    hidden = [g for g in parts["group"] if g not in set(shown["group"])]
    total = nat["value"] * nat["n"] - float((shown["value"] * shown["n"].astype(float)).sum())
    n = np.array([true_n[g] for g in hidden], dtype=float)
    return dict(zip(hidden, masking.intervals(n, total, lo, hi), strict=True))


# ---- The rule, on constructed tables ------------------------------------------------------------------------------

SIZES = {"North": 20, "East": 60, "South": 70, "West": 90, "Centre": 90}


def test_one_small_region_hides_the_next_smallest_and_no_count():
    t = masking.protect(survey({"North": 40, "East": 25, "South": 30, "West": 50, "Centre": 10}, SIZES), CATALOG, RULE)
    hid = t[t["suppressed"]]
    assert set(hid["group"]) == {"North", "East"}
    assert hid["value"].isna().all() and hid["n"].isna().all()
    assert "fewer than 30" in hid.set_index("group").at["North", "reason"]
    assert "smaller cell" in hid.set_index("group").at["East", "reason"]
    # One linear equation, two unknown values (and two unknown counts): neither hidden value is determined.
    widths = interval_widths(t, SIZES)
    assert len(widths) >= 2 and min(widths.values()) > 0
    assert widths["North"] >= RULE["min_interval_fraction"] * 100


def test_a_single_hidden_region_could_be_solved_without_the_rule():
    raw = survey({"North": 40, "East": 25, "South": 30, "West": 50, "Centre": 10}, SIZES)
    naive = raw.copy()
    naive.loc[naive["suppressed"], "value"] = np.nan  # the rule before this fix: one hidden cell
    nat, shown = naive.iloc[0], naive[naive["value"].notna() & (naive["breakdown"] == "region")]
    solved = (nat["value"] * nat["n"] - (shown["value"] * shown["n"]).sum()) / SIZES["North"]
    assert solved == pytest.approx(40)
    assert interval_widths(naive, SIZES)["North"] == pytest.approx(0, abs=1e-9)


def test_hidden_cells_at_a_bound_hide_one_more():
    # North and East both at 0%: with only them hidden, the equation forces both to 0.
    values = {"North": 0, "East": 0, "South": 30, "West": 50, "Centre": 10}
    t = masking.protect(survey(values, SIZES), CATALOG, RULE)
    assert set(t.loc[t["suppressed"], "group"]) == {"North", "East", "South"}
    assert min(interval_widths(t, SIZES).values()) > 0


def test_a_national_value_at_a_bound_does_not_hide_every_region():
    t = masking.protect(survey(dict.fromkeys(SIZES, 0.0), SIZES), CATALOG, RULE)
    assert set(t.loc[t["suppressed"], "group"]) == {"North", "East"}  # rule 1 only: more cells cannot help


def test_a_mean_uses_the_range_of_its_unit_and_a_median_rule_one_only():
    values = {"North": 0, "East": 0, "South": 3, "West": 5, "Centre": 1}
    t = masking.protect(survey(values, SIZES, "score"), CATALOG, RULE)
    assert set(t.loc[t["suppressed"], "group"]) == {"North", "East", "South"}
    assert min(interval_widths(t, SIZES, 0, 10).values()) > 0
    m = masking.protect(survey(values, SIZES, "median"), CATALOG, RULE)
    assert set(m.loc[m["suppressed"], "group"]) == {"North", "East"}


def test_indicators_of_one_domain_hide_the_same_cells():
    # share_a needs a third cell; share_b alone would not. Hiding it for share_a only could be undone when one
    # indicator is a sum of others, so share_b hides it too.
    a = survey({"North": 0, "East": 0, "South": 30, "West": 50, "Centre": 10}, SIZES, "share_a")
    b = survey({"North": 40, "East": 25, "South": 30, "West": 50, "Centre": 10}, SIZES, "share_b")
    t = masking.protect(pd.concat([a, b], ignore_index=True), CATALOG, RULE)
    hid = t[t["suppressed"]].groupby("indicator")["group"].apply(set)
    assert hid["share_a"] == hid["share_b"] == {"North", "East", "South"}


def test_the_sex_of_the_head_is_protected_the_same_way():
    sizes = {"Female-headed": 25, "Male-headed": 300}
    t = masking.protect(survey({"Female-headed": 40, "Male-headed": 20}, sizes, breakdown="head_sex"), CATALOG, RULE)
    assert t.loc[t["breakdown"] == "head_sex", "suppressed"].all()
    assert t.loc[t["breakdown"] == "head_sex", "n"].isna().all()


def test_a_table_built_before_the_rule_is_protected_when_read():
    """An older build hid the small cell but kept its count and its neighbours: the tools' reading fixes both."""
    old = survey({"North": 40, "East": 25, "South": 30, "West": 50, "Centre": 10}, SIZES)
    old.loc[old["suppressed"], "value"] = np.nan
    t = masking.protect(old, CATALOG, RULE)
    assert set(t.loc[t["suppressed"], "group"]) == {"North", "East"} and t.loc[t["suppressed"], "n"].isna().all()
    again = masking.protect(t, CATALOG, RULE)
    pd.testing.assert_frame_equal(again, t)
    assert not masking.check(t, RULE) and masking.check(old, RULE)


def test_the_rule_is_set_in_limits_and_marked_provisional():
    cfg = tools.LIMITS["small_cells"]
    assert "provisional" in cfg["status"] and cfg["min_hidden_cells"] >= 2 and cfg["min_households"] == 30
    assert {"region", "head_sex"} <= set(cfg["breakdowns"])


# ---- The tools, on the invented survey ----------------------------------------------------------------------------

def published_cells(indicator: str, round_id: str) -> tuple[pd.DataFrame, list[str]]:
    """Every value and count of one indicator and round that a chain of tools returns, and the tools' text."""
    texts, cells = [], []

    def run(tool, **kw):
        out = tool.call(kw)
        texts.append(out)
        return tools.RESULTS[out.split()[1]]["rows"] if out.startswith("result_id:") else pd.DataFrame()

    for b in ("national", "region", "head_sex"):
        t = run(tools.get_indicator, indicator=indicator, breakdown=b, rounds=round_id)
        cells.append(t.assign(breakdown=b)[["breakdown", "group", "value", "n"]])
    r = run(tools.rank_regions, indicator=indicator, round_id=round_id)
    cells.append(r.rename(columns={"region": "group"}).assign(breakdown="region")[["breakdown", "group", "value", "n"]])
    other = "2025-10" if round_id != "2025-10" else "2024-10"
    for b in ("region", "head_sex"):
        c = run(tools.compare_rounds, indicator=indicator, round_a=round_id, round_b=other, breakdown=b)
        cells.append(c.assign(breakdown=b).rename(columns={"value_a": "value", "n_a": "n"})[["breakdown", "group", "value", "n"]])
    partner = "rcsi_phase3" if indicator != "rcsi_phase3" else "fcs_poor_borderline"
    rel = run(tools.relate_indicators, indicator_x=indicator, indicator_y=partner, round_id=round_id)
    if not rel.empty:  # values only, no counts
        cells.append(rel.rename(columns={"region": "group", indicator: "value"}).assign(breakdown="region", n=-1)
                     [["breakdown", "group", "value", "n"]])
    run(tools.dataset_overview)
    run(tools.list_rounds)
    allc = pd.concat(cells, ignore_index=True)
    # The union over tools: a cell is known if any tool gives its value (or count).
    allc["n"] = allc["n"].astype(float).where(allc["n"].astype(float) >= 0)
    merged = allc.groupby(["breakdown", "group"], as_index=False).agg(value=("value", "first"), n=("n", "first"))
    return merged, texts


def true_sizes(indicator_round: tuple[str, str]) -> dict[str, int]:
    d = pd.read_csv(os.path.join(inputs, "output", "ensa_core.csv"), dtype={"round_id": str})
    return d[d["round_id"] == indicator_round[1]].groupby("admin1").size().to_dict()


@demo_only
@pytest.mark.parametrize("indicator,round_id", [("fcs_poor_borderline", "2024-10"), ("rcsi_phase3", "2021-10"),
                                                ("hhs_severe", "2024-02"), ("female_head", "2024-10")])
def test_no_tool_chain_determines_a_hidden_region(indicator, round_id):
    """Unweighted rounds of the invented survey, where the national value is exactly the mean of the regions."""
    rounds = tools._table("rounds.csv").set_index("round_id")
    assert str(rounds.at[round_id, "weighted"]).lower() == "false"
    cells, texts = published_cells(indicator, round_id)
    regions = cells[cells["breakdown"] == "region"]
    hidden = regions.loc[regions["value"].isna(), "group"].tolist()
    assert "Tibesti" in hidden and len(hidden) >= 2  # one equation, at least two unknown values
    assert regions.loc[regions["group"].isin(hidden), "n"].isna().all()  # and their counts are not published
    for text in texts:
        for g in hidden:
            assert not any(line.startswith(g + ",") and any(ch.isdigit() for ch in line[len(g) + 1:].split(",")[0])
                           for line in text.splitlines()), f"{g} has a value in a tool's text"
    nat = cells[cells["breakdown"] == "national"].iloc[0]
    published = pd.concat([pd.DataFrame([{"breakdown": "national", "group": "Chad", "value": nat["value"], "n": nat["n"]}]),
                           regions])
    widths = interval_widths(published, true_sizes((indicator, round_id)))
    assert min(widths.values()) > 0
    # The unknown counts: the hidden cells' households are known only as a total, not one by one.
    shown_n = regions["n"].dropna().astype(float).sum()
    assert nat["n"] - shown_n == sum(true_sizes((indicator, round_id))[g] for g in hidden)


@demo_only
def test_every_unweighted_share_leaves_each_hidden_value_an_interval():
    """Over every share indicator and unweighted round, from the tools' table: two hidden cells or more, no hidden
    count, and a feasible interval of positive width for each hidden value."""
    t = tools._indicators()
    cat = tools._table("indicator_catalog.csv").set_index("indicator")
    unweighted = tools._table("rounds.csv").query("weighted == False")["round_id"].tolist()
    checked = 0
    for (ind, rid), g in t[t["round_id"].isin(unweighted)].groupby(["indicator", "round_id"]):
        if cat.at[ind, "stat"] != "share":
            continue
        part = g[g["breakdown"].isin(["national", "region"])]
        reg = part[part["breakdown"] == "region"]
        if not reg["suppressed"].any():
            continue
        nat = part[part["breakdown"] == "national"].iloc[0]
        if not 0 < nat["value"] < 100:
            continue
        assert reg["suppressed"].sum() >= 2 and reg.loc[reg["suppressed"], "n"].isna().all()
        widths = interval_widths(part, true_sizes((ind, rid)))
        assert min(widths.values()) > 0, (ind, rid)
        checked += 1
    assert checked >= 30


@demo_only
def test_the_tools_name_the_hidden_regions_and_say_why():
    out = tools.rank_regions.call({"indicator": "fcs_poor_borderline", "round_id": "2025-10"})
    assert "# Hidden regions (no value, no household count): Salamat, Tibesti." in out
    assert "# Caveat: Hidden cells" in out and "cannot be worked out" in out
    t = tools.RESULTS[out.split()[1]]["rows"]
    assert not {"Salamat", "Tibesti"} & set(t["region"])
    c = tools.compare_rounds.call({"indicator": "fcs_poor_borderline", "round_a": "2024-10", "round_b": "2025-10",
                                   "breakdown": "region"})
    assert "# Caveat: Hidden cells" in c
    rows = tools.RESULTS[c.split()[1]]["rows"].set_index("group")
    assert rows.loc[["Salamat", "Tibesti"], ["value_a", "value_b", "n_a", "n_b"]].isna().all().all()


@demo_only
def test_the_published_table_holds_no_hidden_value_or_count():
    assert not masking.check(pd.read_csv(tools.DATA / "indicators.csv", dtype={"round_id": str}), RULE)
    assert not masking.check(tools._indicators(), RULE)


def test_hidden_counts_are_null_in_what_the_browser_receives():
    from ensa_agent import results

    rows = results.records(pd.DataFrame({"n": pd.array([5, None], dtype="Int64")}))
    assert rows == [{"n": 5}, {"n": None}] and not any(isinstance(v, float) and math.isnan(v) for r in rows for v in r.values())
