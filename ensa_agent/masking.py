"""Small cells: which cells of the indicator table are hidden, and what is published about them.

Primary suppression: a regional (or other non-national) cell with fewer than `min_households` households is hidden.

Complementary suppression: the national value is published with its parts (the regions, or the sex of the head). For
an unweighted round it is the household-weighted mean of the parts, so with a single hidden part its value follows
from the national value and the other parts; for a weighted round it can be approximated. So, in each group of cells
that make up one national value (an indicator, a round, a breakdown), when a cell is hidden:

1. Cells are hidden until at least `min_hidden_cells` are, the next smallest by household count first (ties by name).
2. For shares and means, the interval in which each hidden value can lie, given everything published (the national
   value, the shown cells, the bounds of the indicator such as 0 to 100 for a percentage), must be at least
   `min_interval_fraction` of the indicator's range wide; otherwise the next smallest cell is hidden too. All
   indicators of a domain in one round take the same number of extra hidden cells, so that the identities between them
   (poor + borderline = poor or borderline) do not undo it. Medians are not a mean of their parts: rule 1 only.
3. The household count of a hidden cell is not published: its `n` is empty and `reason` says why it is hidden.

The rule is provisional and set in limits.json ("small_cells"). The build applies it before writing the table; the
tools apply it again when they read the table, so a table built before this rule is protected too.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

DEFAULTS = {"min_households": 30, "min_hidden_cells": 2, "min_interval_fraction": 0.01,
            "breakdowns": ["region", "head_sex"]}
REASON_SMALL = "fewer than {} households"
REASON_COMPLEMENT = "hidden so that a smaller cell cannot be worked out"


def settings(limits: dict | None) -> dict:
    """The small-cell rule of limits.json, with the defaults for any key it does not set."""
    return {**DEFAULTS, **{k: v for k, v in ((limits or {}).get("small_cells") or {}).items() if k in DEFAULTS}}


def bounds(stat: str, unit: str) -> tuple[float, float] | None:
    """The range a value of the indicator can take, as a reader would assume it: 0 to 100 for a share, the range in
    the unit for a score ("score 0-112"), 0 and above for another mean. None for a median (not a mean of its parts)."""
    if stat == "share":
        return 0.0, 100.0
    if stat != "mean":
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", str(unit))
    return (float(m.group(1)), float(m.group(2))) if m else (0.0, math.inf)


def intervals(hidden_n: np.ndarray, total: float, lo: float, hi: float) -> np.ndarray:
    """Width of the interval each hidden value can lie in, when the hidden cells' household-weighted sum `total` is
    known (from the national value and the shown cells), with their household counts, and each value is in [lo, hi].
    Counts are assumed known: the worst case, since they are not published."""
    n = np.asarray(hidden_n, dtype=float)
    rest = n.sum() - n
    upper = np.minimum(hi, (total - lo * rest) / n)
    lower = np.maximum(lo, (total - hi * rest) / n) if math.isfinite(hi) else np.full_like(n, lo)
    return np.maximum(upper - lower, 0.0)


def _plan(cells: pd.DataFrame, primary: pd.Series, national: pd.Series | None, rule: dict,
          span: tuple[float, float] | None) -> tuple[list, int]:
    """For one indicator, round and breakdown: the shown cells, smallest first, and how many of them to hide."""
    shown = cells[~primary & cells["value"].notna() & (cells["n"].fillna(0) > 0)]
    order = list(shown.sort_values(["n", "group"], kind="stable").index)
    k = min(len(order), max(0, rule["min_hidden_cells"] - int(primary.sum())))
    if span is None or national is None or pd.isna(national["value"]):
        return order, k
    lo, hi = span
    floor = rule["min_interval_fraction"] * (hi - lo) if math.isfinite(hi) else 1e-9
    if not lo < national["value"] < hi:
        return order, k  # the national value alone fixes every part: hiding more cells cannot help
    while k < len(order):
        hid = cells.loc[list(primary[primary].index) + order[:k]]
        if hid["n"].isna().any() or (hid["n"] <= 0).any():
            break  # counts not published (a table already protected): nothing more to check
        if hid["value"].notna().all():
            total = float((hid["value"] * hid["n"]).sum())
        else:  # what a reader can work out: the national total less the shown cells
            known = cells.drop(hid.index)
            known = known[known["value"].notna()]
            total = float(national["value"] * cells["n"].sum() - (known["value"] * known["n"]).sum())
        if intervals(hid["n"].to_numpy(), total, lo, hi).min() >= floor:
            break
        k += 1
    return order, k


def protect(table: pd.DataFrame, catalog: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """The indicator table with every hidden cell's value and household count emptied, `suppressed` true for all of
    them and `reason` saying why. Primary cells are those already suppressed, or under min_households."""
    t = table.copy()
    t["n"] = pd.to_numeric(t["n"], errors="coerce").astype(float)
    primary = t["suppressed"].astype(str).str.lower().eq("true") | (
        (t["breakdown"] != "national") & (t["n"] > 0) & (t["n"] < rule["min_households"]))
    cat = catalog.set_index("indicator")
    reason = pd.Series("", index=t.index, dtype=object)
    reason[primary] = REASON_SMALL.format(rule["min_households"])
    if "reason" in t:  # a table already protected keeps its reasons
        kept = t["reason"].fillna("").astype(str)
        reason[primary & (kept != "")] = kept[primary & (kept != "")]
    national = t[t["breakdown"] == "national"].drop_duplicates(["indicator", "round_id"]).set_index(["indicator", "round_id"])

    plans = {}
    for (ind, rid, b), cells in t[t["breakdown"].isin(rule["breakdowns"])].groupby(["indicator", "round_id", "breakdown"], sort=False):
        p = primary.loc[cells.index]
        if p.any():
            nat = national.loc[(ind, rid)] if (ind, rid) in national.index else None
            span = bounds(cat.at[ind, "stat"], cat.at[ind, "unit"]) if ind in cat.index else None
            plans[(ind, rid, b)] = _plan(cells, p, nat, rule, span)
    # In one domain, round and breakdown, each indicator hides as many extra cells as the one that needs the most.
    dom = cat["domain"].to_dict() if "domain" in cat else {}
    most: dict = {}
    for (ind, rid, b), (_, k) in plans.items():
        most[(dom.get(ind), rid, b)] = max(most.get((dom.get(ind), rid, b), 0), k)
    for (ind, rid, b), (order, _) in plans.items():
        reason[order[:most[(dom.get(ind), rid, b)]]] = REASON_COMPLEMENT
    hidden = reason != ""
    t.loc[hidden, ["value", "n"]] = np.nan
    t["suppressed"] = hidden
    t["reason"] = reason
    t["n"] = t["n"].astype("Int64")
    return t


def check(table: pd.DataFrame, rule: dict) -> list[str]:
    """Groups that break rule 1 or publish a hidden cell's count: empty when the table is protected."""
    bad = []
    parts = table[table["breakdown"].isin(rule["breakdowns"])]
    for key, cells in parts.groupby(["indicator", "round_id", "breakdown"]):
        hid = cells["suppressed"].astype(str).str.lower().eq("true")
        if 0 < hid.sum() < rule["min_hidden_cells"] and (~hid & cells["value"].notna()).any():
            bad.append(f"{key}: {int(hid.sum())} hidden cell")
        if cells.loc[hid, "n"].notna().any() or cells.loc[hid, "value"].notna().any():
            bad.append(f"{key}: a hidden cell shows its value or count")
    return bad
