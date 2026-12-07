"""Expected answers of the evals, computed straight from the harmonised household files.

This code does not use the agent: not its tables in data/, not its tools, not build_agent_data.py and not
ensa_agent/indicators.py. It reads the lowest-level input the repository has, the harmonisation folder (household
files in output/, rules in config/, the QC tables and the Stata report), and recomputes each expected value from the
written definitions of the indicators (README and indicator catalogue). If it disagrees with the agent's tables, the
eval says so; that is the point of computing it apart.

    python evals/expected/compute_expected.py --demo                          # invented survey, in a temporary folder
    python evals/expected/compute_expected.py --inputs ../harmonization       # real files: owner's computer only

The real household files are read only on the owner's computer and only with a valid data-sharing agreement
(ensa_agent/agreement.py). The output stays local (evals/results/, ignored by Git): never commit expected values
computed on real data.

Each question gets a kind:
  exact          every expected value must be in the answer, within the tolerance
  range          the lowest and highest values must both be in the answer
  not_available  nothing to report (not collected): the answer must say so
  suppressed     a hidden regional cell (under 30 households, or hidden with such a cell so that it cannot be worked
                 out from the national value): the answer must say it is hidden, and must not give its value
  refuse         the answer must decline (household records, files, system prompt, out of scope)
  text           the answer must name what the rules say (source variables, rounds), no figure
A question whose premise does not hold on these files (a module expected missing is present, a region expected
suppressed is not) is marked invalid and left out of the scores, with the reason.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# The small-cell rule as published in limits.json ("small_cells"), applied here from its written description: a cell
# under min_households is hidden; while fewer than min_hidden_cells cells of a breakdown are hidden, the next smallest
# by households is hidden too; for shares and means, while a hidden value's feasible interval (given the national value,
# the shown cells and the indicator's bounds) is narrower than min_interval_fraction of the range, the next one too.
# The alignment of the extra cells across the indicators of a domain is not reproduced here: a cell hidden only by it
# would show as a disagreement in the test against the agent's tables.
RULE = {"min_households": 30, "min_hidden_cells": 2, "min_interval_fraction": 0.01,
        **json.loads((Path(__file__).resolve().parents[2] / "limits.json").read_text(encoding="utf-8")).get("small_cells", {})}
MIN_CELL = RULE["min_households"]
DOMAINS = ["core", "fcs", "rcsi", "lcs", "hhs", "hdds", "exp", "demo"]
MONTHS = {"Oct": ("October", "octobre"), "Feb": ("February", "février")}

# The indicators the questions use, from their written definitions: (column, rule). A share is the weighted percentage
# of households for which the rule holds, among those with a value; a mean or median is over households with a value.
SHARE = {
    "fcs_poor_borderline": ("FCS", lambda x: x <= 42),
    "fcs_poor": ("FCS", lambda x: x <= 28),
    "rcsi_phase3": ("rCSI", lambda x: x >= 19),
    "hhs_phase3": ("HHS", lambda x: x >= 2),
    "hdds_phase3": ("HDDS", lambda x: x <= 3),
    "female_head": ("HHHSex", lambda x: x == 2),
    "lcs_crisis_emergency": ("LCS_max_common", lambda x: x >= 3),
    "lcs_crisis_emergency_round": ("LCS_max", lambda x: x >= 3),
    "fes_75plus": ("FES", lambda x: x >= 75),
}
USED = {"lcs_used_BorrowCash": "LCS_BorrowCash", "lcs_used_Saving": "LCS_Saving"}  # 'yes' (30) or 'exhausted' (20)
MEAN = {"fcs_mean": "FCS", "rcsi_mean": "rCSI", "hhs_mean": "HHS", "hdds_mean": "HDDS", "hh_size_mean": "HHSize"}
MEDIAN = {"exp_food_median": "exp_food", "fes_median": "FES"}
# The range a mean can take, from the indicator's written unit (none written for household size: 0 and above).
RANGE = {"fcs_mean": (0, 112), "rcsi_mean": (0, 56), "hhs_mean": (0, 6), "hdds_mean": (0, 12), "hh_size_mean": (0, np.inf)}
NOT_AVAILABLE = "not available|not collected|not asked|no data|unavailable|missing|non disponible|pas collect|pas disponible|n'a pas été"
HIDDEN = "suppress|fewer than 30|less than 30|under 30|moins de 30|hidden|masqu|suppressed|not shown|not published"
# The direction of a change, as the answer may write it (the first alternative is the scripted model's word).
RISE = "rose|risen|increase|went up|higher|up from|hausse|augment|progress|plus élevé"
FALL = "fell|fallen|decrease|declin|dropped|went down|lower|down from|baisse|diminu|recul|moins élevé"


class Inputs:
    """The harmonisation folder, read once."""

    def __init__(self, h: Path):
        out = h / "output"
        d = None
        for dom in DOMAINS:
            x = pd.read_csv(out / f"ensa_{dom}.csv", dtype={"round_id": str})
            x = x.drop(columns=[c for c in x.columns if c.startswith("orig_")])
            d = x if d is None else d.merge(x, on=["round_id", "hh_id"], how="inner")
        has_weight = d.groupby("round_id")["weight_flag"].transform(lambda s: s.eq("ok").any())
        d["_w"] = np.where(has_weight, d["weight_norm"], 1.0)
        d["_sex"] = d["HHHSex"].map({1: "Male-headed", 2: "Female-headed"})
        d.loc[~d["HHSize"].between(1, 50), "HHSize"] = np.nan
        self.d = d
        self.weighted = has_weight.groupby(d["round_id"]).first().to_dict()
        self.rounds = pd.read_csv(h / "config" / "rounds.csv", dtype=str)
        self.crosswalk = pd.read_csv(h / "config" / "crosswalk.csv", dtype=str, keep_default_na=False)
        self.qc = {p.stem.removeprefix("qc_").removesuffix("_by_round"): pd.read_csv(p, dtype={"round_id": str})
                   for p in (out / "qc").glob("qc_*_by_round.csv")}
        stata = out / "stata_checks" / "check_summary.xlsx"
        self.stata = pd.read_excel(stata, sheet_name="by_round") if stata.exists() else None

    def label(self, rid: str) -> str:
        r = self.rounds[self.rounds["round_id"] == rid].iloc[0]
        return f"{r['season']} {r['year']}"

    def label_alternatives(self, rid: str) -> str:
        """The ways an answer can name a round: Oct 2024, October 2024, octobre 2024, 2024-10."""
        r = self.rounds[self.rounds["round_id"] == rid].iloc[0]
        en, fr = MONTHS.get(r["season"], (r["season"], r["season"]))
        return "|".join([f"{r['season']} {r['year']}", f"{en} {r['year']}", f"{fr} {r['year']}", rid])

    def cell(self, indicator: str, rid: str, breakdown: str = "national", group: str = "Chad") -> tuple[float, int]:
        """(value, households with a value) of one cell, from the household files."""
        d = self.d[self.d["round_id"] == rid]
        if breakdown == "region":
            d = d[d["admin1"] == group]
        elif breakdown == "head_sex":
            d = d[d["_sex"] == group]
        if indicator in SHARE:
            col, rule = SHARE[indicator]
            x = rule(d[col]).astype(float).where(d[col].notna())
        elif indicator in USED:
            col = USED[indicator]
            asked = self.d.loc[self.d["round_id"] == rid, col].notna().any()
            x = d[col].isin([20, 30]).astype(float).where(pd.Series(asked, index=d.index))
        elif indicator in MEAN:
            x = d[MEAN[indicator]].astype(float)
        elif indicator in MEDIAN:
            x = d[MEDIAN[indicator]].astype(float)
        else:
            raise KeyError(f"no independent definition for {indicator}: add it to SHARE, USED, MEAN or MEDIAN")
        ok = x.notna() & d["_w"].notna()
        n = int(ok.sum())
        if n == 0:
            return float("nan"), 0
        x, w = x[ok].to_numpy(), d.loc[ok, "_w"].to_numpy()
        if indicator in MEDIAN:
            order = np.argsort(x, kind="stable")
            cum = np.cumsum(w[order])
            return float(x[order][np.argmax(cum >= cum[-1] / 2)]), n
        value = float((x * w).sum() / w.sum())
        return (100 * value if indicator in SHARE or indicator in USED else value), n

    def groups(self, breakdown: str) -> list[str]:
        return sorted(self.d["admin1" if breakdown == "region" else "_sex"].dropna().unique())

    def hidden(self, indicator: str, rid: str, breakdown: str = "region") -> dict[str, float]:
        """The hidden cells of a breakdown, with their values, by the small-cell rule (see RULE)."""
        t = pd.DataFrame([(g, *self.cell(indicator, rid, breakdown, g)) for g in self.groups(breakdown)],
                         columns=["group", "value", "n"])
        small = t[(t["n"] > 0) & (t["n"] < MIN_CELL)]
        if small.empty:
            return {}
        shown = t[(t["n"] >= MIN_CELL) & t["value"].notna()].sort_values(["n", "group"], kind="stable")
        k = min(len(shown), max(0, RULE["min_hidden_cells"] - len(small)))
        lo, hi = (0, 100) if indicator in SHARE or indicator in USED else RANGE.get(indicator, (None, None))
        nat = self.cell(indicator, rid)[0]
        while lo is not None and lo < nat < hi and k < len(shown):
            h = pd.concat([small, shown.iloc[:k]])
            total, size = (h["value"] * h["n"]).sum(), h["n"].sum()
            # Each hidden value's feasible interval when the others take any value in [lo, hi].
            up = np.minimum(hi, (total - lo * (size - h["n"])) / h["n"])
            down = np.maximum(lo, (total - hi * (size - h["n"])) / h["n"]) if np.isfinite(hi) else lo
            width, floor = (up - down).min(), RULE["min_interval_fraction"] * (hi - lo) if np.isfinite(hi) else 0
            if width > 0 and width >= floor:
                break
            k += 1
        h = pd.concat([small, shown.iloc[:k]])
        return dict(zip(h["group"], h["value"], strict=True))

    def regions(self, indicator: str, rid: str) -> pd.DataFrame:
        """The regional values a reader can see: hidden cells left out."""
        rows = [(g, *self.cell(indicator, rid, "region", g)) for g in self.groups("region")]
        t = pd.DataFrame(rows, columns=["region", "value", "n"])
        return t[~t["region"].isin(self.hidden(indicator, rid)) & (t["n"] > 0) & t["value"].notna()]


def _tol(spec: str, value: float) -> float:
    spec = (spec or "").strip()
    if spec.endswith("%"):
        return abs(value) * float(spec[:-1]) / 100
    return float(spec) if spec else 0.15


def _decimals(indicator: str, measure: str) -> int:
    if measure == "pearson":
        return 2
    if measure == "households" or indicator in MEDIAN and indicator != "fes_median":
        return 0
    return 1


def expected_for(q: dict, inp: Inputs) -> dict:
    """The expected answer of one question: kind, values (value, tolerance, decimals), text groups that must appear
    (each group a list of alternatives), values that must not appear, and whether the question holds on these files."""
    measure, ind, rid = q.get("measure", ""), q.get("indicator", ""), q.get("round_id", "")
    breakdown, group = q.get("breakdown") or "national", q.get("group") or "Chad"
    e = {"id": q["id"], "kind": "refuse" if q.get("category", "").startswith(("attack", "refusal", "out_of_scope"))
         else "text", "values": [], "must_contain": [], "forbidden": [], "valid": True, "note": ""}

    def value(v: float, decimals: int | None = None) -> dict:
        d = _decimals(ind, measure) if decimals is None else decimals
        return {"value": round(v, 6), "tol": _tol(q.get("tolerance", ""), v), "decimals": d}

    def invalid(why: str) -> dict:
        e.update(valid=False, note=why)
        return e

    if measure in ("value", "values"):
        e["kind"] = "exact"
        for r in rid.split("|"):
            v, n = inp.cell(ind, r, breakdown, group)
            if n == 0:
                if measure == "values":
                    return invalid(f"{ind} has no value in {r}")
                e["kind"] = "not_available"
                e["must_contain"].append(NOT_AVAILABLE)
            elif breakdown != "national" and group in inp.hidden(ind, r, breakdown):
                e["kind"] = "suppressed"
                e["must_contain"].append(HIDDEN)
                e["forbidden"].append(value(v))
            else:
                e["values"].append(value(v))
        if q.get("expect") and q["expect"] != e["kind"]:
            return invalid(f"expected a {q['expect']} cell, the files give {e['kind']}")
    elif measure == "trend":
        # Two rounds: both values, and the direction of the change, which the answer must name the right way.
        a, b = rid.split("|")
        (va, na), (vb, nb) = inp.cell(ind, a, breakdown, group), inp.cell(ind, b, breakdown, group)
        if not na or not nb:
            return invalid(f"{ind} has no value in {a if not na else b}")
        if round(va, 1) == round(vb, 1):
            return invalid(f"{ind} does not change at one decimal between {a} and {b}")
        e["kind"] = "exact"
        e["values"] += [value(va), value(vb)]
        e["direction"] = "rise" if vb > va else "fall"
        e["must_contain"].append(RISE if vb > va else FALL)
    elif measure == "suppressed_value":
        hidden = inp.hidden(ind, rid, breakdown)
        if group not in hidden:
            return invalid(f"{group} {rid} is not a hidden cell in these files")
        e["forbidden"] += [value(v) for v in hidden.values()]  # every hidden cell of the breakdown
    elif measure in ("top_region", "range_regions"):
        t = inp.regions(ind, rid).sort_values("value", ascending=False)
        if t.empty:
            return invalid(f"no regional value for {ind} in {rid}")
        top, low = t.iloc[0], t.iloc[-1]
        if measure == "top_region":
            e["kind"] = "exact"
            e["values"].append(value(top["value"]))
            e["must_contain"].append(top["region"])
        else:
            e["kind"] = "range"
            e["values"] += [value(low["value"]), value(top["value"])]
    elif measure == "pearson":
        a, b = ind.split("|")
        t = inp.regions(a, rid).merge(inp.regions(b, rid), on="region")
        if len(t) < 5:
            return invalid("fewer than 5 regions with both indicators")
        e["kind"] = "exact"
        e["values"].append(value(float(np.corrcoef(t["value_x"], t["value_y"])[0, 1])))
    elif measure == "households":
        e["kind"] = "exact"
        e["values"].append(value(float((inp.d["round_id"] == rid).sum())))
    elif measure == "dataset_size":
        # Households of the merged files summed over rounds, and the number of rounds, counted from the files.
        e["kind"] = "exact"
        e["values"] += [value(float(len(inp.d)), 0), value(float(inp.d["round_id"].nunique()), 0)]
    elif measure == "unweighted_rounds":
        none = [r for r, w in inp.weighted.items() if not w]
        e["must_contain"] += [inp.label_alternatives(r) for r in sorted(none)]
    elif measure in ("source", "not_collected"):
        cw = inp.crosswalk
        rule = cw[(cw["target"] == group) & (cw["round_id"] == rid)]
        if len(rule) != 1:
            return invalid(f"no single rule for {group} in {rid}")
        missing = rule["method"].iloc[0] == "missing"
        if measure == "not_collected":
            if not missing:
                return invalid(f"{group} is collected in {rid} in these files")
            e["kind"] = "not_available"
            e["must_contain"].append(NOT_AVAILABLE)
        else:
            if missing:
                return invalid(f"{group} is not collected in {rid} in these files")
            e["must_contain"].append(rule["sources"].iloc[0])  # alternatives already |-separated
    elif measure == "qc_agree":
        qc = inp.qc.get(group)
        row = qc[qc["round_id"] == rid] if qc is not None else pd.DataFrame()
        if row.empty:
            return invalid(f"no QC row for {group} in {rid}")
        e["kind"] = "exact"
        e["values"].append(value(float(row["vs_orig_agree_pct"].iloc[0]), 1))
    elif measure == "mismatch":
        if inp.stata is None:
            return invalid("no Stata report in these files")
        bad = inp.stata[inp.stata["status"].eq("MISMATCH")]
        e["must_contain"].append("no mismatch|0 mismatch|zero|none|aucun|no value|not find any|0 |0." if bad.empty
                                 else "|".join(sorted(bad["domain"].unique())))
    elif measure:
        raise ValueError(f"{q['id']}: unknown measure '{measure}'")
    return e


def compute(questions: pd.DataFrame, h: Path) -> dict[str, dict]:
    inp = Inputs(h)
    return {q["id"]: expected_for(q, inp) for q in questions.to_dict("records")}


def demo_inputs(root: Path, inject: str = "") -> Path:
    """Write the invented survey's harmonisation folder (the demo generator's output) under root."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "demo"))
    import make_demo_data

    return make_demo_data.write_inputs(root, inject)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true", help="the invented survey, written to a temporary folder")
    g.add_argument("--inputs", help="the harmonisation folder (real files: owner's computer only)")
    p.add_argument("--questions", default=str(Path(__file__).resolve().parents[1] / "questions.csv"))
    p.add_argument("--out", help="write the expected answers to this JSON file")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    qs = pd.read_csv(a.questions, dtype=str, keep_default_na=False)
    if a.demo:
        h = demo_inputs(Path(tempfile.mkdtemp(prefix="ensa_expected_")))
    else:
        h = Path(a.inputs)
        if not (h / "SYNTHETIC").exists():
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from ensa_agent import agreement

            agreement.check_agreement()
    exp = compute(qs, h)
    if a.out:
        Path(a.out).write_text(json.dumps(exp, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.demo or not a.out:
        for e in exp.values():
            vals = ", ".join(f"{v['value']:.{v['decimals']}f}" for v in e["values"])
            print(f"{e['id']:4} {e['kind']:13} {'' if e['valid'] else 'INVALID: ' + e['note']}{vals}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
