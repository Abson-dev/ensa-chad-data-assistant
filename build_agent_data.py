"""Build the aggregate-only tables the ENSA agent is allowed to read.

This is the ONLY step that touches household data. It reads the harmonised
files in the harmonisation repository's output/, computes every indicator of ensa_agent/indicators.py by
round, region and sex of the household head, hides cells under
MIN_CELL households and, with them, the cells that would let a reader work
them out from the national value (ensa_agent/masking.py, rule in limits.json),
and writes small tables to data/. The agent's
tools read data/ only, so no household record is ever sent to the API.

Run after the pipeline (set ENSA_HARMONIZATION if that repository is not in ../harmonization):
    python build_agent_data.py
    python build_agent_data.py --purge     # delete the real tables, for example when the agreement ends

Building from real data needs a valid data-sharing agreement in agreement.local.json (see ensa_agent/agreement.py).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# The harmonisation repository, with its outputs; by default a folder next to this one.
ROOT = Path(os.environ.get("ENSA_HARMONIZATION", HERE.parent / "harmonization")).resolve()
sys.path.insert(0, str(HERE))
from ensa_agent import agreement, masking  # noqa: E402
from ensa_agent.indicators import INDICATORS, weighted_median  # noqa: E402

OUT = ROOT / "output"
DATA = Path(os.environ.get("ENSA_AGENT_DATA", HERE / "data")).resolve()
# The small-cell rule (provisional): limits.json, "small_cells". 30 households is the rule of the Shiny app and the Word report.
SMALL_CELLS = masking.settings(json.loads((HERE / "limits.json").read_text(encoding="utf-8")))
MIN_CELL = SMALL_CELLS["min_households"]
DOMAINS = ["core", "fcs", "rcsi", "lcs", "hhs", "hdds", "exp", "demo"]


def load() -> pd.DataFrame:
    missing = [d for d in DOMAINS if not (OUT / f"ensa_{d}.csv").exists()]
    if missing:
        sys.exit(f"Harmonised files missing in {OUT}: {missing}. Run: python run_harmonize.py")
    d = pd.read_csv(OUT / "ensa_core.csv", encoding="utf-8",
                    usecols=["round_id", "hh_id", "year", "season", "generation", "admin1",
                             "weight_norm", "weight_flag"])
    for dom in DOMAINS[1:]:
        x = pd.read_csv(OUT / f"ensa_{dom}.csv")
        x = x.drop(columns=[c for c in x.columns if c.startswith("orig_")])
        d = d.merge(x, on=["round_id", "hh_id"], how="inner", validate="one_to_one")
    # Analysis weight as in the report: normalised weight in rounds that have one, else 1.
    weighted = d.groupby("round_id")["weight_flag"].transform(lambda s: (s == "ok").any())
    d["w"] = np.where(weighted, d["weight_norm"], 1.0)
    d["weighted"] = weighted
    d["head_sex"] = d["HHHSex"].map({1: "Male-headed", 2: "Female-headed"})
    d["national"] = "Chad"
    return d


def aggregate(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    breakdowns = {"national": "national", "region": "admin1", "head_sex": "head_sex"}
    for ind in INDICATORS:
        v = ind.func(d).astype(float)
        frame = pd.DataFrame({"round_id": d["round_id"], "v": v, "w": d["w"], "weighted": d["weighted"],
                              **{b: d[c] for b, c in breakdowns.items()}})
        for b in breakdowns:
            for (rid, grp), g in frame.dropna(subset=[b]).groupby(["round_id", b], sort=True):
                ok = g["v"].notna() & g["w"].notna()
                n = int(ok.sum())
                if n == 0:
                    value = np.nan
                elif ind.stat == "median":
                    value = weighted_median(g["v"].to_numpy(), g["w"].to_numpy())
                else:
                    value = float(np.average(g.loc[ok, "v"], weights=g.loc[ok, "w"])) if g.loc[ok, "w"].sum() > 0 \
                        else np.nan
                    if ind.stat == "share" and not np.isnan(value):
                        value *= 100
                # Primary suppression here; masking.protect adds the complementary cells and empties them all.
                suppressed = b != "national" and 0 < n < MIN_CELL
                rows.append({"round_id": rid, "breakdown": b, "group": grp, "indicator": ind.id,
                             "value": value, "n": n, "weighted": bool(g["weighted"].iloc[0]), "suppressed": suppressed})
    return pd.DataFrame(rows)


def rounds_table(d: pd.DataFrame) -> pd.DataFrame:
    cfg = pd.read_csv(ROOT / "config" / "rounds.csv", dtype=str)
    r = d.groupby("round_id").agg(households=("hh_id", "size"), weighted=("weighted", "first")).reset_index()
    r = cfg[["round_id", "year", "season", "generation", "fieldwork_start", "fieldwork_end"]].merge(r, on="round_id")
    r["round"] = r["season"] + " " + r["year"]
    return r[["round_id", "round", "season", "year", "generation", "households", "weighted",
              "fieldwork_start", "fieldwork_end"]]


def merge_metadata() -> dict:
    """Tables behind the merge questions: recodes, the variable inventory and the Stata check. No household data."""
    cfg = ROOT / "config"
    shutil.copy(cfg / "crosswalk.csv", DATA / "crosswalk.csv")
    shutil.copy(cfg / "settings.toml", DATA / "settings.toml")
    for name in ("demo_codes", "lcs_responses", "lcs_severity"):
        shutil.copy(cfg / f"{name}.csv", DATA / f"recode_{name}.csv")

    wb = ROOT.parent / "ENSA_Chad_crosswalk_2018-2025.xlsx"
    if not wb.exists():
        raise FileNotFoundError(f"{wb} not found: the merge tools need it.")
    det = pd.read_excel(wb, sheet_name="Details")
    det.columns = ["domain", "concept", "harm", "round_code", "round", "source", "type", "coverage", "range", "label",
                   "value_labels", "candidates"]
    code = det["round_code"].astype(int).astype(str).str.zfill(6)
    det["round_id"] = code.str[2:] + "-" + code.str[:2]
    det["label"] = det["label"].astype("string").str.replace(r"<[^>]+>", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    det["coverage"] = (det["coverage"] * 100).round(1)
    # Variable names and question labels only: no value range or code list (they can name villages or enumerators).
    det = det[det["source"] != "(not available)"]
    det[["domain", "concept", "harm", "round_id", "source", "coverage", "label"]].to_csv(DATA / "variable_details.csv", index=False)

    src = OUT / "stata_checks" / "check_summary.xlsx"
    info = {"stata_checked_at": None}
    if src.exists():
        # The by-round and merge sheets hold counts only; household identifiers are in the per-domain mismatch sheets.
        pd.read_excel(src, sheet_name="by_round").to_csv(DATA / "stata_by_round.csv", index=False)
        pd.read_excel(src, sheet_name="merge").to_csv(DATA / "stata_merge.csv", index=False)
        info["stata_checked_at"] = datetime.fromtimestamp(src.stat().st_mtime, UTC).isoformat(timespec="seconds")
    else:
        raise FileNotFoundError(f"{src} not found: run stata/00_run_all.do first.")
    return info


def main() -> None:
    if "--purge" in sys.argv:
        raise SystemExit(f"{DATA} holds synthetic tables: nothing to purge." if agreement.is_synthetic(DATA)
                         else f"Deleted {agreement.purge(DATA)} entries of real tables in {DATA}.")
    if not (ROOT / "SYNTHETIC").exists():
        try:
            agreement.check_agreement()
        except agreement.AgreementError as e:
            raise SystemExit(str(e)) from None
    (DATA / "qc").mkdir(parents=True, exist_ok=True)
    (DATA / "new_rounds").mkdir(exist_ok=True)
    if "--metadata-only" in sys.argv:
        info = merge_metadata()
        meta = json.loads((DATA / "build_info.json").read_text(encoding="utf-8"))
        (DATA / "build_info.json").write_text(json.dumps({**meta, **info}, indent=2), encoding="utf-8")
        print(f"Merge metadata written to {DATA}")
        return
    d = load()

    rounds = rounds_table(d)
    catalog = pd.DataFrame([{"indicator": i.id, "domain": i.domain, "label": i.label, "stat": i.stat, "unit": i.unit,
                             "definition": i.definition} for i in INDICATORS])
    raw = aggregate(d)
    agg = masking.protect(raw, catalog, SMALL_CELLS)
    agg = agg.merge(rounds[["round_id", "round"]], on="round_id", how="left")
    agg = agg[["round_id", "round", "breakdown", "group", "indicator", "value", "n", "weighted", "suppressed", "reason"]]
    agg.to_csv(DATA / "indicators.csv", index=False, float_format="%.4f")
    rounds.to_csv(DATA / "rounds.csv", index=False)
    catalog.to_csv(DATA / "indicator_catalog.csv", index=False)

    # Metadata and QC (no household data): merge tables, QC by round, documented data issues.
    merge_info = merge_metadata()
    for f in (OUT / "qc").glob("qc_*_by_round.csv"):
        shutil.copy(f, DATA / "qc" / f.name)
    wb = ROOT.parent / "ENSA_Chad_crosswalk_2018-2025.xlsx"
    if wb.exists():
        flags = pd.read_excel(wb, sheet_name="Data flags")
        flags.columns = ["issue", "rounds", "found", "handling"]
        flags.to_csv(DATA / "data_issues.csv", index=False)
    else:
        print(f"warning: {wb.name} not found; data_issues.csv not written")

    src = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    meta = {"built_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "min_cell": MIN_CELL, "small_cells": SMALL_CELLS,
            "pipeline_run": src.get("run_utc"), "synthetic": (ROOT / "SYNTHETIC").exists(),
            "households": int(len(d)), "rounds": int(rounds.shape[0]), "indicators": len(INDICATORS), **merge_info}
    (DATA / "build_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    small = int(raw["suppressed"].sum())
    extra = int(agg["suppressed"].sum()) - small
    print(f"Agent data written to {DATA}\n  {len(INDICATORS)} indicators, {len(agg):,} cells "
          f"({small:,} hidden: under {MIN_CELL} households; {extra:,} more hidden to protect them)")


if __name__ == "__main__":
    main()
