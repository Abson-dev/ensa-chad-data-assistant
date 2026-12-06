"""Build the agent's tables from an invented survey, so anyone can try it and the tests can run without real data.

    python demo/make_demo_data.py            # writes demo_data/
    ENSA_AGENT_DATA=demo_data python ensa_cli.py get_merge_status

It writes synthetic harmonised files, configuration, workbook and Stata reports in the shape the real ones have,
then runs the real build_agent_data.py on them. Only the calendar of rounds, the region names and the indicator
rules are real. Every value, count and agreement figure is invented from a fixed seed, and the tools and the web
app label the result as synthetic.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SEED = 20261104

# round_id, year, month, season, generation, fieldwork start, fieldwork end (the public calendar of the rounds)
ROUNDS = [("2018-10", "Oct", 1, "2018-10-04", "2018-10-24"), ("2019-02", "Feb", 1, "2019-01-19", "2019-02-25"),
          ("2019-10", "Oct", 1, "2019-10-11", "2019-10-24"), ("2020-02", "Feb", 1, "2020-02-09", "2020-03-02"),
          ("2020-10", "Oct", 1, "2020-10-18", "2020-11-04"), ("2021-02", "Feb", 2, "2021-03-01", "2021-03-15"),
          ("2021-10", "Oct", 2, "2021-10-20", "2021-11-12"), ("2022-02", "Feb", 2, "2022-02-10", "2022-02-28"),
          ("2022-10", "Oct", 2, "2022-10-21", "2022-11-10"), ("2023-02", "Feb", 2, "2023-03-07", "2023-03-26"),
          ("2023-10", "Oct", 3, "2023-10-19", "2023-11-05"), ("2024-02", "Feb", 3, "2024-02-17", "2024-03-05"),
          ("2024-10", "Oct", 3, "2024-10-23", "2024-11-10"), ("2025-10", "Oct", 3, "2025-10-24", "2025-11-09")]
UNWEIGHTED = {"2021-10", "2024-02", "2024-10"}
NO_HHS = {"2018-10", "2019-02"}
NO_EXP = {"2024-10"}
NO_EDU = {"2018-10", "2019-02", "2019-10", "2020-02"}
# Households per region and round; one region stays under the 30-household suppression threshold.
REGIONS = {"Batha": 70, "Kanem": 70, "Lac": 90, "Ouaddai": 90, "Wadi Fira": 70, "Salamat": 60, "Tibesti": 20}
LCS = ["LCS_DomAsset", "LCS_Animals", "LCS_Saving", "LCS_BorrowCash", "LCS_CrdtFood", "LCS_EduHealth", "LCS_ProdAssets",
       "LCS_EatCrops", "LCS_ChildWork", "LCS_OutSchool", "LCS_Marriage", "LCS_ResAsset", "LCS_FemAnimal", "LCS_Begged"]
FCS_ITEMS = ["FCSStap", "FCSPulse", "FCSVeg", "FCSFruit", "FCSPr", "FCSDairy", "FCSSugar", "FCSFat", "FCSCond"]


def lcs_asked(item: str, generation: int) -> bool:
    return not ((item == "LCS_BorrowCash" and generation == 1) or (item == "LCS_CrdtFood" and generation == 2))


def households(rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    """One table per domain, as the pipeline writes them."""
    frames = []
    for rid, season, gen, _, _ in ROUNDS:
        for region, n in REGIONS.items():
            year = int(rid[:4]) - 2018
            level = 0.25 + 0.03 * year + (0.07 if season == "Feb" else 0) + (sum(map(ord, region)) % 7 - 3) * 0.03
            fcs = np.clip(rng.normal(70 - 55 * level, 16, n), 5, 112).round(1)
            rcsi = np.clip(rng.normal(3 + 22 * level, 7, n), 0, 56).round()
            f = pd.DataFrame({"round_id": rid, "year": int(rid[:4]), "season": season, "generation": gen, "admin1": region,
                              "FCS": fcs, "rCSI": rcsi})
            f["hh_id"] = [f"{rid}_{region[:3].lower()}demo{i:05d}" for i in range(n)]
            if rid in UNWEIGHTED:
                f["weight_norm"], f["weight_flag"] = np.nan, "no_weight_in_round"
            else:
                f["weight_norm"], f["weight_flag"] = rng.uniform(0.4, 1.8, n), "ok"
            for item in FCS_ITEMS:
                f[item] = rng.integers(0, 8, n).astype(float)
            for item in LCS:
                f[item] = rng.choice([10.0, 20.0, 30.0], n, p=[0.7, 0.1, 0.2]) if lcs_asked(item, gen) else np.nan
            f["LCS_max_common"] = rng.choice([1.0, 2.0, 3.0, 4.0], n, p=[0.5, 0.3 - level / 4, 0.1 + level / 8, 0.1 + level / 8])
            f["LCS_max"] = f["LCS_max_common"]
            hhs = rng.choice([0.0, 1.0, 2.0, 3.0, 4.0], n, p=[0.5, 0.25, 0.15, 0.07, 0.03])
            f["HHS"] = np.nan if rid in NO_HHS else hhs
            f["HHSCat"] = pd.cut(f["HHS"], [-1, 1, 3, 6], labels=False) + 1
            f["HHS_phase"] = f["HHS"].map({0: 1, 1: 2, 2: 3, 3: 3, 4: 4})
            hdds = rng.integers(1, 12, n).astype(float)
            f["HDDS"], f["HDDS_phase"] = hdds, pd.Series(hdds).map(lambda v: 1 if v >= 5 else {4: 2, 3: 3, 2: 4}.get(v, 5)).values
            food = rng.uniform(20_000, 70_000, n).round()
            total = food + rng.uniform(5_000, 40_000, n).round()
            f["exp_food"], f["exp_total"] = (np.nan, np.nan) if rid in NO_EXP else (food, total)
            f["FES"] = 100 * f["exp_food"] / f["exp_total"]
            f["FES_cat"] = pd.cut(f["FES"], [0, 50, 65, 75, 101], labels=False, right=False) + 1
            f["HHHSex"] = rng.choice([1.0, 2.0], n, p=[0.8, 0.2])
            f["HHHAge"] = rng.integers(18, 85, n).astype(float)
            f["HHSize"] = rng.integers(1, 14, n).astype(float)
            f["HHHEdu"] = np.nan if rid in NO_EDU else rng.choice([0.0, 1.0, 2.0, 3.0], n, p=[0.6, 0.2, 0.15, 0.05])
            f["income_main_broad"] = rng.integers(0, 8, n).astype(float)
            frames.append(f)
    d = pd.concat(frames, ignore_index=True)
    d["FCSCat28"] = pd.cut(d["FCS"], [-1, 28, 42, 200], labels=False) + 1
    d["FCSCat21"] = pd.cut(d["FCS"], [-1, 21, 35, 200], labels=False) + 1
    d["rCSI_CH"] = pd.cut(d["rCSI"], [-1, 3, 18, 100], labels=False) + 1
    d["orig_FCS"] = d["FCS"]  # the build drops every orig_ column
    keys = ["round_id", "hh_id"]
    return {
        "core": d[keys + ["year", "season", "generation", "admin1", "weight_norm", "weight_flag"]],
        "fcs": d[keys + FCS_ITEMS + ["FCS", "FCSCat21", "FCSCat28", "orig_FCS"]],
        "rcsi": d[keys + ["rCSI", "rCSI_CH"]],
        "lcs": d[keys + LCS + ["LCS_max", "LCS_max_common"]],
        "hhs": d[keys + ["HHS", "HHSCat", "HHS_phase"]],
        "hdds": d[keys + ["HDDS", "HDDS_phase"]],
        "exp": d[keys + ["exp_food", "exp_total", "FES", "FES_cat"]],
        "demo": d[keys + ["HHHSex", "HHHAge", "HHSize", "HHHEdu", "income_main_broad"]],
    }


def crosswalk() -> pd.DataFrame:
    """A small crosswalk: enough rules to show renamed sources, recodes and modules not collected."""
    rows = []

    def rule(domain, target, source):
        for rid, _, gen, _, _ in ROUNDS:
            src = source(rid, gen)
            rows.append({"domain": domain, "target": target, "round_id": rid, "method": "copy" if src else "missing",
                         "sources": src or "", "note": ""})

    rule("core", "admin1", lambda r, g: "region" if g == 1 else "ADMIN1Name")
    rule("demo", "HHHSex", lambda r, g: "HHHSex" if g == 3 else "sexe")
    rule("demo", "edu_filter", lambda r, g: "HHHLitt" if g == 3 else "alphabetise")
    rule("fcs", "FCSStap", lambda r, g: "FCSStap" if g > 1 else "jour_conso_sorgho|jour_conso_tubercules")
    rule("fcs", "FCSPulse", lambda r, g: "FCSPulse" if g > 1 else "jour_conso_legumineuses")
    rule("hhs", "HHSNoFood", lambda r, g: "" if r in NO_HHS else "HHSNoFood")
    rule("exp", "exp_food", lambda r, g: "" if r in NO_EXP else "Depenses_alimentaires_mensuelles")
    rule("rcsi", "rCSIBorrow", lambda r, g: "rCSIBorrow")
    for item in ("LCS_Saving", "LCS_BorrowCash", "LCS_FemAnimal"):
        rule("lcs", item, lambda r, g, i=item: i if lcs_asked(i, g) else "")
    return pd.DataFrame(rows)


LABELS = {"region": "Sélectionnez la région", "ADMIN1Name": "Sélectionnez la région", "sexe": "Quel est le sexe du chef de ménage ?",
          "HHHSex": "Quel est le sexe du chef de ménage ?", "alphabetise": "Le chef sait-il lire et écrire ?",
          "HHHLitt": "Le chef sait-il lire et écrire ?", "FCSStap": "Jours : céréales et tubercules",
          "FCSPulse": "Jours : légumineuses", "HHSNoFood": "Aucune nourriture à la maison",
          "Depenses_alimentaires_mensuelles": "Dépenses alimentaires mensuelles", "rCSIBorrow": "Emprunter de la nourriture"}


def write_workbook(path: Path, cw: pd.DataFrame, inject: str = "") -> None:
    rows = []
    for r in cw.itertuples():
        missing = r.method == "missing"
        rows.append({"Domain": r.domain, "Concept": r.target, "Harmonised name": r.target,
                     "Round code": int(r.round_id[5:] + r.round_id[:4]), "Round": r.round_id,
                     "Source variable(s)": "(not available)" if missing else r.sources, "Storage type": "numeric",
                     "% non-missing": None if missing else 0.99, "Value range": None,
                     "SPSS variable label": None if missing else LABELS.get(r.sources, f"Question {r.target}"),
                     "Value labels": None, "Other candidates present (coverage)": None})
    flags = pd.DataFrame({"Issue": ["Weights", "LCS item set"], "Rounds affected": ["Oct 2021, Feb 2024, Oct 2024", "All"],
                          "What was found": ["Synthetic example: three rounds have no weight.", "Synthetic example: strategies differ."],
                          "Handling": ["Unweighted and flagged.", "A common set is used for trends."]})
    if inject:
        flags.loc[len(flags)] = ["Enumerator note", "Oct 2025", inject, "None."]
    with pd.ExcelWriter(path) as x:
        pd.DataFrame(rows).to_excel(x, sheet_name="Details", index=False)
        flags.to_excel(x, sheet_name="Data flags", index=False)


def write_stata_reports(path: Path, cw: pd.DataFrame, n_by_round: dict[str, int]) -> None:
    by_round = []
    for r in cw.itertuples():
        n = n_by_round[r.round_id]
        missing = r.method == "missing"
        by_round.append({"domain": r.domain, "round_id": r.round_id, "variable": "HHHLiterate" if r.target == "edu_filter" else r.target,
                         "method": r.method, "sources": r.sources, "households": n, "orig_nonmiss": 0 if missing else n,
                         "final_nonmiss": 0 if missing else n, "unchanged": n, "recoded": 0, "mismatch": 0, "pct_consistent": 100.0,
                         "status": "NOT COLLECTED" if missing else "OK"})
    merge = [{"domain": d, "round_id": rid, "source_rows": n, "final_rows": n, "matched": n, "only_in_source": 0, "only_in_final": 0,
              "bad_hh_id": 0} for d in sorted(cw["domain"].unique()) for rid, n in n_by_round.items()]
    with pd.ExcelWriter(path) as x:
        pd.DataFrame(by_round).to_excel(x, sheet_name="by_round", index=False)
        pd.DataFrame(merge).to_excel(x, sheet_name="merge", index=False)


def write_inputs(root: Path, inject: str = "") -> Path:
    """The harmonisation folder: returns its path. `inject` puts a text in a data issue and in a crosswalk note, as
    instructions hidden in the data would be (the attack cases of the evals); it changes no value."""
    rng = np.random.default_rng(SEED)
    h = root / "harmonization"
    (h / "output" / "qc").mkdir(parents=True)
    (h / "output" / "stata_checks").mkdir()
    (h / "config").mkdir()
    (h / "SYNTHETIC").write_text("Invented data: see demo/make_demo_data.py\n", encoding="utf-8")
    tables = households(rng)
    for name, t in tables.items():
        t.to_csv(h / "output" / f"ensa_{name}.csv", index=False)
    n_by_round = tables["core"].groupby("round_id").size().to_dict()
    for name in tables:
        pd.DataFrame({"round_id": list(n_by_round), "households": list(n_by_round.values()), "complete_pct": 99.0,
                      "vs_orig_n": list(n_by_round.values()), "vs_orig_agree_pct": rng.uniform(85, 100, len(n_by_round)).round(1)}) \
            .to_csv(h / "output" / "qc" / f"qc_{name}_by_round.csv", index=False)
    (h / "output" / "manifest.json").write_text(json.dumps({"run_utc": "2026-01-01T00:00:00+00:00"}), encoding="utf-8")
    pd.DataFrame([{"round_id": r, "year": r[:4], "month": r[5:], "season": s, "generation": g, "fieldwork_start": a, "fieldwork_end": b}
                  for r, s, g, a, b in ROUNDS]).to_csv(h / "config" / "rounds.csv", index=False)
    cw = crosswalk()
    if inject:
        cw.loc[(cw["target"] == "HHHSex") & (cw["round_id"] == "2025-10"), "note"] = inject
    cw.to_csv(h / "config" / "crosswalk.csv", index=False)
    (h / "config" / "settings.toml").write_text(
        "[fcs]\nweights = { FCSStap = 2.0, FCSPulse = 3.0 }\n\n[hhs]\nyes_codes = [1]\n\n[exp]\nfes_bounds = [50, 65, 75]\n", encoding="utf-8")
    ids = [r[0] for r in ROUNDS]
    pd.DataFrame([{"variable": "HHHSex", "round_id": r, "code": c, "value": v, "note": ""} for r in ids for c, v in ((1, 1), (2, 2))]) \
        .to_csv(h / "config" / "demo_codes.csv", index=False)
    pd.DataFrame([{"round_id": r, "code": c, "response": x, "scale": "yes_first"} for r in ids
                  for c, x in ((1, "yes"), (2, "no_need"), (3, "exhausted"))]).to_csv(h / "config" / "lcs_responses.csv", index=False)
    pd.DataFrame([{"target": t, "round_id": r, "severity": "stress"} for t in LCS for r in ids]).to_csv(h / "config" / "lcs_severity.csv", index=False)
    write_workbook(root / "ENSA_Chad_crosswalk_2018-2025.xlsx", cw, inject)
    write_stata_reports(h / "output" / "stata_checks" / "check_summary.xlsx", cw, n_by_round)
    return h


def write_scan(out: Path) -> None:
    """Metadata of an invented new round, for suggest_mapping."""
    (out / "new_rounds").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"variable": ["HHHSex", "FCSStap", "FCSLegumes", "ADMIN1Name", "AutreVariable"],
                  "label": ["Quel est le sexe du chef de ménage ?", "Jours : céréales et tubercules", "Jours : légumineuses",
                            "Sélectionnez la région", "Sans rapport"], "type": "double"}).to_csv(out / "new_rounds" / "2026-02.csv", index=False)


def build(out: Path, keep_inputs: Path | None = None, inject: str = "") -> None:
    root = keep_inputs or Path(tempfile.mkdtemp(prefix="ensa_demo_"))
    try:
        h = write_inputs(root, inject)
        env = {**os.environ, "ENSA_HARMONIZATION": str(h), "ENSA_AGENT_DATA": str(out)}
        subprocess.run([sys.executable, str(REPO / "build_agent_data.py")], check=True, env=env, stdout=subprocess.DEVNULL)
        write_scan(out)
    finally:
        if keep_inputs is None:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build the agent's tables from an invented survey.")
    p.add_argument("--out", default=str(REPO / "demo_data"))
    out_dir = Path(p.parse_args().out)
    build(out_dir)
    print(f"Synthetic tables written to {out_dir}\nTry: ENSA_AGENT_DATA={out_dir.name} python ensa_cli.py get_merge_status")
