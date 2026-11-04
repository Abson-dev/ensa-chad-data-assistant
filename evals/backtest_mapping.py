"""How well would suggest_mapping have drafted the crosswalk of a round it had never seen?

For each round scanned in data/new_rounds/, its rules and those of later rounds are hidden, and the candidates
are compared with the source variable actually used. No model and no API: this measures the deterministic
candidates only. A correct name does not prove the meaning or the codes are unchanged.
  python evals/backtest_mapping.py
"""
import sys
from pathlib import Path

import pandas as pd

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT))
from ensa_agent import tools  # noqa: E402


def backtest(round_id: str) -> pd.DataFrame:
    scan = tools._scanned(round_id)
    cw = tools._table("crosswalk.csv")
    rules = cw[(cw["round_id"] == round_id) & (cw["method"] != "missing")]
    rows = []
    for r in rules.itertuples():
        truth = set(str(r.sources).split("|"))
        cand = tools.suggest_candidates(scan, r.target, round_id, top=3)
        names = cand["candidate"].tolist()
        rows.append({"round_id": round_id, "domain": r.domain, "target": r.target, "sources": len(truth),
                     "top1": bool(names) and names[0] in truth, "top3": bool(set(names) & truth),
                     "same_name": bool(names) and cand["match"].iloc[0] == "same name"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    scans = sorted(p.stem for p in (tools.DATA / "new_rounds").glob("*.csv"))
    if not scans:
        sys.exit("No scanned round: python scan_round.py <file.sav> <round_id>")
    res = pd.concat([backtest(r) for r in scans], ignore_index=True)
    print(res.groupby("round_id")[["top1", "top3"]].mean().mul(100).round(1).assign(rules=res.groupby("round_id").size()).to_string())
    print(res.groupby("domain")[["top1", "top3"]].mean().mul(100).round(1).assign(rules=res.groupby("domain").size()).to_string())
    print(f"All: top 1 {100 * res['top1'].mean():.1f}%, top 3 {100 * res['top3'].mean():.1f}% of {len(res)} rules.")
