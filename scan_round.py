"""Scan the metadata of a new round for the agent's suggest_mapping tool. No data rows are read.

Runs in the pipeline environment (ensa-chad), which has pyreadstat:
  python scan_round.py "path/to/new_round.sav" 2026-02

Writes data/new_rounds/<round_id>.csv: variable name, question label and type only. Code lists are left out
because they can name villages or enumerators.
"""
import csv
import re
import sys
from pathlib import Path

import pyreadstat

OUT = Path(__file__).resolve().parent / "data" / "new_rounds"


def main(path: str, round_id: str) -> None:
    if not re.fullmatch(r"\d{4}-\d{2}", round_id):
        sys.exit("The round id must look like 2026-02.")
    _, meta = pyreadstat.read_sav(path, metadataonly=True)
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"{round_id}.csv"
    with open(target, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["variable", "label", "type"])
        for name in meta.column_names:
            label = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", meta.column_names_to_labels.get(name) or "")).strip()
            w.writerow([name, label, meta.readstat_variable_types.get(name, "")])
    print(f"{len(meta.column_names)} variables written to {target}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
