"""Where an answer and a published table or chart come from, shown under each of them.

Names, dates, hashes and versions only, never a value of the data:
- the tables used: the tool and its arguments, and the rounds each covers;
- the version of the data: demo or real, when the tables were built, the pipeline run and the Stata check they come
  from (build_info.json), and a fingerprint of the table files (SHA-256), which changes whenever any of them does;
- the version of the assistant: the package version and the git commit checked out;
- when the question searched the reference documents, the version of their index: build date, fingerprint of the
  manifest rows indexed, documents and passages (documents.info).
The caveats of each table (unweighted rounds, hidden cells, seasons) travel with it apart (tools.caveats).
"""
from __future__ import annotations

import hashlib
import json
import tomllib
from functools import cache
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
# The files of data/ the tools read. Scans of new rounds (new_rounds/) are metadata of files not yet merged.
TABLE_FILES = ("*.csv", "qc/*.csv", "settings.toml", "build_info.json")
ROUND_ARGS = ("round_id", "rounds", "round_a", "round_b", "new_round")


@cache
def assistant() -> dict:
    """The version of the package and the git commit of this checkout ("unknown" outside a clone)."""
    try:
        version = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        version = "unknown"
    return {"version": version, "commit": commit()}


def commit(git: Path = REPO / ".git") -> str:
    """The commit checked out, read from the .git folder without running git."""
    try:
        if git.is_file():  # a worktree or submodule: "gitdir: <path>"
            git = (git.parent / git.read_text(encoding="utf-8").split(":", 1)[1].strip()).resolve()
        common = git
        if (git / "commondir").exists():
            common = (git / (git / "commondir").read_text(encoding="utf-8").strip()).resolve()
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head[:7]
        ref = head.split(":", 1)[1].strip()
        for folder in (git, common):
            if (folder / ref).exists():
                return (folder / ref).read_text(encoding="utf-8").strip()[:7]
        for line in (common / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + ref):
                return line.split()[0][:7]
    except (OSError, IndexError):
        pass
    return "unknown"


@cache
def data(folder: Path) -> dict:
    """The version of the tables in folder: demo or real, build dates from build_info.json, and a fingerprint."""
    try:
        info = json.loads((folder / "build_info.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = {}
    h = hashlib.sha256()
    for pattern in TABLE_FILES:
        for f in sorted(folder.glob(pattern)):
            h.update(f.relative_to(folder).as_posix().encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return {"mode": ("demo" if info.get("synthetic") else "real") if info else "unknown",
            "built_at": info.get("built_at"), "pipeline_run": info.get("pipeline_run"),
            "stata_checked_at": info.get("stata_checked_at"), "fingerprint": h.hexdigest()[:12]}


def rounds(rows: pd.DataFrame, args: dict, labels: dict[str, str]) -> list[str]:
    """The rounds a table covers, as labels in survey order: those of its round column, else those of its arguments.
    labels: {round id: label}, in survey order."""
    if "round" in rows:
        found = set(rows["round"].dropna().astype(str))
    elif "round_id" in rows:
        found = {labels.get(r, r) for r in rows["round_id"].dropna().astype(str)}
    else:
        found = {labels.get(v.strip(), v.strip()) for k in ROUND_ARGS for v in str(args.get(k, "")).split(",") if v.strip()}
    order = list(labels.values())
    return [r for r in order if r in found] + sorted(found - set(order))


def span(labels: list[str]) -> str:
    """'Oct 2023, Oct 2025' for up to three rounds; 'Oct 2018 to Oct 2025 (14 rounds)' for more."""
    if len(labels) <= 3:
        return ", ".join(labels)
    return f"{labels[0]} to {labels[-1]} ({len(labels)} rounds)"


def _date(stamp: str | None) -> str:
    return (stamp or "unknown")[:10]


def line(p: dict) -> str:
    """The provenance as one line of text (ask.py; the web app builds the same line)."""
    parts = []
    if p.get("tables"):
        calls = [f"{t['tool']}({', '.join(f'{k}={v}' for k, v in t['args'].items())})" for t in p["tables"]]
        parts.append("Tables: " + "; ".join(calls))
    if p.get("rounds"):
        parts.append("Rounds: " + span(p["rounds"]))
    if d := p.get("data"):
        parts.append(f"Data: {d['mode']}, built {_date(d['built_at'])} from the pipeline run of {_date(d['pipeline_run'])}, "
                     f"Stata check {_date(d['stata_checked_at'])}, fingerprint {d['fingerprint']}")
    if "documents" in p:
        x = p["documents"]
        parts.append(f"Documents: index built {_date(x['built_at'])}, {x['documents']} documents, {x['passages']:,} passages, "
                     f"manifest {x['manifest_fingerprint']}" if x else "Documents: no index on this computer")
    a = p["assistant"]
    parts.append(f"Assistant: {a['version']}, commit {a['commit']}")
    return "Provenance. " + ". ".join(parts) + "."
