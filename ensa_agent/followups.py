"""Suggested follow-up questions, built by the server from the tool calls of an answer: no model call.

After an answer, the web app shows two or three questions the reader may ask next, each one the tools can answer:
the same indicator by region or by sex of the household head, the regions ranked in the latest round, the trend in
the region that ranked first, the same two rounds compared by another breakdown, a data question after a search of
the reference documents, or the documented issues of a variable after its trace. They are built from the tool names,
their arguments and labels of the result tables (the indicator's label, the round, the region that ranked first),
never from the model's text. A breakdown is suggested only when the tables hold values for it. No suggestion asks
for a cause, a forecast, a recommendation or a hidden value.

The questions take the language of the reader's question (English or French, by a simple count of common words).
"""
from __future__ import annotations

import re

import pandas as pd

from . import tools

MAX = 3

FR_WORDS = frozenset((
    "le", "la", "les", "l", "des", "du", "de", "d", "est", "sont", "quel", "quelle", "quels", "quelles", "comment",
    "combien", "pourquoi", "dans", "entre", "par", "pour", "sur", "au", "aux", "en", "une", "un", "et", "ou", "ont",
    "a-t-il", "a-t-elle", "selon", "chef", "ménage", "ménages", "région", "régions", "évolution", "évolué",
    "passage", "passages", "indicateur", "indicateurs", "consommation", "alimentaire"))
EN_WORDS = frozenset((
    "the", "a", "an", "what", "which", "how", "why", "is", "are", "was", "were", "in", "of", "by", "between", "and",
    "or", "for", "did", "does", "do", "has", "have", "head", "household", "households", "region", "regions",
    "change", "changed", "trend", "round", "rounds", "indicator", "indicators", "food", "consumption", "show"))
ACCENTS = re.compile(r"[éèêàùûôîçœ]", re.IGNORECASE)
PLACE_LINE = re.compile(r"^\s*\[[^\]\n]*\]\s*\n")

TEMPLATES = {
    "en": {
        "by_region": 'Show "{label}" by region across the rounds.',
        "by_sex": 'Show "{label}" by sex of the household head across the rounds.',
        "national": 'How did "{label}" change nationally across the rounds?',
        "rank": 'Which regions had the highest "{label}" in {round}?',
        "in_region": 'How did "{label}" change in {region} across the rounds?',
        "compare_sex": 'Compare "{label}" between {a} and {b} by sex of the household head.',
        "compare_region": 'Compare "{label}" between {a} and {b} by region.',
        "issues": "Which data issues were documented for {target}?",
        "merge": "What does the independent Stata check say about the merge, domain by domain?",
        "indicators": "Which indicators are available, with their definitions?",
    },
    "fr": {
        "by_region": "Montre « {label} » par région, sur l'ensemble des passages.",
        "by_sex": "Montre « {label} » selon le sexe du chef de ménage, sur l'ensemble des passages.",
        "national": "Comment a évolué « {label} » au niveau national, d'un passage à l'autre ?",
        "rank": "Quelles régions ont les valeurs les plus élevées de « {label} » en {round} ?",
        "in_region": "Comment a évolué « {label} » dans la région {region}, d'un passage à l'autre ?",
        "compare_sex": "Compare « {label} » entre {a} et {b} selon le sexe du chef de ménage.",
        "compare_region": "Compare « {label} » entre {a} et {b} par région.",
        "issues": "Quels problèmes de données sont documentés pour {target} ?",
        "merge": "Que dit la vérification Stata indépendante de la fusion, domaine par domaine ?",
        "indicators": "Quels indicateurs sont disponibles, avec leur définition ?",
    },
}

# A search of the reference documents on one of these subjects suggests the data on its usual indicator.
TOPICS = [(re.compile(r"\bfcs\b|food consumption|consommation alimentaire", re.IGNORECASE), "fcs_poor_borderline"),
          (re.compile(r"\brcsi\b|coping strateg|stratégies? d.adaptation", re.IGNORECASE), "rcsi_phase3"),
          (re.compile(r"\bhhs\b|hunger|\bfaim\b", re.IGNORECASE), "hhs_phase3"),
          (re.compile(r"\bhdds\b|dietary diversity|diversité alimentaire", re.IGNORECASE), "hdds_phase3"),
          (re.compile(r"\blcs\b|livelihood|moyens d.existence", re.IGNORECASE), "lcs_crisis_emergency"),
          (re.compile(r"\bcari\b|expenditure|dépenses?", re.IGNORECASE), "fes_75plus")]


def language(question: str) -> str:
    """"fr" or "en": French when the question has more common French words (accents count double) than English ones.
    A first line in brackets (the place picked in the web app) is not part of the question."""
    text = PLACE_LINE.sub("", question, count=1).lower()
    words = re.findall(r"[\w'-]+", text)
    fr = sum(w in FR_WORDS for w in words) + 2 * bool(ACCENTS.search(text))
    en = sum(w in EN_WORDS for w in words)
    return "fr" if fr > en else "en"


def _label(indicator: str) -> str:
    return tools._name(indicator)


def _round_label(round_id: str) -> str | None:
    """The label of one round given as an id or a label ("2025-10" or "Oct 2025"), or None."""
    ids = tools._round_ids(str(round_id))
    if len(ids) != 1:
        return None
    r = tools._table("rounds.csv")
    labels = dict(zip(r["round_id"].astype(str), r["round"].astype(str), strict=False))
    return labels.get(ids[0])


def _values(indicator: str, breakdown: str) -> pd.DataFrame:
    """The cells of an indicator and a breakdown that have a value (hidden cells have none)."""
    t = tools._indicators()
    return t[(t["indicator"] == indicator) & (t["breakdown"] == breakdown) & t["value"].notna()]


def _has(indicator: str, breakdown: str, rounds: list[str] | None = None) -> bool:
    t = _values(indicator, breakdown)
    if rounds is not None:
        t = t[t["round"].astype(str).isin(rounds)]
        return set(rounds) <= set(t["round"].astype(str))
    return not t.empty


def _latest_regional(indicator: str) -> str | None:
    """The last round with regional values of the indicator, in the order of the rounds."""
    have = set(_values(indicator, "region")["round"].astype(str))
    order = [str(r) for r in tools._table("rounds.csv")["round"] if str(r) in have]
    return order[-1] if order else None


def _for_result(r: dict, t: dict) -> list[str]:
    """Follow-ups from one table of the answer (tools.RESULTS)."""
    tool, args, rows = r["tool"], r["args"], r["rows"]
    out: list[str] = []
    if tool == "get_indicator":
        ind = args.get("indicator", "")
        breakdown = args.get("breakdown", "national")
        label = _label(ind)
        latest = _latest_regional(ind)
        if breakdown == "region" and args.get("groups"):
            out.append(t["national"].format(label=label))
        if breakdown != "region" and _has(ind, "region"):
            out.append(t["by_region"].format(label=label))
        if latest:
            out.append(t["rank"].format(label=label, round=latest))
        if breakdown != "head_sex" and _has(ind, "head_sex"):
            out.append(t["by_sex"].format(label=label))
    elif tool == "compare_rounds":
        ind = args.get("indicator", "")
        label = _label(ind)
        a, b = _round_label(args.get("round_a", "")), _round_label(args.get("round_b", ""))
        if a and b:
            breakdown = args.get("breakdown", "national")
            if breakdown != "head_sex" and _has(ind, "head_sex", [a, b]):
                out.append(t["compare_sex"].format(label=label, a=a, b=b))
            if breakdown != "region" and _has(ind, "region", [a, b]):
                out.append(t["compare_region"].format(label=label, a=a, b=b))
            if _has(ind, "region", [b]):
                out.append(t["rank"].format(label=label, round=b))
    elif tool == "rank_regions":
        ind = args.get("indicator", "")
        label = _label(ind)
        ranked = rows.dropna(subset=["value"]) if "value" in rows else rows.iloc[0:0]
        if not ranked.empty:
            out.append(t["in_region"].format(label=label, region=ranked.iloc[0]["region"]))
        if _has(ind, "head_sex"):
            out.append(t["by_sex"].format(label=label))
        out.append(t["national"].format(label=label))
    elif tool == "relate_indicators":
        for ind in (args.get("indicator_x", ""), args.get("indicator_y", "")):
            if tools._known_indicator(ind):
                out.append(t["national"].format(label=_label(ind)))
    elif tool == "trace_variable" and args.get("target"):
        out += [t["issues"].format(target=args["target"]), t["merge"]]
    elif tool in ("get_merge_status", "get_crosswalk", "get_quality_checks", "get_recode_table"):
        out.append(t["merge"])
    return out


def _for_documents(call: dict, t: dict) -> list[str]:
    """A data question related to a search of the reference documents."""
    query = " ".join(str(v) for v in call.get("args", {}).values())
    for pattern, ind in TOPICS:
        if pattern.search(query) and tools._known_indicator(ind):
            label = _label(ind)
            return [t["national"].format(label=label), t["by_region"].format(label=label)]
    return [t["indicators"]]


def build(question: str, tool_calls: list[dict], results: dict[str, dict] | None = None) -> list[str]:
    """Two or three follow-up questions for an answer, from its tool calls and the tables they returned (by default
    those of the current question, tools.RESULTS), in the language of the question; [] when none fits. Only a call
    that returned a table counts, so a call with a wrong argument suggests nothing."""
    results = tools.RESULTS if results is None else results
    t = TEMPLATES[language(question)]
    found: list[str] = []
    try:
        for r in reversed(list(results.values())):
            found += _for_result(r, t)
        if not found:
            for call in reversed(tool_calls):
                if call.get("tool") in ("search_documents", "list_documents"):
                    found += _for_documents(call, t)
                    break
    except (FileNotFoundError, KeyError):
        return []
    asked = PLACE_LINE.sub("", question, count=1).strip().lower()
    out = [q for q in dict.fromkeys(found) if q.lower() != asked]
    return out[:MAX]
