"""A fixed example of an answer, written by the server from the tables: no model, no API key, no cost.

It shows a new user what an answer looks like (the text, the chart, the caveats, the check of the figures, the
provenance and the tool calls) before they spend anything. Its figures are read from the same tables, through the
same tools, as the assistant's, so it follows the data after each rebuild.
"""
from __future__ import annotations

import pandas as pd

from . import grounding, tools

INDICATOR = "fcs_poor_borderline"
SEASONS = {"Oct": "October rounds (post-harvest)", "Feb": "February rounds (lean season)"}


def _pick_indicator() -> str:
    """fcs_poor_borderline, or the first percentage indicator with national values."""
    cat = tools._table("indicator_catalog.csv")
    ind = tools._indicators()
    have = set(ind.loc[(ind["breakdown"] == "national") & ind["value"].notna(), "indicator"])
    if INDICATOR in have:
        return INDICATOR
    return next(i for i, u in zip(cat["indicator"], cat["unit"].astype(str), strict=False) if i in have and u.startswith("%"))


def _rows(result_id: str) -> pd.DataFrame:
    return tools.RESULTS[result_id]["rows"]


def _rid(out: str) -> str:
    return out.split("\n", 1)[0].removeprefix("result_id: ")


def build() -> dict:
    """The example as the web app shows an answer: question, text, published chart, caveats, check, provenance and
    tool calls."""
    tools.begin_question()
    indicator = _pick_indicator()
    info = tools._table("indicator_catalog.csv").set_index("indicator").loc[indicator]
    sign = "%" if str(info["unit"]).startswith("%") else ""
    unit = "points" if sign else str(info["unit"])
    trend = _rid(tools.get_indicator.call({"indicator": indicator}))
    t = _rows(trend)
    t = t[t["value"].notna()]
    question = f"How has {str(info['label']).split(' (')[0].lower()} changed across the rounds of each season?"

    lines = ["A fixed example: the server wrote this answer from the tables, with no model and at no cost. "
             "Ask your own question below.", ""]
    for season, name in SEASONS.items():
        s = t[t["season"] == season]
        if s.empty:
            continue
        first, last = s.iloc[0], s.iloc[-1]
        if len(s) == 1:
            lines.append(f"- **{name}**: {last['value']:.1f}{sign} in {last['round']}, the only round of this season.")
            continue
        before = s.iloc[-2]
        # The change between the last two rounds of the season comes from compare_rounds, as the assistant would get it.
        c = _rows(_rid(tools.compare_rounds.call({"indicator": indicator, "round_a": before["round_id"],
                                                  "round_b": last["round_id"]}))).iloc[0]
        lines.append(f"- **{name}**: {last['value']:.1f}{sign} in {last['round']}, against {before['value']:.1f}{sign} in "
                     f"{before['round']} ({c['change']:+.1f} {unit}), and {first['value']:.1f}{sign} in {first['round']}, "
                     "the first round of this season.")
    unweighted = any(c.startswith(tools.UNWEIGHTED) for c in tools.caveats())
    lines += ["", "Each round is compared only with rounds of the same season: February falls in the lean season and "
              "October after the harvest. These are survey estimates, preliminary and not official results: point "
              "estimates with no confidence interval here" + (", and some rounds are unweighted (see the caveats "
              "below)" if unweighted else "") + ". The tables describe these changes; they do not explain them."]
    if tools._is_demo():
        lines[2:2] = ["Synthetic demo data: every value below is invented.", ""]
    text = "\n".join(lines)

    tools.publish_result.call({"result_id": trend, "chart": "line", "x": "round", "y": "value", "series": "season",
                               "title": f"{info['label']}, national, by season"})
    published = tools.PUBLISHED[0] if tools.PUBLISHED else None
    if published:
        published = {**published, "provenance": tools.provenance(published["result_id"])}
    outputs = list(tools.OUTPUTS)
    return {"example": True, "question": question, "text": text, "published": published, "tool_calls": list(tools.TRACE),
            "grounding": grounding.check(text, outputs, unchecked=[question]), "caveats": tools.caveats(),
            "provenance": {**tools.provenance(), "model": "none (fixed example)"}}
