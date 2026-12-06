"""Check that every figure in an answer comes from the tool results.

Ported from the WFP Chad data assistant (wfp_agent/grounding.py), whose design follows IFPRI's RIAPA-AI (Discussion
Paper 2424, 2026): the model's narrative must rest only on numbers the deterministic engine produced. Here the engine
is the aggregate tables of data/, and this module checks the answer after the model has written it. It extracts
every number the answer states and looks for it, at the precision the answer gives, among the numbers of this
question's tool outputs.

Only the tool outputs of the current question are sources. The instructions (system prompt) are not: a fact they
state must come back from a tool to count. The user's question is not a source either: a number the user wrote is
not a number the tools produced. Neither are the earlier turns, which keep only questions and answers, not the tool
results behind them. A number found only in the question or an earlier turn is reported apart ("from the question
or an earlier turn, not checked"); a number found nowhere is unverified. It is a warning, not a proof: a number can
be found by chance, and the check cannot tell whether a found number is used in the right place.

How a figure is read:
- Precision: a figure matches a source value when it is that value rounded as written (an integer within 0.5, one
  decimal within 0.05, and so on). Scale words and suffixes, with or without a space, multiply it: 2.5M, 1.2bn, 3k,
  1,25 milliard.
- Thousands: "1 234", "12 345 678", "1,234", "12,345.67" and "1.234,5" are grouped numbers. A group of thousands
  starts with 1 to 3 digits, so "2024 312" is two numbers. A grouped number is never split into its groups, in the
  answer or in the sources. "12,000" or "4.000" is read as thousands; its decimal reading (12.000, 4.000) counts only
  if a source writes that number with the same decimals.
- Sign: a figure written with a leading minus (- or the sign U+2212, not a hyphen inside a range or date) must match
  a negative source value. A figure written without a sign may match a source value of either sign, because "a fall
  of 3.2 points" is a normal way to write -3.2. Whether words such as rise or fall agree with the sign is not checked.
- Unit: a figure is compared with every source value, whatever its unit. A whole percentage can therefore match an
  unrelated count of the same size; the tool outputs do not label which columns are percentages, so this is not
  checked.

Not checked, and counted as skipped: whole numbers from 0 to 12 and years (four digits with no separator, from 1990
to 2035), unless followed by % or a count noun (households, ménages, deaths, cases, people, children, women...),
so "12 %" and "2010 households" are checked. Not figures at all: dates (2026-11-11), a year followed by a hyphen and
two digits (the season 2023-24, the round 2025-10), ordinals (1st, 2e) and numbers that are part of a name (R10, v9,
q09, sum_cap7).
"""
from __future__ import annotations

import bisect
import csv
import json
import re
from typing import NamedTuple

SPACE = "[ \u00a0\u202f]"  # space, no-break space, narrow no-break space
MINUS = "-\u2212"  # hyphen-minus and minus sign
MINUS_RE = r"\-\u2212"  # the same, inside a regex character class
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T[\d:.]+Z?)?\b")
# A year, a hyphen (or en dash, or slash) and two digits is one name: the season 2023-24, the round 2025-10.
YEAR_SPAN = re.compile(r"(?<![\w.,])(?:199\d|20[0-2]\d|203[0-5])[-\u2013/]\d{2}(?!\w)")
NUMBER = re.compile(
    rf"(?:(?<![\w.,{MINUS_RE}\u2013])(?P<neg>[{MINUS_RE}]))?"            # a sign, not a hyphen after a number or word
    rf"(?<![\w.,])(?P<num>\d{{1,3}}(?:{SPACE}\d{{3}}(?!\d))+(?:[.,]\d+)?"  # 1 234 / 12 345 678 / 1 234,5
    r"|\d+(?:[.,]\d+)*)"                                              # 41.5, 41,5, 1,234, 12,345.67, 2024
    rf"(?:{SPACE}?(?P<scale>milliards?|billions?|bn|millions?|mn|M|k)(?![^\W\d_]))?"
)
SCALES = {"milliard": 1e9, "milliards": 1e9, "billion": 1e9, "billions": 1e9, "bn": 1e9,
          "million": 1e6, "millions": 1e6, "mn": 1e6, "M": 1e6, "k": 1e3}
ORDINAL = re.compile(r"(?:st|nd|rd|th|er|re|e|ème|eme|è)(?![^\W\d_])")
# What makes a small number or a year a figure to check: a percent sign or a count noun right after it.
COUNTED = re.compile(
    r"\s*(?:%|pp\b|percent\b|pour\s?cent\b|(?:de\s+|d['\u2019]\s*)?(?:décès|deaths?|cas|cases?|ménages?|households?"
    r"|personnes?|persons?|people|enfants?|children|child|femmes?|women|woman)\b)", re.IGNORECASE)
MACHINE = re.compile(rf"[{MINUS_RE}]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")  # a CSV or JSON cell
COLUMN = re.compile(r"[A-Za-z_][\w.]*")  # a CSV header cell


class Reading(NamedTuple):
    """One value a written figure can mean. key: the digits as written, when written with decimals. exact: the
    reading counts only if a source writes the same key (the decimal reading of "12,000")."""
    value: float
    tol: float
    key: tuple | None = None
    exact: bool = False


class Figure(NamedTuple):
    written: str
    readings: list[Reading]
    negative: bool
    skipped: bool


def _reading(whole: str, dec: str | None, sign: str, scale: float, exact: bool = False) -> Reading:
    if dec is None:
        return Reading(float(sign + whole) * scale, 0.5 * scale)
    return Reading(float(f"{sign}{whole}.{dec}") * scale, 0.5 * 10 ** -len(dec) * scale,
                   (sign, f"{int(whole)}.{dec}", scale), exact)


def _readings(num: str, sign: str, scale: float) -> list[Reading] | None:
    """The values a written number can mean, the likeliest first; None if its separators fit no number format."""
    if re.search(SPACE, num):  # French grouping, then maybe a decimal part
        whole, dec = re.fullmatch(rf"([\d{SPACE[1:-1]}]+)(?:[.,](\d+))?", num).groups()
        return [_reading(re.sub(r"\D", "", whole), dec, sign, scale)]
    seps, groups = re.findall(r"[.,]", num), re.split(r"[.,]", num)
    if not seps:
        return [_reading(num, None, sign, scale)]
    head, tail = groups[0], groups[1:]
    grouped = len(head) <= 3 and not head.startswith("0")  # a group of thousands starts with 1 to 3 digits
    if len(seps) == 1:
        if grouped and len(tail[0]) == 3:  # 12,000 or 4.000: thousands first, the decimal reading if written so
            return [_reading(head + tail[0], None, sign, scale), _reading(head, tail[0], sign, scale, exact=True)]
        return [_reading(head, tail[0], sign, scale)]
    if grouped and all(len(g) == 3 for g in tail[:-1]):
        if len(set(seps)) == 1 and len(tail[-1]) == 3:  # 1,234,567 or 1.234.567
            return [_reading(head + "".join(tail), None, sign, scale)]
        if len(set(seps[:-1])) == 1 and seps[-1] != seps[0]:  # 12,345.67 or 12.345,67
            return [_reading(head + "".join(tail[:-1]), tail[-1], sign, scale)]
    return None


def _figures(text: str) -> list[Figure]:
    text = YEAR_SPAN.sub(" ", DATE.sub(" ", text or ""))
    out = []
    for m in NUMBER.finditer(text):
        rest = text[m.end():]
        if not m["scale"] and (rest[:1] == "_" or ORDINAL.match(rest)):
            continue  # part of a name (sum_cap7_x) or an ordinal (1st, 2e)
        sign = "-" if m["neg"] else ""
        scale = SCALES.get(m["scale"] or "", 1.0)
        readings = _readings(m["num"], sign, scale)
        if readings is None:  # "41.5,42.3" or "1.2.3": a list written without spaces, read part by part
            for part in m["num"].split(","):
                for p in part.split(".") if part.count(".") > 1 else [part]:
                    r = _readings(p, sign, scale)
                    out.append(Figure(p, r, bool(sign), _skip(p, r, sign, m["scale"], "")))
            continue
        out.append(Figure(m.group(0).strip(), readings, bool(sign), _skip(m["num"], readings, sign, m["scale"], rest)))
    return out


def _skip(num: str, readings: list[Reading], sign: str, scale: str | None, rest: str) -> bool:
    """Small whole numbers and years are not checked, unless a percent sign or a count noun follows."""
    if sign or scale or not num.isdigit() or COUNTED.match(rest):
        return False
    v = readings[0].value
    return v <= 12 or (len(num) == 4 and 1990 <= v <= 2035)


def _json_values(obj):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, int | float):
        yield from _figures(repr(obj))
    elif isinstance(obj, str):
        yield from _figures(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _figures(str(k))
            yield from _json_values(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _json_values(v)


def _source_figures(text: str):
    """The figures of a tool output: CSV tables cell by cell (a header of column names, then rows with as many
    cells), JSON lines value by value, and any other line as prose."""
    columns = 0
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped[:1] in "{[":
            try:
                yield from _json_values(json.loads(stripped))
                continue
            except ValueError:
                pass
        cells = next(csv.reader([line]), [])
        if len(cells) >= 2 and all(COLUMN.fullmatch(c.strip()) for c in cells):
            columns = len(cells)
            continue
        if columns and len(cells) == columns and not stripped.startswith("#"):
            for c in cells:
                c = c.strip()
                if MACHINE.fullmatch(c):
                    whole, _, dec = c.lstrip(MINUS).partition(".")
                    if "e" in c.lower():
                        yield Figure(c, [Reading(float(c.replace("\u2212", "-")), 0.0)], c[0] in MINUS, False)
                    else:
                        yield Figure(c, [_reading(whole, dec or None, "-" if c[0] in MINUS else "", 1.0)],
                                     c[0] in MINUS, False)
                else:
                    yield from _figures(c)
            continue
        columns = 0
        yield from _figures(line)


class Sources:
    """The numbers an answer may state, sorted for fast lookup, and the decimals as written."""

    def __init__(self, texts: list[str]):
        vals, keys = set(), set()
        for t in texts:
            for f in _source_figures(t):
                r = f.readings[0]  # a source is read one way: "17,255" is 17255, never 17 and 255
                vals.add(r.value)
                if r.key:
                    keys.add(r.key)
        self.values, self.keys = sorted(vals), keys

    def _near(self, value: float, tol: float) -> bool:
        eps = 1e-9 * max(1.0, abs(value))
        i = bisect.bisect_left(self.values, value - tol - eps)
        return i < len(self.values) and self.values[i] <= value + tol + eps

    def has(self, f: Figure) -> bool:
        for r in f.readings:
            if r.exact:
                _, digits, scale = r.key
                if any((s, digits, scale) in self.keys for s in (("-",) if f.negative else ("", "-"))):
                    return True
            elif self._near(r.value, r.tol) or (not f.negative and self._near(-r.value, r.tol)):
                return True
        return False


def check(answer: str, sources: list[str], unchecked: list[str] | None = None) -> dict:
    """Look for each figure of the answer in the sources (this question's tool outputs).

    unchecked: texts that may contain a figure but cannot vouch for it (the question, earlier turns).
    Returns {checked: numbers looked for, skipped: numbers not looked for (small whole numbers, years),
    unverified: found nowhere, from_question: found only in the unchecked texts (both lists as written),
    ok: every number looked for was found in the sources}."""
    src, other = Sources(sources), Sources(unchecked or [])
    checked, skipped, unverified, from_question = 0, 0, [], []
    for f in _figures(answer):
        if f.skipped:
            skipped += 1
            continue
        checked += 1
        if src.has(f) or f.written in unverified + from_question:
            continue
        (from_question if other.has(f) else unverified).append(f.written)
    return {"checked": checked, "skipped": skipped, "unverified": unverified, "from_question": from_question,
            "ok": not unverified and not from_question}
