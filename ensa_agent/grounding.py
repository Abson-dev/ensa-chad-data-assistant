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

The reference documents (search_documents, list_documents) are not data sources either. A figure found in the data
tool results is a data figure; one found only in the passages of the documents returned for this question is reported
apart, "from documents": a figure the answer must attribute to its document, not a verified data figure.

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
  of 3.2 points" is a normal way to write -3.2.
- Unit: a figure written as a percentage (%, percent, pour cent, points, pp) or as a count (households, ménages,
  cases, cas, deaths, décès) is compared with the unit of the source values it matches. The tools say which columns
  of their tables are percentages and which are counts (Source.units); a figure of prose in a tool output has the
  unit written after it there. A percentage found only as a count, or a count found only as a percentage, is a unit
  mismatch, not a verified figure. A source value of unknown unit still vouches for the figure, as before, and the
  figure is counted as "unit not checked". A figure written with no unit is not checked for its unit.

The claim around a figure is checked in one case only, a change written between two figures of one sentence: "from X
to Y", "de X à Y", "passé de X à Y", "X → Y", with a direction word in the same sentence (rose, increased, grew, went
up, hausse, augmenté, progressé; fell, decreased, dropped, declined, went down, baisse, diminué, reculé). When the
direction word contradicts the order of X and Y, or X equals Y, the sentence is a direction mismatch. To avoid false
alarms the check is skipped (and the sentence not counted) when the sentence has words of both directions, a negation,
more than one such change, a chain of three figures (X → Y → Z), a range ("ranges from", "vont de"), a size of change
("une baisse de 2,5 à 3 points", "by 3 points") or a figure that is a year or a small whole number. Relative claims
("by N points", "twice as high") are not checked.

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
# The unit a figure is written with, read right after it: a percentage, or a count of households, cases or deaths.
PERCENT_UNIT = re.compile(r"\s*(?:%|pp\b|pts?\b|points?\b|per\s?cent\b|percent\b|pour\s?cent\b)", re.IGNORECASE)
COUNT_UNIT = re.compile(r"\s*(?:de\s+|d['\u2019]\s*)?(?:households?|ménages?|cases?|cas|deaths?|décès)\b", re.IGNORECASE)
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
    """A number as written. unit: "percent" or "count" when written so, else None. start, end: where it is written."""
    written: str
    readings: list[Reading]
    negative: bool
    skipped: bool
    unit: str | None = None
    start: int = 0
    end: int = 0


class Source(NamedTuple):
    """A tool output, and the unit of the columns of its tables: {column: "percent" or "count"}. A column not named
    has no known unit."""
    text: str
    units: dict | None = None


def _unit(rest: str) -> str | None:
    """The unit written right after a figure."""
    if PERCENT_UNIT.match(rest):
        return "percent"
    return "count" if COUNT_UNIT.match(rest) else None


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


def _blank(m: re.Match) -> str:
    return " " * len(m.group(0))  # keeps the positions of the figures that follow


def _figures(text: str) -> list[Figure]:
    text = YEAR_SPAN.sub(_blank, DATE.sub(_blank, text or ""))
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
                    out.append(Figure(p, r, bool(sign), _skip(p, r, sign, m["scale"], ""), None, m.start(), m.end()))
            continue
        out.append(Figure(m.group(0).strip(), readings, bool(sign), _skip(m["num"], readings, sign, m["scale"], rest),
                          _unit(rest), m.start(), m.end()))
    return out


def _skip(num: str, readings: list[Reading], sign: str, scale: str | None, rest: str) -> bool:
    """Small whole numbers and years are not checked, unless a percent sign or a count noun follows."""
    if sign or scale or not num.isdigit() or COUNTED.match(rest):
        return False
    v = readings[0].value
    return v <= 12 or (len(num) == 4 and 1990 <= v <= 2035)


def _json_values(obj, units: dict, key: str = ""):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, int | float):
        yield from (f._replace(unit=units.get(key)) for f in _figures(repr(obj)))
    elif isinstance(obj, str):
        yield from _figures(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _figures(str(k))
            yield from _json_values(v, units, str(k))
    elif isinstance(obj, list):
        for v in obj:
            yield from _json_values(v, units, key)


def _source_figures(text: str, units: dict | None = None):
    """The figures of a tool output: CSV tables cell by cell (a header of column names, then rows with as many
    cells), JSON lines value by value, and any other line as prose. A cell takes the unit of its column (units); a
    figure of prose, the unit written after it."""
    units = units or {}
    header: list[str] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped[:1] in "{[":
            try:
                yield from _json_values(json.loads(stripped), units)
                continue
            except ValueError:
                pass
        cells = next(csv.reader([line]), [])
        if len(cells) >= 2 and all(COLUMN.fullmatch(c.strip()) for c in cells):
            header = [c.strip() for c in cells]
            continue
        if header and len(cells) == len(header) and not stripped.startswith("#"):
            for name, c in zip(header, cells, strict=True):
                c = c.strip()
                unit = units.get(name)
                if MACHINE.fullmatch(c):
                    whole, _, dec = c.lstrip(MINUS).partition(".")
                    if "e" in c.lower():
                        yield Figure(c, [Reading(float(c.replace("\u2212", "-")), 0.0)], c[0] in MINUS, False, unit)
                    else:
                        yield Figure(c, [_reading(whole, dec or None, "-" if c[0] in MINUS else "", 1.0)],
                                     c[0] in MINUS, False, unit)
                else:
                    yield from _figures(c)
            continue
        header = []
        yield from _figures(line)


class Sources:
    """The numbers an answer may state, sorted for fast lookup, the decimals as written, and the units each value has
    in the sources ("percent", "count", or None when unknown)."""

    def __init__(self, texts: list[str | Source]):
        units_at: dict[float, set] = {}
        keys: dict[tuple, set] = {}
        for t in texts:
            text, units = (t.text, t.units) if isinstance(t, Source) else (t, None)
            for f in _source_figures(text, units):
                r = f.readings[0]  # a source is read one way: "17,255" is 17255, never 17 and 255
                units_at.setdefault(r.value, set()).add(f.unit)
                if r.key:
                    keys.setdefault(r.key, set()).add(f.unit)
        self.values, self.units_at, self.keys = sorted(units_at), units_at, keys

    def _near(self, value: float, tol: float) -> set:
        eps = 1e-9 * max(1.0, abs(value))
        i = bisect.bisect_left(self.values, value - tol - eps)
        found = set()
        while i < len(self.values) and self.values[i] <= value + tol + eps:
            found |= self.units_at[self.values[i]]
            i += 1
        return found

    def units_of(self, f: Figure) -> set:
        """The units of the source values the figure matches (None for a value of unknown unit); empty if none."""
        found = set()
        for r in f.readings:
            if r.exact:
                _, digits, scale = r.key
                for s in ("-",) if f.negative else ("", "-"):
                    found |= self.keys.get((s, digits, scale), set())
            else:
                found |= self._near(r.value, r.tol)
                if not f.negative:
                    found |= self._near(-r.value, r.tol)
        return found

    def has(self, f: Figure) -> bool:
        return bool(self.units_of(f))


# ---- Direction of a change ---------------------------------------------------------------------------------------

_BE = r"(?:went|goes|go|gone|is|was|are|were|been|be)\s+"
_RISE = (r"ris(?:e|es|en|ing)|rose|increas(?:e|ed|es|ing)|grew|grow(?:s|n|ing)?|climb(?:s|ed|ing)?"
         rf"|{_BE}up|hausses?|augment\w*|progress(?:é|ée|és|ées|ion)|mont(?:é|ée|és|ées)")
_FALL = (r"fall(?:s|en|ing)?|fell|decreas(?:e|ed|es|ing)|drop(?:s|ped|ping)?|declin(?:e|ed|es|ing)"
         rf"|{_BE}down|baisses?|baiss(?:é|ée|és|ées|er|ait)|diminu\w*|recul\w*|chut\w*")
RISE = re.compile(rf"\b(?:{_RISE})\b", re.IGNORECASE)
FALL = re.compile(rf"\b(?:{_FALL})\b", re.IGNORECASE)
NEGATION = re.compile(r"\b(?:not|no|never|neither|nor|ne|pas|ni|aucun\w*|sans|without)\b|n['\u2019]", re.IGNORECASE)
SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
_UNIT_AFTER = r"(?:\s*(?:%|pp|pts?|points?|percent|pour\s?cent))?"
_ARROW = r"(?:\u2192|->|\u27f6)"
# "from X" or "de X" (also "passé de X"), then "to Y" or "à Y"; or "X → Y". A range word just before makes it
# a range ("ranges from 20 to 50", "vont de 20 à 50"); in French a word of change just before "de" may give the
# size of the change ("une baisse de 2,5 à 3 points"): neither is a starting value.
FROM = re.compile(r"\b(?:(?P<en>from)|de|d['\u2019])\s*$", re.IGNORECASE)
_RANGE = r"range[sd]?|ranging|var(?:y|ies|ied|ying)|vont|va|allant|allait|varie|varient|variant|between|entre"
RANGE_BEFORE = re.compile(rf"\b(?:{_RANGE})\W*$", re.IGNORECASE)
SIZE_BEFORE = re.compile(rf"\b(?:{_RANGE}|{_RISE}|{_FALL})\W*$", re.IGNORECASE)
TO = re.compile(rf"^{_UNIT_AFTER}[^\n]{{0,60}}?\b(?:to|à)\s*$", re.IGNORECASE)
ARROW = re.compile(rf"^{_UNIT_AFTER}\s*{_ARROW}\s*$", re.IGNORECASE)
CHAIN_AFTER = re.compile(rf"^{_UNIT_AFTER}\s*(?:{_ARROW}|\bto\b|\bà\b)\s*[{MINUS_RE}]?\d", re.IGNORECASE)
CHAIN_BEFORE = re.compile(rf"(?:{_ARROW}|\bto|\bà)\s*$", re.IGNORECASE)


def _changes(sentence: str) -> list[tuple[Figure, Figure]] | None:
    """The changes "from X to Y" (and "de X à Y", "X → Y") written in a sentence, X and Y being checked figures;
    None when figures are chained (X → Y → Z), which is not one change."""
    figs = [f for f in _figures(sentence) if not f.skipped]
    out = []
    for x, y in zip(figs, figs[1:], strict=False):
        before, gap, after = sentence[:x.start], sentence[x.end:y.start], sentence[y.end:]
        start = FROM.search(before)
        if start:
            start = not (RANGE_BEFORE if start["en"] else SIZE_BEFORE).search(before[:start.start()])
        if ARROW.match(gap) or (start and TO.match(gap)):
            if CHAIN_AFTER.match(after) or CHAIN_BEFORE.search(before):
                return None
            out.append((x, y))
    return out


def directions(answer: str) -> tuple[int, list[str]]:
    """Check the direction of each change written between two figures. Returns (changes checked, sentences whose
    direction word contradicts the figures). Conservative: a sentence that is not clear is not checked."""
    checked, wrong = 0, []
    for sentence in SENTENCE.split(answer or ""):
        changes = _changes(sentence)
        rise, fall = bool(RISE.search(sentence)), bool(FALL.search(sentence))
        if not changes or len(changes) != 1 or rise == fall or NEGATION.search(sentence):
            continue
        x, y = changes[0]
        if x.unit and y.unit and x.unit != y.unit:
            continue
        checked += 1
        a, b = x.readings[0].value, y.readings[0].value
        if (rise and not b > a) or (fall and not b < a):
            wrong.append(sentence.strip()[:300])
    return checked, wrong


def check(answer: str, sources: list[str | Source], unchecked: list[str] | None = None,
          documents: list[str] | None = None) -> dict:
    """Look for each figure of the answer in the sources (this question's tool outputs), with its unit, and check the
    direction of the changes it writes.

    unchecked: texts that may contain a figure but cannot vouch for it (the question, earlier turns).
    documents: what the document tools returned for this question: a figure found there and not in the sources is
    "from documents".
    Returns {checked: numbers looked for, skipped: numbers not looked for (small whole numbers, years),
    unverified: found nowhere, from_question: found only in the unchecked texts, from_documents: found only in the
    documents (not in the sources), unit_mismatch: a percentage found
    only as a count or a count only as a percentage (these four lists as written), unit_unchecked: figures written
    with a unit and found only among values of unknown unit, directions_checked: changes "from X to Y" checked,
    direction_mismatch: the sentences whose direction word contradicts their figures,
    ok: every number looked for was found in the sources with its unit, or in the documents, and no direction
    mismatch}."""
    src, other, docs = Sources(sources), Sources(unchecked or []), Sources(documents or [])
    checked, skipped, unit_unchecked = 0, 0, 0
    unverified, from_question, from_documents, unit_mismatch = [], [], [], []
    for f in _figures(answer):
        if f.skipped:
            skipped += 1
            continue
        checked += 1
        if f.written in unverified + from_question + from_documents + unit_mismatch:
            continue
        units = src.units_of(f)
        if units:
            if f.unit and f.unit not in units:
                if None in units:
                    unit_unchecked += 1
                else:
                    unit_mismatch.append(f.written)
            continue
        if docs.has(f):
            from_documents.append(f.written)
        else:
            (from_question if other.has(f) else unverified).append(f.written)
    directions_checked, direction_mismatch = directions(answer)
    return {"checked": checked, "skipped": skipped, "unverified": unverified, "from_question": from_question,
            "from_documents": from_documents, "unit_mismatch": unit_mismatch, "unit_unchecked": unit_unchecked, "directions_checked": directions_checked,
            "direction_mismatch": direction_mismatch,
            "ok": not unverified and not from_question and not unit_mismatch and not direction_mismatch}


def empty() -> dict:
    """The check of an answer with no figure (a refusal, no answer)."""
    return check("", [])
