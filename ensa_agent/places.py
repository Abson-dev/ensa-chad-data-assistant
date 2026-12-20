"""The places the tables know, for the "@place" autocomplete of the web app, and the line that tells the model which
place the reader picked.

The places are the regions of the indicator table (breakdown "region"): names and codes only, never a value and never
a household. A code is the name in lower case, without accents, spaces turned to dashes ("Wadi Fira" -> "wadi-fira").
A place sent by the browser is looked up among them: an unknown code is dropped, never echoed back to the model.
"""
from __future__ import annotations

import re
import unicodedata

from . import tools

LEVELS = {"region": {"en": "region", "fr": "région"}}
LINE = {"en": "[Place selected: {name} ({level})]", "fr": "[Lieu choisi : {name} ({level})]"}


def code(name: str) -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", plain).strip("-")


def known() -> list[dict]:
    """The places of the tables, sorted by name: [{code, name, level}]. Read from the table the tools read, with the
    data-sharing agreement checked as for any tool."""
    t = tools._table("indicators.csv")
    names = sorted({str(g) for g in t.loc[t["breakdown"] == "region", "group"].dropna()}, key=str.casefold)
    return [{"code": code(n), "name": n, "level": "region"} for n in names]


def find(place_code: object) -> dict | None:
    """The known place with this code, or None (anything else, of any type)."""
    if not isinstance(place_code, str) or not place_code or len(place_code) > 100:
        return None
    return next((p for p in known() if p["code"] == place_code), None)


def line(place: dict, language: str) -> str:
    """The line put before the question given to the model, in the language of the question."""
    lang = "fr" if language == "fr" else "en"
    return LINE[lang].format(name=place["name"], level=LEVELS[place["level"]][lang])
