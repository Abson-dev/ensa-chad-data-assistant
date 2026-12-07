"""Download the reference documents listed in a manifest into the documents folder.

    python fetch_documents.py                       # references/manifest.csv into <ENSA_AGENT_DOCS or documents/>/files
    python fetch_documents.py --only ensa-003,ensa-004
    python fetch_documents.py --manifest <other manifest.csv> --to <folder>

For each document: a file already there with the sha256 of the manifest is kept; otherwise the PDF is downloaded,
and saved only if its size and sha256 match the manifest. The robots.txt of each site is read first
(urllib.robotparser): a URL it disallows is not fetched. Documents not fetched (disallowed, failed, or different from
the manifest) are listed, with their links, in to_download_by_hand.csv in the documents folder: download them by hand
from the landing page and put them in files/ under the name of the manifest. The documents are not redistributed:
keep them on this computer. The requests carry a generic User-Agent and no personal data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import urllib.error
import urllib.request
import urllib.robotparser
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensa_agent import documents  # noqa: E402

AGENT = "ensa-doc-fetcher"
USER_AGENT = f"Mozilla/5.0 (compatible; {AGENT}/1.0)"
TIMEOUT = 60
MANUAL = "to_download_by_hand.csv"

# An opener takes a URL and returns (HTTP status, body). Tests pass a fake one.
Opener = Callable[[str], tuple[int, bytes]]


def urlopen(url: str) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:  # http(s) URLs of the manifest only
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


class Robots:
    """The robots.txt of each site, read once with the same opener. A robots.txt that is missing (404 or another
    4xx) allows everything; 401 or 403 disallows everything, as urllib.robotparser does; a site whose robots.txt
    cannot be read at all is not fetched."""

    def __init__(self, opener: Opener):
        self.opener, self.sites = opener, {}

    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        site = f"{parts.scheme}://{parts.netloc}"
        if site not in self.sites:
            rp = urllib.robotparser.RobotFileParser(site + "/robots.txt")
            try:
                status, body = self.opener(site + "/robots.txt")
            except OSError:
                status, body = None, b""
            if status is None or status >= 500 or status in (401, 403):
                rp.disallow_all = True
            elif status >= 400:
                rp.allow_all = True
            else:
                rp.parse(body.decode("utf-8", "replace").splitlines())
            self.sites[site] = rp
        return self.sites[site].can_fetch(AGENT, url)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check(data: bytes, row: dict) -> str:
    """Why downloaded bytes are not the manifest's document; empty when they are."""
    if not data.startswith(b"%PDF"):
        return "not a PDF"
    size = row.get("size_kb", "")
    if size.isdigit() and abs(len(data) / 1024 - int(size)) > max(2, int(size) * 0.01):
        return f"size {len(data) // 1024} KB, the manifest says {size} KB"
    if row.get("sha256") and _sha(data) != row["sha256"]:
        return "sha256 differs from the manifest"
    return ""


def fetch(rows: list[dict], folder: Path, opener: Opener = urlopen, log: Callable[[str], None] = print) -> dict:
    """Fetch the documents of rows into folder/files. Returns {"present", "fetched", "manual"}: ids, ids, and the
    rows not fetched with the reason."""
    files = folder / "files"
    files.mkdir(parents=True, exist_ok=True)
    robots = Robots(opener)
    out = {"present": [], "fetched": [], "manual": []}

    def manual(row: dict, reason: str) -> None:
        out["manual"].append({"id": row["id"], "file": row["file"], "title": row.get("title", ""),
                              "url": row.get("url", ""), "landing_page": row.get("landing_page", ""), "reason": reason})
        log(f"by hand: {row['id']} {row['file']}: {reason}")

    for row in rows:
        target = files / row["file"]
        if target.exists() and (not row.get("sha256") or _sha(target.read_bytes()) == row["sha256"]):
            out["present"].append(row["id"])
            continue
        url = row.get("url", "")
        if urlsplit(url).scheme not in ("http", "https"):
            manual(row, "no http(s) link in the manifest")
            continue
        if not robots.allowed(url):
            manual(row, "robots.txt of the site disallows automated download")
            continue
        try:
            status, data = opener(url)
        except OSError as e:
            manual(row, f"download failed ({type(e).__name__})")
            continue
        if status != 200:
            manual(row, f"HTTP {status}")
            continue
        if why := check(data, row):
            manual(row, why)
            continue
        tmp = target.with_name(target.name + ".part")
        tmp.write_bytes(data)
        tmp.replace(target)
        out["fetched"].append(row["id"])
        log(f"fetched: {row['id']} {row['file']}")
    with open(folder / MANUAL, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["id", "file", "title", "url", "landing_page", "reason"])
        w.writeheader()
        w.writerows(out["manual"])
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default=str(documents.MANIFEST))
    p.add_argument("--to", default="", help="documents folder (default: the first of ENSA_AGENT_DOCS, else documents/)")
    p.add_argument("--only", default="", help="comma-separated document ids")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    folder = Path(a.to) if a.to else documents.folders()[0]
    rows = documents.read_manifest(Path(a.manifest))
    if a.only:
        rows = [r for r in rows if r["id"] in set(a.only.split(","))]
    r = fetch(rows, folder)
    print(f"\n{len(r['present'])} already present, {len(r['fetched'])} fetched, {len(r['manual'])} to download by hand "
          f"(listed in {folder / MANUAL}).")
    return 1 if r["manual"] else 0


if __name__ == "__main__":
    sys.exit(main())
