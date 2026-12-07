"""Reference documents: the catalogue, the full-text index and its search.

The collection is a set of public reports (PDF, French and English) on food security in Chad: Cadre Harmonisé
manuals and communication sheets, FEWS NET outlooks, GIEWS briefs, ENSA reports, indicator guides, survey statistics,
national strategies. Its metadata is versioned in references/manifest.csv; the PDFs and the index are not, because
many documents do not allow redistribution.

Where things are:
- ENSA_AGENT_DOCS: the collection folder, holding manifest.csv and files/ (the PDFs). Several folders may be given,
  separated by os.pathsep (";" on Windows, ":" elsewhere): the first is the ENSA collection, the others are extra
  collections, each with its own manifest.csv and files/. references/extra_collections.csv says which documents of an
  extra collection to use (by default all of them). Without the variable: documents/ in the repository (ignored by
  Git), where fetch_documents.py downloads; a folder with no manifest.csv of its own uses references/manifest.csv.
- ENSA_AGENT_DOCS_INDEX: the index file. By default documents_index.sqlite in the state folder of the web app
  (ENSA_AGENT_STATE; else %LOCALAPPDATA%\\ensa-chad-data-assistant on Windows; else local/), outside the repository.

The index (build) is SQLite FTS5, with the unicode61 tokenizer and remove_diacritics 2, so accents do not matter:
one row per passage (about 1,000 to 1,500 characters within a page, with a small overlap), with the document id,
page, language, organisation, year, title and text, and the catalogue, the build date and a fingerprint of the
manifest rows used. Text is extracted page by page with pypdf. A .txt file is accepted too, its pages separated by a
form feed (\\f): the tests' fixture corpus uses it (demo/make_demo_documents.py).

Documents are untrusted data. The search returns each passage between <document_passage> tags, with any angle bracket
of the text replaced, so that a passage cannot close its own quotation; the tools tell the model never to follow
an instruction found there.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import sqlite3
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REFERENCES = REPO / "references"
MANIFEST = REFERENCES / "manifest.csv"
EXTRA = REFERENCES / "extra_collections.csv"
SYNONYMS = REFERENCES / "synonyms.csv"
DOCS_ENV = "ENSA_AGENT_DOCS"
INDEX_ENV = "ENSA_AGENT_DOCS_INDEX"
TOKENIZER = "unicode61 remove_diacritics 2"
SCHEMA_VERSION = 1

# Passages: about 1,000 to 1,500 characters within a page, with a small overlap; at most about 800 shown.
PASSAGE_MIN, PASSAGE_MAX, OVERLAP, SHOWN = 1000, 1500, 150, 800
# A document whose extracted text is shorter than this (per page on average) has no usable text layer.
MIN_CHARS_PER_PAGE = 40
MAX_LIMIT = 10
CATALOGUE_COLUMNS = ("id", "file", "title", "organisation", "org_type", "year", "language", "doc_type", "topics", "url",
                     "landing_page", "licence", "pages", "size_kb", "sha256")

MISSING = ("The document index is not built on this computer, so no reference document can be searched. Answer from "
           "the data tools only, and say that the reference documents were not available. (To build it: python "
           "build_document_index.py)")


class IndexMissing(RuntimeError):
    """The index file is not there, or is not an index of this version."""


# ---- Where things are ----------------------------------------------------------------------------------------------

def state_folder() -> Path:
    """The state folder of the web app (as web/accounts.default_state): outside the repository and out of OneDrive."""
    if os.environ.get("ENSA_AGENT_STATE"):
        return Path(os.environ["ENSA_AGENT_STATE"])
    if os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "ensa-chad-data-assistant"
    return REPO / "local"


def folders() -> list[Path]:
    """The collection folders: the ENSA collection first, then the extra collections."""
    raw = os.environ.get(DOCS_ENV, "")
    found = [Path(p.strip()) for p in raw.split(os.pathsep) if p.strip()]
    return found or [REPO / "documents"]


def index_path() -> Path:
    return Path(os.environ[INDEX_ENV]) if os.environ.get(INDEX_ENV) else state_folder() / "documents_index.sqlite"


# ---- The catalogue -------------------------------------------------------------------------------------------------

def read_manifest(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{k: (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(f)]


def _expand(ids: str) -> tuple[set[str], list[tuple[str, str]]]:
    """'wfp-063..wfp-073 wfp-080' -> ({'wfp-080'}, [('wfp-063', 'wfp-073')]). A range compares ids as text, so its two
    ends must have the same prefix and number of digits."""
    single, ranges = set(), []
    for part in ids.replace(";", " ").replace(",", " ").split():
        if ".." in part:
            a, b = part.split("..", 1)
            ranges.append((a, b))
        else:
            single.add(part)
    return single, ranges


def extra_selection(path: Path | None = None) -> dict[str, Callable[[str], bool]]:
    """{collection folder name: whether a document id is selected}, from references/extra_collections.csv."""
    path = path or EXTRA
    if not path.exists():
        return {}
    out = {}
    for row in read_manifest(path):
        single, ranges = _expand(row.get("ids", ""))
        if not single and not ranges:
            continue
        out[row["collection"].lower()] = (lambda s, r: lambda i: i in s or any(a <= i <= b for a, b in r))(single, ranges)
    return out


@dataclass
class Collection:
    folder: Path
    manifest: Path
    rows: list[dict] = field(default_factory=list)
    extra: bool = False


def collections(paths: list[Path] | None = None) -> list[Collection]:
    """The collections to index, with the catalogue rows each contributes. The first folder may lack a manifest.csv
    of its own (documents/ after fetch_documents.py): it uses references/manifest.csv. An id seen twice is kept once."""
    paths = paths if paths is not None else folders()
    chosen = extra_selection()
    seen: set[str] = set()
    out = []
    for i, folder in enumerate(paths):
        manifest = folder / "manifest.csv"
        if not manifest.exists():
            if i:
                raise FileNotFoundError(f"No manifest.csv in the extra collection folder {folder}.")
            manifest = MANIFEST
        rows = read_manifest(manifest)
        if i and folder.name.lower() in chosen:
            rows = [r for r in rows if chosen[folder.name.lower()](r["id"])]
        rows = [r for r in rows if r.get("id") and r["id"] not in seen]
        seen |= {r["id"] for r in rows}
        out.append(Collection(folder, manifest, rows, extra=bool(i)))
    return out


def fingerprint(rows: list[dict]) -> str:
    """SHA-256 of the catalogue rows used (their metadata columns, sorted by id): it changes when any of them does."""
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["id"]):
        h.update(json.dumps([r.get(c, "") for c in CATALOGUE_COLUMNS], ensure_ascii=False).encode() + b"\n")
    return h.hexdigest()[:12]


# ---- Text ----------------------------------------------------------------------------------------------------------

def plain(s: str) -> str:
    """Lower case, accents removed, one character per character of s (so positions carry over)."""
    out = []
    for ch in s:
        base = unicodedata.normalize("NFKD", ch)
        base = "".join(c for c in base if not unicodedata.combining(c)) or ch
        out.append(base[0].lower() if len(base[0].lower()) == 1 else ch)
    return "".join(out)


def clean(text: str) -> str:
    """Text of a page as one paragraph: ligatures and compatibility forms unfolded, words split at a line end
    joined, control characters and repeated spaces removed."""
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"(\w)-\s*\n\s*(?=[a-zà-ÿ])", r"\1", text)  # consom-\nmation -> consommation
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f­​]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split(text: str, low: int = PASSAGE_MIN, high: int = PASSAGE_MAX, overlap: int = OVERLAP) -> list[str]:
    """Passages of about low to high characters, cut after a sentence where possible, each starting a little before
    the end of the previous one (overlap), at a word."""
    text = text.strip()
    out, start = [], 0
    while start < len(text):
        if len(text) - start <= high:
            out.append(text[start:])
            break
        window = text[start:start + high]
        cut = max((m.end() for m in re.finditer(r"[.!?;:](?=\s)", window) if m.end() >= low), default=0)
        if not cut:
            cut = window.rfind(" ", low) if window.rfind(" ", low) > 0 else high
        out.append(text[start:start + cut].strip())
        nxt = start + max(cut - overlap, 1)
        space = text.find(" ", nxt)
        start = space + 1 if 0 <= space < start + cut else start + cut
    return [p for p in out if p]


def pdf_pages(path: Path) -> list[str]:
    """The text of each page of a PDF (pypdf). Raises PermissionError for an encrypted file it cannot open."""
    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            ok = reader.decrypt("")
        except Exception as exc:  # an encryption pypdf cannot handle without an optional package
            raise PermissionError(f"encrypted ({type(exc).__name__})") from None
        if not ok:
            raise PermissionError("encrypted")
    out = []
    for page in reader.pages:
        try:
            out.append(page.extract_text() or "")
        except Exception:  # one unreadable page does not lose the document
            out.append("")
    return out


def pages_of(path: Path) -> list[str]:
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8").split("\f")
    return pdf_pages(path)


# ---- The index -----------------------------------------------------------------------------------------------------

def require_fts5() -> None:
    try:
        con = sqlite3.connect(":memory:")
        con.execute(f"CREATE VIRTUAL TABLE t USING fts5(x, tokenize='{TOKENIZER}')")
        con.close()
    except sqlite3.OperationalError as exc:
        raise RuntimeError(f"This Python's SQLite has no FTS5 full-text search ({exc}): the document index needs it. "
                           "Use the Python of the ensa-agent environment (conda-forge) or of python.org.") from None


def _key(s: str) -> str:
    return re.sub(r"\s+", " ", plain(s)).strip()


def build(paths: list[Path] | None = None, index: Path | None = None, log: Callable[[str], None] = print) -> dict:
    """Build the index from the collections: every document of their manifests found in their files/ folder.
    Idempotent: the index is rebuilt whole, in a new file that replaces the old one at the end. Returns the stats."""
    require_fts5()
    index = index or index_path()
    started = datetime.now(UTC)
    cols = collections(paths)
    index.parent.mkdir(parents=True, exist_ok=True)
    tmp = index.with_name(index.name + ".building")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript(f"""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE documents (id TEXT PRIMARY KEY, file TEXT, title TEXT, organisation TEXT, org_type TEXT,
            year INTEGER, language TEXT, doc_type TEXT, topics TEXT, url TEXT, landing_page TEXT, licence TEXT,
            pages INTEGER, collection TEXT, status TEXT, reason TEXT, n_passages INTEGER, search_key TEXT);
        CREATE VIRTUAL TABLE passages USING fts5(doc_id UNINDEXED, page UNINDEXED, language UNINDEXED,
            organisation UNINDEXED, year UNINDEXED, title, text, tokenize='{TOKENIZER}');
    """)
    stats = {"documents": 0, "skipped": [], "passages": 0}
    rows_used = []
    for c in cols:
        for r in c.rows:
            rows_used.append(r)
            path = c.folder / "files" / r["file"]
            status, reason, n = "indexed", "", 0
            try:
                if not path.exists():
                    raise FileNotFoundError("file not found")
                pages = pages_of(path)
                texts = [clean(p) for p in pages]
                if sum(len(t) for t in texts) < MIN_CHARS_PER_PAGE * max(len(texts), 1):
                    raise ValueError("no text layer (a scan or images only)")
                if r.get("sha256") and path.suffix.lower() == ".pdf" and \
                        hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
                    log(f"warning: {r['id']} {r['file']}: the file differs from the manifest (sha256); indexed anyway")
                for page_no, t in enumerate(texts, 1):
                    for p in split(t):
                        con.execute("INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?, ?)",
                                    (r["id"], page_no, r.get("language", ""), r.get("organisation", ""),
                                     _year(r.get("year")), r.get("title", ""), p))
                        n += 1
            except (OSError, ValueError, PermissionError) as exc:
                status, reason = "skipped", str(exc) or type(exc).__name__
            except Exception as exc:  # a broken PDF: pypdf's own errors
                status, reason = "skipped", f"unreadable ({type(exc).__name__})"
            if status == "skipped":
                stats["skipped"].append({"id": r["id"], "file": r["file"], "reason": reason})
                log(f"skipped: {r['id']} {r['file']}: {reason}")
            else:
                stats["documents"] += 1
                stats["passages"] += n
            con.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (r["id"], r["file"], r.get("title", ""), r.get("organisation", ""), r.get("org_type", ""),
                         _year(r.get("year")), r.get("language", ""), r.get("doc_type", ""), r.get("topics", ""),
                         r.get("url", ""), r.get("landing_page", ""), r.get("licence", ""), _int(r.get("pages")),
                         c.folder.name, status, reason, n,
                         _key(" ".join((r.get("title", ""), r.get("organisation", ""), r.get("topics", ""))))))
    meta = {"schema": str(SCHEMA_VERSION), "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "manifest_fingerprint": fingerprint(rows_used), "documents": str(stats["documents"]),
            "skipped": str(len(stats["skipped"])), "passages": str(stats["passages"]), "tokenizer": TOKENIZER,
            "collections": json.dumps([c.folder.name for c in cols])}
    con.executemany("INSERT INTO meta VALUES (?, ?)", meta.items())
    con.commit()
    con.execute("INSERT INTO passages(passages) VALUES ('optimize')")
    con.commit()
    con.close()
    os.replace(tmp, index)
    info.cache_clear()
    stats.update(index=str(index), size_kb=round(index.stat().st_size / 1024), seconds=round(
        (datetime.now(UTC) - started).total_seconds(), 1), manifest_fingerprint=meta["manifest_fingerprint"])
    return stats


def _year(v) -> int | None:
    m = re.match(r"\d{4}", str(v or ""))
    return int(m.group(0)) if m else None


def _int(v) -> int | None:
    return int(v) if str(v or "").isdigit() else None


@contextmanager
def _connect(index: Path | None = None) -> Iterator[sqlite3.Connection]:
    """A read-only connection to the index, closed at the end (so that a rebuild can replace the file on Windows)."""
    index = index or index_path()
    if not index.exists():
        raise IndexMissing(MISSING)
    con = sqlite3.connect(f"{index.resolve().as_uri()}?mode=ro", uri=True)
    try:
        con.row_factory = sqlite3.Row
        try:
            con.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()
        except sqlite3.DatabaseError:
            raise IndexMissing(MISSING) from None
        yield con
    finally:
        con.close()


class _Info:
    """The version of the index (build date, manifest fingerprint, documents, passages), read once per file change."""

    def __init__(self):
        self._seen: tuple | None = None
        self._value: dict | None = None

    def __call__(self, index: Path | None = None) -> dict | None:
        index = index or index_path()
        try:
            stamp = (str(index), index.stat().st_mtime_ns)
        except OSError:
            return None
        if stamp != self._seen:
            try:
                with _connect(index) as con:
                    meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
            except (IndexMissing, sqlite3.DatabaseError):
                return None
            self._value = {"built_at": meta.get("built_at"), "manifest_fingerprint": meta.get("manifest_fingerprint"),
                           "documents": int(meta.get("documents", 0)), "skipped": int(meta.get("skipped", 0)),
                           "passages": int(meta.get("passages", 0))}
            self._seen = stamp
        return self._value

    def cache_clear(self) -> None:
        self._seen = self._value = None


info = _Info()


# ---- Search --------------------------------------------------------------------------------------------------------

# Words of a question that say nothing about its subject (English and French).
STOP = frozenset({
    "a", "about", "according", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be", "been", "by",
    "can", "could", "did", "do", "does", "document", "documents", "for", "from", "give", "has", "have", "how",
    "i", "in", "into", "is", "it", "its", "me", "of", "on", "or", "say", "says", "should", "show", "shows",
    "tell", "than", "that", "the", "their", "them", "there", "these", "this", "those", "to", "was", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "would", "au", "aux", "avec", "ce", "ces",
    "cet", "cette", "comment", "dans", "de", "des", "dit", "disent", "du", "elle", "en", "est", "et", "il", "ils",
    "la", "le", "les", "leur", "leurs", "ou", "par", "pour", "quand", "que", "quel", "quelle", "quelles", "quels",
    "qui", "se", "selon", "son", "sont", "sur", "un", "une", "à", "été", "être"
})


def synonyms(path: Path | None = None) -> list[list[str]]:
    """Groups of equivalent terms (references/synonyms.csv: one group per row, terms separated by |), as plain text."""
    path = path or SYNONYMS
    if not path.exists():
        return []
    groups = []
    for row in read_manifest(path):
        terms = [_key(t) for t in row.get("terms", "").split("|") if t.strip()]
        if len(terms) > 1:
            groups.append(terms)
    return groups


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", _key(text))


def _phrase(term: str) -> str:
    """A term as an FTS5 phrase: its words, each quoted, so no FTS5 syntax (AND, OR, NOT, NEAR, *, ^, :, -) can pass."""
    words = [w.replace('"', "") for w in _words(term)]
    return '"' + " ".join(words) + '"' if words else ""


def query_groups(query: str) -> list[list[str]]:
    """The query as groups of alternative FTS5 phrases: one group per meaningful word, and one per synonym term
    found in the query, with its equivalents in the other language (the words of the term leave their groups)."""
    text = " " + " ".join(_words(query)) + " "
    groups, used = [], set()
    found = [(terms, [t for t in terms if f" {t} " in text]) for terms in synonyms()]
    # The longest term first: "reduced coping strategies index" takes its words before "coping strategies index".
    for terms, hit in sorted((f for f in found if f[1]), key=lambda f: -max(len(t) for t in f[1])):
        words = {w for t in hit for w in t.split()}
        if words <= used:
            continue
        groups.append([p for p in dict.fromkeys(_phrase(t) for t in terms) if p])
        used |= words
    for w in dict.fromkeys(_words(query)):
        if w in used or w in STOP or (len(w) < 2 and not w.isdigit()):
            continue
        groups.append([_phrase(w)])
    return groups


def fts_query(groups: list[list[str]], every: bool) -> str:
    parts = ["(" + " OR ".join(g) + ")" if len(g) > 1 else g[0] for g in groups]
    return (" AND " if every else " OR ").join(parts)


def _filters(language, organisation, year_from, year_to) -> tuple[str, list]:
    sql, args = [], []
    if language:
        sql.append("d.language = ?")
        args.append(str(language).strip().lower()[:2])
    if organisation:
        sql.append("d.search_key LIKE ?")
        args.append(f"%{_key(str(organisation))}%")
    if year_from:
        sql.append("d.year >= ?")
        args.append(int(year_from))
    if year_to:
        sql.append("d.year <= ?")
        args.append(int(year_to))
    return "".join(f" AND {s}" for s in sql), args


def excerpt(text: str, groups: list[list[str]], size: int = SHOWN) -> str:
    """At most about size characters of a passage, around the place where most query words are, cut at words."""
    if len(text) <= size:
        return text
    low = plain(text)
    words = {w for g in groups for p in g for w in p.strip('"').split()}
    hits = sorted(m.start() for w in words for m in re.finditer(rf"\b{re.escape(w)}", low)) or [0]
    best = max(hits, key=lambda h: sum(h <= x < h + size * 0.7 for x in hits))
    start = max(0, min(best - size // 5, len(text) - size))
    end = start + size
    if start:
        start = text.find(" ", start) + 1 or start
    if end < len(text):
        end = text.rfind(" ", start, end) if text.rfind(" ", start, end) > start else end
    return ("…" if start else "") + text[start:end].strip() + ("…" if end < len(text) else "")


def search(query: str, language: str | None = None, organisation: str | None = None, year_from: int | None = None,
           year_to: int | None = None, limit: int = 5, index: Path | None = None) -> list[dict]:
    """The best passages for a query (BM25), each with its document's metadata and an excerpt of at most about 800
    characters. Passages that hold every word of the query (or an equivalent) come first, then the others. Raises
    IndexMissing when there is no index."""
    limit = max(1, min(int(limit or 5), MAX_LIMIT))
    groups = query_groups(query)
    if not groups:
        return []
    where, args = _filters(language, organisation, year_from, year_to)
    sql = ("SELECT passages.doc_id, passages.page, passages.text, bm25(passages, 0, 0, 0, 0, 0, 0.3, 1.0) AS score, "
           "d.title, d.organisation, d.year, d.language, d.url, d.landing_page, d.licence FROM passages "
           f"JOIN documents d ON d.id = passages.doc_id WHERE passages MATCH ?{where} ORDER BY score LIMIT ?")
    out, seen = [], set()
    with _connect(index) as con:
        for every in ((True, False) if len(groups) > 1 else (True,)):
            for row in con.execute(sql, [fts_query(groups, every), *args, limit * 3]):
                key = (row["doc_id"], row["page"])
                # Two overlapping passages of one page: the better one only; and at most two pages of one document,
                # so that one long document does not fill the results.
                if key in seen or sum(k[0] == row["doc_id"] for k in seen) >= 2:
                    continue
                seen.add(key)
                out.append({"id": row["doc_id"], "title": row["title"], "organisation": row["organisation"],
                            "year": row["year"], "page": row["page"], "language": row["language"],
                            "passage": excerpt(row["text"], groups), "url": row["url"] or row["landing_page"],
                            "licence": row["licence"] or "not stated"})
                if len(out) >= limit:
                    return out
    return out


def catalogue(topic: str | None = None, organisation: str | None = None, language: str | None = None,
              index: Path | None = None) -> tuple[list[dict], bool]:
    """The catalogue rows (no text), from the index when it is built, else from the manifests. Returns (rows, whether
    they come from the index)."""
    try:
        with _connect(index) as con:
            rows = [dict(r) for r in con.execute(
                "SELECT id, year, language, organisation, doc_type, title, topics, pages, status, url, licence, "
                "search_key FROM documents ORDER BY id")]
        built = True
    except IndexMissing:
        rows = [{**{k: r.get(k, "") for k in ("id", "year", "language", "organisation", "doc_type", "title", "topics",
                                              "pages", "url", "licence")}, "status": "not indexed",
                 "search_key": _key(" ".join((r.get("title", ""), r.get("organisation", ""), r.get("topics", ""))))}
                for c in collections() for r in c.rows]
        built = False
    if topic:
        want = _key(topic)
        rows = [r for r in rows if want in r["search_key"]]
    if organisation:
        want = _key(organisation)
        rows = [r for r in rows if want in _key(r["organisation"])]
    if language:
        rows = [r for r in rows if str(r["language"]).lower() == language.strip().lower()[:2]]
    for r in rows:
        r.pop("search_key", None)
    return rows, built
