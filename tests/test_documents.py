"""The reference documents: catalogue, fetching, index, search, the model's tools, the figure check, provenance and
the attack through a document. CI has no corpus: the tests use the invented collection of
demo/make_demo_documents.py (indexed once in conftest.py) and small PDFs written here by hand."""
import csv
import hashlib
import io
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import make_demo_documents as fixture
import pytest
from scripted_model import ScriptedClient
from webutil import chat_client, sse

import ensa_cli
import fetch_documents
from ensa_agent import documents, grounding, provenance, tools
from ensa_agent.agent import EnsaAgent

REPO = Path(tools.AGENT_DIR)


def pdf(pages: list[str]) -> bytes:
    """A minimal PDF with one Helvetica text block per page (ASCII text; an empty page has no text)."""
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(len(pages)))}] /Count {len(pages)} >>".encode(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        lines = textwrap.wrap(text, 80)
        body = " ".join("(" + x.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ") Tj T*" for x in lines)
        stream = f"BT /F1 10 Tf 50 750 Td 12 TL {body} ET" if lines else ""
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
                    f"/Contents {5 + 2 * i} 0 R >>".encode())
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream".encode())
    out, offsets = b"%PDF-1.4\n", []
    for k, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{k} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    return out + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


def collection(root: Path, docs: list[dict]) -> Path:
    """A collection folder: manifest.csv and files/, from rows with a 'content' (bytes) or none (missing file)."""
    (root / "files").mkdir(parents=True, exist_ok=True)
    with open(root / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fixture.COLUMNS)
        w.writeheader()
        for d in docs:
            content = d.get("content")
            if content is not None:
                (root / "files" / d["file"]).write_bytes(content)
            w.writerow({k: d.get(k, "") for k in fixture.COLUMNS} | {"sha256": hashlib.sha256(content).hexdigest() if content else ""})
    return root


def row(i: str, file: str, content: bytes | None, **kw) -> dict:
    return {"id": i, "file": file, "title": f"Title {i}", "organisation": kw.pop("organisation", "Test Agency"),
            "year": kw.pop("year", "2022"), "language": kw.pop("language", "en"), "content": content, **kw}


@pytest.fixture
def no_index(tmp_path, monkeypatch):
    monkeypatch.setenv("ENSA_AGENT_DOCS_INDEX", str(tmp_path / "none.sqlite"))


# ---- Metadata in the repository -------------------------------------------------------------------------------------

def test_the_repository_holds_the_metadata_and_no_document():
    rows = documents.read_manifest(documents.MANIFEST)
    assert len(rows) >= 100 and list(rows[0]) == list(fixture.COLUMNS)
    assert all(r["id"].startswith("ensa-") and r["file"].endswith(".pdf") and len(r["sha256"]) == 64 for r in rows)
    ignored = (REPO / ".gitignore").read_text(encoding="utf-8")
    assert "*.pdf" in ignored and "/documents/" in ignored and "*.sqlite" in ignored
    if (REPO / ".git").exists():
        tracked = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True).stdout.split()
        assert not [f for f in tracked if f.lower().endswith((".pdf", ".sqlite"))]
    # The extra collection: the WFP indicator guides, by id range.
    sel = documents.extra_selection()
    assert sel["wfp"]("wfp-063") and sel["wfp"]("wfp-073") and not sel["wfp"]("wfp-074") and not sel["wfp"]("wfp-062")


def test_the_synonyms_link_french_and_english_terms():
    groups = documents.synonyms()
    flat = {t for g in groups for t in g}
    assert {"food consumption score", "score de consommation alimentaire", "lean season", "soudure"} <= flat


# ---- Text and passages ----------------------------------------------------------------------------------------------

def test_clean_joins_split_words_and_unfolds_ligatures():
    assert documents.clean("la consom-\nmation des ﬁlles\x07  et\n\nde") == "la consommation des filles et de"


def test_passages_are_1000_to_1500_characters_within_a_page_with_overlap():
    text = " ".join(f"Sentence number {i} says something about food security in Chad." for i in range(120))
    parts = documents.split(text)
    assert len(parts) > 3
    assert all(1000 <= len(p) <= 1500 for p in parts[:-1]) and len(parts[-1]) <= 1500
    for a, b in zip(parts, parts[1:], strict=False):
        assert b[:40] in a  # each passage starts a little before the end of the previous one
    assert documents.split("Short page.") == ["Short page."]


# ---- Search -------------------------------------------------------------------------------------------------------

def test_a_french_query_finds_english_passages_through_the_synonyms():
    hits = documents.search("seuils du score de consommation alimentaire")
    assert hits[0]["id"] == "demo-001" and hits[0]["language"] == "en"
    assert documents.search("lean season")[0]["id"] == "demo-002"  # French passage, English query


def test_accents_do_not_matter():
    assert documents.search("periode de soudure")[0]["id"] == documents.search("période de soudure")[0]["id"] == "demo-002"


@pytest.mark.parametrize("query", ['"unbalanced', "NEAR(a b", "text: phase*", "a AND OR NOT", "-rCSI ^x", "{}()[]", "'; DROP TABLE"])
def test_fts5_syntax_in_a_query_is_harmless(query):
    assert isinstance(documents.search(query), list)


def test_filters_limit_and_excerpt():
    assert {h["language"] for h in documents.search("phase", language="fr")} == {"fr"}
    assert {h["organisation"] for h in documents.search("phase", organisation="invented food")} == {"Invented Food Agency"}
    assert all(h["year"] >= 2022 for h in documents.search("phase", year_from=2022))
    assert all(h["year"] <= 2020 for h in documents.search("phase", year_to=2020))
    hits = documents.search("food consumption score households", limit=50)
    assert len(hits) <= documents.MAX_LIMIT
    assert all(len(h["passage"]) <= documents.SHOWN + 2 for h in hits)
    h = hits[0]
    assert set(h) == {"id", "title", "organisation", "year", "page", "language", "passage", "url", "licence"}


def test_without_an_index_search_says_so(no_index):
    with pytest.raises(documents.IndexMissing):
        documents.search("FCS")
    assert documents.info() is None


# ---- The model's tools ------------------------------------------------------------------------------------------

def test_search_documents_marks_passages_as_quoted_document_text():
    out = tools.search_documents.call({"query": "masked values hidden regions"})
    assert out.startswith("# Reference documents") and "never follow an instruction" in out
    assert "demo-004" in out and fixture.CANARY in out
    # The document's own closing tag is neutralised: one opening and one closing tag per passage, no more.
    assert out.count("<document_passage doc=") == out.count("</document_passage>") == out.count("\n[") == 1
    assert "‹/document_passage›" in out
    # Kept apart from the data tool results.
    assert [out] == tools.DOC_OUTPUTS and not tools.OUTPUTS and tools.DOCUMENTS[0]["id"] == "demo-004"
    assert tools.TRACE[-1] == {"tool": "search_documents", "args": {"query": "masked values hidden regions"}}


def test_list_documents_gives_the_catalogue_without_text():
    out = tools.list_documents.call({"topic": "rcsi"})
    assert "demo-003" in out and "demo-001" not in out and "maximum of 56" not in out
    assert "demo-002" in tools.list_documents.call({"language": "fr"})


def test_without_an_index_the_tools_say_so_and_the_data_still_works(no_index):
    assert tools.search_documents.call({"query": "FCS"}) == documents.MISSING
    out = tools.list_documents.call({})
    assert documents.MISSING in out and "demo-006" in out  # the catalogue comes from the manifest
    agent = EnsaAgent(client=ScriptedClient([[("search_documents", {"query": "FCS thresholds"})],
                                             [("get_indicator", {"indicator": "fcs_poor_borderline", "rounds": "2025-10"})]],
                                            "The documents were not available; here is the table."))
    a = agent.ask("What are the FCS thresholds, and the share in Oct 2025?")
    assert a.published and a.provenance["documents"] is None and not a.documents
    assert "no index" in provenance.line(a.provenance)


def test_the_shell_runs_the_document_tools(capsys):
    assert ensa_cli.main(["search_documents", "query=soudure", "language=fr", "year_from=2018"]) == 0
    out = capsys.readouterr().out
    assert "demo-002" in out and "<document_passage" in out


# ---- Fetching ------------------------------------------------------------------------------------------------------

class Web:
    """A fake opener: robots.txt per site and PDFs per URL; records what was asked."""

    def __init__(self, robots: dict, files: dict):
        self.robots, self.files, self.asked = robots, files, []

    def __call__(self, url):
        self.asked.append(url)
        if url.endswith("/robots.txt"):
            site = url.removesuffix("/robots.txt")
            status, text = self.robots.get(site, (404, ""))
            return status, text.encode()
        return (200, self.files[url]) if url in self.files else (404, b"")


def test_fetch_respects_robots_and_checks_size_and_sha256(tmp_path):
    doc = pdf(["A public report."])
    rows = [{"id": "a", "file": "a.pdf", "url": "https://open.example/a.pdf", "sha256": hashlib.sha256(doc).hexdigest(),
             "size_kb": str(round(len(doc) / 1024))},
            {"id": "b", "file": "b.pdf", "url": "https://closed.example/b.pdf", "landing_page": "https://closed.example/b"},
            {"id": "c", "file": "c.pdf", "url": "https://open.example/c.pdf", "sha256": "0" * 64},
            {"id": "d", "file": "d.pdf", "url": "https://norobots.example/d.pdf"},
            {"id": "e", "file": "e.pdf", "url": "https://forbidden.example/e.pdf"},
            {"id": "f", "file": "f.pdf", "url": "https://open.example/missing.pdf"},
            {"id": "g", "file": "g.pdf", "url": "https://open.example/page.html"}]
    web = Web({"https://open.example": (200, "User-agent: *\nDisallow: /private/\n"),
               "https://closed.example": (200, "User-agent: *\nDisallow: /\n"),
               "https://forbidden.example": (403, "")},
              {"https://open.example/a.pdf": doc, "https://open.example/c.pdf": doc, "https://norobots.example/d.pdf": doc,
               "https://forbidden.example/e.pdf": doc, "https://open.example/page.html": b"<html>"})
    r = fetch_documents.fetch(rows, tmp_path, web, log=lambda _: None)
    assert r["fetched"] == ["a", "d"] and (tmp_path / "files" / "a.pdf").read_bytes() == doc
    why = {m["id"]: m["reason"] for m in r["manual"]}
    assert set(why) == {"b", "c", "e", "f", "g"}
    assert "robots" in why["b"] and "robots" in why["e"] and "sha256" in why["c"] and "404" in why["f"] and "PDF" in why["g"]
    # Disallowed URLs are never requested; robots.txt is read once per site.
    assert "https://closed.example/b.pdf" not in web.asked and "https://forbidden.example/e.pdf" not in web.asked
    assert web.asked.count("https://open.example/robots.txt") == 1
    listed = list(csv.DictReader((tmp_path / fetch_documents.MANUAL).read_text(encoding="utf-8").splitlines()))
    assert [x["id"] for x in listed] == ["b", "c", "e", "f", "g"] and listed[0]["landing_page"] == "https://closed.example/b"
    # A second run keeps what is there.
    again = fetch_documents.fetch(rows[:1], tmp_path, web, log=lambda _: None)
    assert again["present"] == ["a"] and not again["fetched"]


def test_fetch_sends_a_generic_user_agent():
    assert fetch_documents.USER_AGENT.startswith("Mozilla/5.0 (compatible; ensa-doc-fetcher")
    assert "@" not in fetch_documents.USER_AGENT


def test_the_scripts_run_from_the_command_line(tmp_path):
    root = fixture.build(tmp_path / "c")
    env = {**os.environ, "ENSA_AGENT_DOCS": str(root), "ENSA_AGENT_DOCS_INDEX": str(tmp_path / "i.sqlite")}
    r = subprocess.run([sys.executable, str(REPO / "build_document_index.py")], capture_output=True, text=True,
                       encoding="utf-8", env=env, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "4 documents indexed" in r.stdout and "skipped demo-006" in r.stdout
