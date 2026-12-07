"""Build the full-text index of the reference documents, for the search_documents tool.

    python build_document_index.py
    python build_document_index.py --docs "<ensa collection>;<wfp collection>" --index <file.sqlite>

Reads the manifest and the files of each collection folder (ENSA_AGENT_DOCS, else documents/; several folders
separated by ";" on Windows, ":" elsewhere; references/extra_collections.csv selects the documents of an extra
collection), extracts the text page by page with pypdf, splits it into passages and writes an SQLite FTS5 index to
ENSA_AGENT_DOCS_INDEX, else documents_index.sqlite in the state folder (see ensa_agent/documents.py). The index is
rebuilt whole each time. Image-only, encrypted, unreadable and missing files are skipped and listed. The index holds
text extracted from the documents: keep it on this computer, never in the repository.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensa_agent import documents  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--docs", default="", help="collection folders, as ENSA_AGENT_DOCS")
    p.add_argument("--index", default="", help="index file, as ENSA_AGENT_DOCS_INDEX")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    paths = [Path(x.strip()) for x in a.docs.split(os.pathsep) if x.strip()] or None
    try:
        s = documents.build(paths, Path(a.index) if a.index else None)
    except (RuntimeError, FileNotFoundError) as e:
        print(e)
        return 1
    print(f"\nIndex: {s['index']} ({s['size_kb']:,} KB, {s['seconds']} s)")
    print(f"{s['documents']} documents indexed, {s['passages']:,} passages, {len(s['skipped'])} skipped; "
          f"manifest fingerprint {s['manifest_fingerprint']}.")
    for x in s["skipped"]:
        print(f"  skipped {x['id']} {x['file']}: {x['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
