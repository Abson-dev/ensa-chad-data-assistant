"""Test setup. By default the suite builds its tables from the invented survey in demo/, with the real
build_agent_data.py, so it runs on a clean checkout with no data and no API key.

With ENSA_TEST_REAL_DATA=1 it runs on the tables in data/ instead, and adds the checks in test_real_data.py.
"""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "web", REPO / "tests", REPO / "demo", REPO / "evals"):
    sys.path.insert(0, str(p))

REAL = os.environ.get("ENSA_TEST_REAL_DATA") == "1"
# The web app's accounts and daily counts go to a temporary folder, not to the state folder of this computer.
_state = Path(tempfile.mkdtemp(prefix="ensa_state_"))
atexit.register(shutil.rmtree, _state, ignore_errors=True)
os.environ["ENSA_AGENT_STATE"] = str(_state)
if not REAL:
    # Before any test imports ensa_agent.tools, which reads the data folder when it is imported.
    import make_demo_data

    _root = Path(tempfile.mkdtemp(prefix="ensa_tests_"))
    atexit.register(shutil.rmtree, _root, ignore_errors=True)
    make_demo_data.build(_root / "data", keep_inputs=_root)
    os.environ["ENSA_AGENT_DATA"] = str(_root / "data")
    os.environ["ENSA_TEST_INPUTS"] = str(_root / "harmonization")


# The reference documents: the invented collection of demo/make_demo_documents.py, indexed once for the session (the
# real collection is never in CI). Tests that need another index or none set ENSA_AGENT_DOCS_INDEX themselves.
import make_demo_documents  # noqa: E402

from ensa_agent import documents as _documents  # noqa: E402

_docs = Path(tempfile.mkdtemp(prefix="ensa_docs_"))
atexit.register(shutil.rmtree, _docs, ignore_errors=True)
os.environ["ENSA_AGENT_DOCS"] = str(make_demo_documents.build(_docs / "collection"))
os.environ["ENSA_AGENT_DOCS_INDEX"] = str(_docs / "documents_index.sqlite")
_documents.build(log=lambda _: None)


@pytest.fixture(autouse=True)
def fresh_question():
    from ensa_agent import tools

    tools.begin_question()


@pytest.fixture
def rows():
    """A tool's table from the result store, and its text."""
    from ensa_agent import tools

    def run(tool, **kw):
        out = tool.call(kw)
        assert out.startswith("result_id:"), out[:200]
        return tools.RESULTS[out.split()[1]]["rows"], out

    return run
