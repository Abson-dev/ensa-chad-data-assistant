"""Checks on the real tables, on the maintainer's computer only: ENSA_TEST_REAL_DATA=1 python -m pytest."""
import os
from pathlib import Path

import pandas as pd
import pytest

from ensa_agent import tools

pytestmark = pytest.mark.skipif(os.environ.get("ENSA_TEST_REAL_DATA") != "1", reason="needs the real tables")
HARMONIZATION = Path(os.environ.get("ENSA_HARMONIZATION", tools.AGENT_DIR.parent / "harmonization"))


def test_real_tables_are_not_labelled_synthetic():
    assert not tools.build_info().get("synthetic")


def test_national_estimate_matches_the_dashboard():
    """The agent's Python and the dashboard's R compute the same figure from the same files."""
    app = HARMONIZATION / "app" / "data" / "indicators_by_round.csv"
    if not app.exists():
        pytest.skip("dashboard data not built")
    a = pd.read_csv(app, dtype={"round_id": str}).set_index("round_id")
    ref = a.fcs_poor_w.where(a.weighted_available, a.fcs_poor_u)
    ind = pd.read_csv(tools.DATA / "indicators.csv", dtype={"round_id": str})
    got = ind.query("indicator == 'fcs_poor' and breakdown == 'national'").set_index("round_id").value
    assert (got.reindex(ref.index) - ref).abs().max() < 1e-3


def test_stata_check_shows_no_mismatch():
    st = pd.read_csv(tools.DATA / "stata_by_round.csv")
    assert st["mismatch"].fillna(0).sum() == 0 and not st["status"].eq("MISMATCH").any()


def test_no_real_household_identifier_reaches_any_table():
    core = HARMONIZATION / "output" / "ensa_core.csv"
    if not core.exists():
        pytest.skip("harmonised files not available")
    ids = pd.read_csv(core, usecols=["uuid"])["uuid"].sample(300, random_state=1).tolist()
    for f in tools.DATA.rglob("*"):
        if f.is_file():
            text = f.read_text(encoding="utf-8", errors="ignore")
            assert not any(i in text for i in ids), f"household id in {f.name}"
