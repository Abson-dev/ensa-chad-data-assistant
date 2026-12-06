"""The data-sharing agreement lock: real tables need a complete agreement in force; synthetic ones never do."""
import datetime as dt
import hashlib
import json

import pytest

from ensa_agent import agreement

TODAY = dt.date(2027, 3, 1)
SIGNED = b"signed agreement, scanned"


def valid(tmp_path, **change):
    copy = tmp_path / "signed.pdf"
    copy.write_bytes(SIGNED)
    a = {"reference": "Agreement 2027-01", "data_owner": "Data owner, head of statistics", "signed_on": "2027-01-15",
         "expires_on": "2027-12-31", "scope": "Survey aggregates, all rounds", "signed_copy_sha256": hashlib.sha256(SIGNED).hexdigest(),
         "signed_copy_path": str(copy), "covers_sending_aggregates_to_model_provider": True,
         "provider_does_not_train_on_data": True, "authorised_roles": ["analyst"], "exclusions": ""}
    a.update(change)
    path = tmp_path / "agreement.local.json"
    path.write_text(json.dumps(a), encoding="utf-8")
    return path


def test_a_complete_agreement_in_force_is_accepted(tmp_path):
    assert agreement.check_agreement(valid(tmp_path), TODAY)["reference"] == "Agreement 2027-01"


@pytest.mark.parametrize(("change", "why"), [
    ({"expires_on": "2027-02-28"}, "expired on 2027-02-28"),
    ({"signed_on": "2027-03-02"}, "in the future"),
    ({"reference": " "}, "reference is empty"),
    ({"data_owner": ""}, "data_owner is empty"),
    ({"scope": ""}, "scope is empty"),
    ({"signed_copy_sha256": "abc"}, "SHA-256 of the signed document"),
    ({"signed_copy_sha256": "0" * 64}, "does not match"),
    ({"signed_copy_path": "no/such/file.pdf"}, "no signed copy"),
    ({"covers_sending_aggregates_to_model_provider": False}, "model provider"),
    ({"provider_does_not_train_on_data": "yes"}, "not confirmed"),
    ({"authorised_roles": []}, "authorised_roles is empty"),
    ({"exclusions": "region X"}, "exclusions are not supported"),
    ({"expires_on": "31/12/2027"}, "YYYY-MM-DD"),
])
def test_an_incomplete_or_ended_agreement_is_refused(tmp_path, change, why):
    with pytest.raises(agreement.AgreementError, match=why):
        agreement.check_agreement(valid(tmp_path, **change), TODAY)


def test_no_agreement_file_is_refused(tmp_path):
    with pytest.raises(agreement.AgreementError, match="no agreement file"):
        agreement.check_agreement(tmp_path / "missing.json", TODAY)


def test_the_example_file_is_refused(tmp_path):
    with pytest.raises(agreement.AgreementError):
        agreement.check_agreement(agreement.REPO / agreement.EXAMPLE, TODAY)


def test_real_tables_need_the_agreement_synthetic_ones_do_not(tmp_path, monkeypatch):
    monkeypatch.setenv(agreement.ENV, str(tmp_path / "missing.json"))
    data = tmp_path / "data"
    data.mkdir()
    (data / "build_info.json").write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    agreement.require(data)
    (data / "build_info.json").write_text(json.dumps({"synthetic": False}), encoding="utf-8")
    with pytest.raises(agreement.AgreementError):
        agreement.require(data)


def test_purge_deletes_real_tables_and_keeps_synthetic_ones(tmp_path):
    data = tmp_path / "data"
    (data / "sub").mkdir(parents=True)
    (data / "table.csv").write_text("a\n1\n", encoding="utf-8")
    (data / "build_info.json").write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    assert agreement.purge(data) == 0 and (data / "table.csv").exists()
    (data / "build_info.json").write_text(json.dumps({"synthetic": False}), encoding="utf-8")
    assert agreement.purge(data) == 3 and data.exists() and not any(data.iterdir())


def test_the_agreement_record_stays_out_of_git():
    ignored = (agreement.REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "agreement.local.json" in ignored


def test_tools_refuse_real_tables_without_an_agreement(tmp_path, monkeypatch):
    from ensa_agent import tools
    monkeypatch.setenv(agreement.ENV, str(tmp_path / "missing.json"))
    (tmp_path / "build_info.json").write_text(json.dumps({"synthetic": False}), encoding="utf-8")
    (tmp_path / "rounds.csv").write_text("round_id\nR1\n", encoding="utf-8")
    monkeypatch.setattr(tools, "DATA", tmp_path)
    with pytest.raises(agreement.AgreementError):
        tools._table("rounds.csv")
