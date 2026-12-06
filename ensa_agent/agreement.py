"""Data-sharing agreement lock.

Real tables, those whose build_info.json is not marked synthetic, are used only while a written agreement
with the data owner is recorded on this computer, complete and in force. The record lives outside the
repository: agreement.local.json at the repository root (ignored by Git), or the file named by
ENSA_AGREEMENT. It names the signed document by its SHA-256, so anyone holding the signed copy can
check which agreement covers the data. Synthetic or demo tables never need an agreement.

When the agreement ends, the real tables must go: `python build_agent_data.py --purge` deletes them.

Before the agent sends real aggregates to a model, the agreement must also allow the configured provider
(require_for_model): `allowed_model_providers` lists "anthropic" and/or "local". A local provider is an
openai_compatible server on this computer (localhost) or on a host listed in `allowed_model_hosts`; an Anthropic
proxy set with ENSA_AGENT_BASE_URL must be listed there too.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV = "ENSA_AGREEMENT"
EXAMPLE = "agreement.local.example.json"


class AgreementError(RuntimeError):
    """Real data without a valid agreement."""


def agreement_path() -> Path:
    return Path(os.environ.get(ENV, REPO / "agreement.local.json"))


def is_synthetic(data: Path) -> bool:
    """True when the tables in data are marked as synthetic (invented) by their build."""
    info = data / "build_info.json"
    return info.is_file() and bool(json.loads(info.read_text(encoding="utf-8")).get("synthetic"))


def check_agreement(path: Path | None = None, today: dt.date | None = None) -> dict:
    """The recorded agreement if it is complete and in force; otherwise AgreementError with the reason."""
    path = path or agreement_path()
    today = today or dt.date.today()

    def refuse(why: str) -> AgreementError:
        return AgreementError(f"Refused: real data without a valid data-sharing agreement ({why}). See {EXAMPLE}.")

    if not path.is_file():
        raise refuse(f"no agreement file at {path}")
    try:
        a = json.loads(path.read_text(encoding="utf-8"))
        signed, expires = dt.date.fromisoformat(a["signed_on"]), dt.date.fromisoformat(a["expires_on"])
    except (ValueError, KeyError, TypeError) as exc:
        raise refuse("unreadable agreement file, or dates not in YYYY-MM-DD") from exc
    for field in ("reference", "data_owner", "scope"):
        if not str(a.get(field, "")).strip():
            raise refuse(f"{field} is empty")
    digest = str(a.get("signed_copy_sha256", "")).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise refuse("signed_copy_sha256 must be the SHA-256 of the signed document")
    copy = str(a.get("signed_copy_path", "")).strip()
    if copy:
        if not Path(copy).is_file():
            raise refuse(f"no signed copy at {copy}")
        if hashlib.sha256(Path(copy).read_bytes()).hexdigest() != digest:
            raise refuse("the signed copy does not match signed_copy_sha256")
    if signed > today:
        raise refuse("signed_on is in the future")
    if expires < today:
        raise refuse(f"the agreement expired on {expires}; delete the real tables with: python build_agent_data.py --purge")
    if a.get("covers_sending_aggregates_to_model_provider") is not True:
        raise refuse("the agreement does not cover sending aggregates to the model provider")
    if a.get("provider_does_not_train_on_data") is not True:
        raise refuse("provider_does_not_train_on_data is not confirmed")
    if not a.get("authorised_roles"):
        raise refuse("authorised_roles is empty")
    if str(a.get("exclusions", "")).strip():
        raise refuse("exclusions are not supported yet: the tables could hold excluded data")
    return a


def require(data: Path) -> None:
    """Stop unless the tables in data are synthetic or covered by a valid agreement."""
    if not is_synthetic(data):
        check_agreement()


def check_provider(a: dict, cfg=None) -> None:
    """Stop unless the agreement allows the model provider of cfg (by default, of the environment)."""
    from . import llm

    def refuse(why: str) -> AgreementError:
        return AgreementError(f"Refused: real data with a model provider the agreement does not allow ({why}). See {EXAMPLE}.")

    try:
        cfg = cfg or llm.settings()
    except llm.ProviderError as e:
        raise refuse(str(e)) from None
    allowed = {str(p).strip().lower() for p in a.get("allowed_model_providers") or [] if str(p).strip()}
    hosts = [str(h).strip().lower() for h in a.get("allowed_model_hosts") or []]
    if not allowed:
        raise refuse('allowed_model_providers is empty: list "anthropic" or "local"')
    if cfg.provider == "anthropic":
        if "anthropic" not in allowed:
            raise refuse("anthropic is not in allowed_model_providers")
        if cfg.host != llm.ANTHROPIC_HOST and cfg.host not in hosts:
            raise refuse(f"the model calls would go to {cfg.host or 'an unknown host'}, which allowed_model_hosts does not list")
        return
    if not llm.is_local(cfg, hosts):
        raise refuse(f"{cfg.host or 'the base URL'} is neither this computer nor a host listed in allowed_model_hosts")
    if "local" not in allowed:
        raise refuse("local is not in allowed_model_providers")


def require_for_model(data: Path, cfg=None) -> None:
    """Stop unless the tables in data are synthetic, or covered by a valid agreement that allows the model provider."""
    if not is_synthetic(data):
        check_provider(check_agreement(), cfg)


def purge(data: Path) -> int:
    """Delete the real tables in data (for example when the agreement ends) and return how many entries went.
    Synthetic tables are left alone."""
    if not data.exists() or is_synthetic(data):
        return 0
    n = 0
    # Empty the folder rather than delete it: OneDrive and open editors can lock a folder, not its files.
    for f in data.iterdir():
        shutil.rmtree(f) if f.is_dir() else f.unlink()
        n += 1
    return n
