"""Ask the ENSA data assistant from the command line.

    python ask.py "Which regions had the highest share of poor or borderline FCS in Oct 2025?"
    python ask.py            # interactive: type questions, 'reset' to start over, 'quit' to leave

Options: --sources prints the tool calls behind each answer.
Needs an Anthropic API key (ANTHROPIC_API_KEY) or a profile from `ant auth login`, or another model provider set
with ENSA_AGENT_PROVIDER (see README.md).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import anthropic  # noqa: E402

from ensa_agent import agreement, llm, provenance, tools  # noqa: E402
from ensa_agent.agent import MODEL, EnsaAgent  # noqa: E402


def found_message(g: dict) -> str:
    """Say that the figures were found, and how many were not checked (small whole numbers and years, and figures
    whose unit could not be checked). Figures from the documents are named apart (documents_message)."""
    if g.get("from_documents"):
        others = g["checked"] > len(g["from_documents"])
        return "The other figures of this answer were found in the data tool results." if others else ""
    found = ("The figure of this answer was found in the tool results" if g["checked"] == 1
             else f"All {g['checked']} figures of this answer were found in the tool results")
    parts = []
    if g.get("skipped"):
        parts.append(f"{g['skipped']} not checked: small whole numbers and years")
    if g.get("unit_unchecked"):
        parts.append(f"{g['unit_unchecked']} with a unit not checked")
    return found + (f" ({'; '.join(parts)})." if parts else ".")


def show(answer, sources: bool) -> None:
    print("\n" + answer.text + "\n")
    g = answer.grounding
    if g["ok"] and g["checked"] and found_message(g):
        print(found_message(g))
    if g["unverified"]:
        print("Not found in the tool results, check before use: " + ", ".join(g["unverified"]))
    if g["from_question"]:
        print("From the question or an earlier turn, not checked: " + ", ".join(g["from_question"]))
    if g.get("from_documents"):
        print("From the reference documents, not the data (attributed to their document, not checked against the "
              "tables): " + ", ".join(g["from_documents"]))
    if g.get("unit_mismatch"):
        print("Wrong unit, check before use (a percentage found only as a count, or a count only as a percentage): "
              + ", ".join(g["unit_mismatch"]))
    for sentence in g.get("direction_mismatch", []):
        print(f"The direction does not match the figures, check before use: \"{sentence}\"")
    if answer.caveats:
        print("Caveats:\n" + "\n".join(f"  - {c}" for c in answer.caveats))
    if answer.documents:
        print("Documents cited:")
        for d in answer.documents:
            pages = ", ".join(map(str, d["pages"]))
            print(f"  - {d['title']}, {d['organisation']}, {d['year']}, p. {pages}: {d['url']}")
    if answer.provenance:
        print(provenance.line(answer.provenance))
    if g["checked"] or answer.caveats or answer.provenance:
        print()
    if sources and answer.tool_calls:
        print("Sources (tool calls):")
        for c in answer.tool_calls:
            args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
            print(f"  - {c['tool']}({args})")
    print(f"[{MODEL} · {answer.input_tokens:,} input / {answer.output_tokens:,} output tokens]\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question", nargs="*", help="question; omit for interactive mode")
    p.add_argument("--sources", action="store_true", help="print the tool calls behind each answer")
    a = p.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # accented region names on the Windows console
    if not (tools.DATA / "indicators.csv").exists():
        print(f"Agent data not found in {tools.DATA}. Run first: python build_agent_data.py")
        return 1
    try:
        agent = EnsaAgent()
    except anthropic.AnthropicError as e:
        print(f"Could not create the API client: {e}\nSet ANTHROPIC_API_KEY or run `ant auth login`.")
        return 1
    except (llm.ProviderError, agreement.AgreementError) as e:
        print(e)
        return 1

    def run(q: str) -> None:
        try:
            show(agent.ask(q), a.sources)
        except anthropic.AuthenticationError:
            print("Authentication failed: check ANTHROPIC_API_KEY.")
        except anthropic.RateLimitError:
            print("Rate limited: wait a minute and ask again.")
        except anthropic.APIConnectionError:
            print("Network error: check the internet connection.")
        except anthropic.APIStatusError as e:
            print(f"API error {e.status_code}: {e.message}")
        except llm.ProviderError as e:
            print(e)
        except TypeError as e:
            if "authentication" not in str(e):
                raise
            print("No API credentials found. Set ANTHROPIC_API_KEY (see README.md) or run `ant auth login`.")

    if a.question:
        run(" ".join(a.question))
        return 0
    print("ENSA Chad data assistant. Type a question; 'reset' clears the conversation, 'quit' exits.\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if q.lower() in ("quit", "exit", "q"):
            return 0
        if q.lower() == "reset":
            agent.reset()
            print("Conversation cleared.\n")
        elif q:
            run(q)


if __name__ == "__main__":
    sys.exit(main())
