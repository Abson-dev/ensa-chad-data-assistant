"""The ENSA data assistant: a model with read-only tools over the aggregate and metadata tables.

The tool loop is explicit: ask the model, run the tools it calls, send back their results, until it answers, with
at most max_tool_rounds model calls and the time allowed for a question (limits.json). The model is reached through
a provider (llm.py): Anthropic by default, or an OpenAI-compatible server such as a local model. When the figure check
finds a change written in the wrong direction or a figure in the wrong unit, the answer goes back to the model once
to be corrected, within the same limits.
"""
from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import agreement, followups, grounding, llm, results, tools

try:
    MODEL = llm.settings().model
except llm.ProviderError:
    MODEL = os.environ.get("ENSA_AGENT_MODEL", "")
EFFORT = os.environ.get("ENSA_AGENT_EFFORT", "high")
SYSTEM = (Path(__file__).with_name("system_prompt.md")).read_text(encoding="utf-8")
MAX_TOKENS = 16000


@dataclass
class Answer:
    text: str
    tool_calls: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    refused: bool = False
    published: dict | None = None
    # Which figures of the answer were found in this question's tool results, with their unit, which only in the
    # reference documents it searched, and whether the changes it writes go the way their figures go (grounding.check).
    grounding: dict = field(default_factory=grounding.empty)
    # The caveats of every tool result of the question, shown to the reader whatever the model wrote or published.
    caveats: list[str] = field(default_factory=list)
    # Part of input_tokens read from or written to the prompt cache, for the cost of a question (evals).
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    # Where the tables of the answer come from: tools and arguments, rounds, data and assistant versions
    # (tools.provenance); empty when no table was made.
    provenance: dict = field(default_factory=dict)
    # The figure check sent a first answer back to be corrected (revision_request).
    revised: bool = False
    # The reference documents the answer cites, among those its searches returned (tools.cited_documents): id,
    # title, organisation, year, pages, link and licence.
    documents: list[dict] = field(default_factory=list)
    # Two or three questions the reader may ask next, built by the server from the tool calls (followups.py); none
    # after a refusal or an answer stopped at a limit.
    followups: list[str] = field(default_factory=list)


REVISE = ("Check of your answer by the server, before the reader sees it:\n{items}\nCorrect each of these from the tool "
          "results of this question, or remove the claim, then give your whole answer again.")


def revision_request(g: dict) -> str:
    """What the server sends back when the figure check finds a change written in the wrong direction or a figure in
    the wrong unit; empty when there is nothing to correct. Figures not found are shown to the reader, not sent back."""
    items = [f'- "{s}": the direction word does not match the order of its two figures.' for s in g["direction_mismatch"]]
    items += [f"- {x}: the tool results give it only in the other unit (a percentage as a count, or a count as a "
              "percentage)." for x in g["unit_mismatch"]]
    return REVISE.format(items="\n".join(items)) if items else ""


class EnsaAgent:
    """Multi-turn assistant. Each question runs a tool loop; earlier questions and answers are kept
    as conversation history so follow-ups ("and in Batha?") work."""

    def __init__(self, client=None, max_iterations: int | None = None, provider=None):
        """client: an Anthropic client (tests pass a scripted one); provider: any llm provider. Without either, the
        provider of the environment (llm.settings), whose calls must not outlive the time allowed for a question."""
        if provider is None:
            cfg = llm.settings(default_timeout=tools.LIMITS["seconds_per_question"])
            provider = llm.make_provider(cfg, client=client)
        # Real aggregates go to the model only if the agreement allows this provider.
        agreement.require_for_model(tools.DATA, getattr(provider, "cfg", None))
        self.provider = provider
        self.client = getattr(provider, "client", None)
        self.max_iterations = max_iterations or tools.LIMITS["max_tool_rounds"]
        self.history: list[dict] = []

    def _run_tools(self, reply: llm.Reply) -> list[llm.ToolResult]:
        """Run the tool calls of a turn, in order. A wrong call becomes an error result the model can act on."""
        by_name = {t.name: t for t in tools.TOOLS}
        out = []
        for call in reply.tool_calls:
            if call.error:
                out.append(llm.ToolResult(call, call.error, True))
            elif call.name not in by_name:
                out.append(llm.ToolResult(call, f"Error: no tool named '{call.name}'.", True))
            else:
                try:
                    out.append(llm.ToolResult(call, str(by_name[call.name].call(call.arguments))))
                except Exception as exc:  # a tool error goes back to the model, as the SDK's tool runner did
                    out.append(llm.ToolResult(call, repr(exc), True))
        return out

    def ask(self, question: str, on_event: Callable[[dict], None] | None = None) -> Answer:
        tools.begin_question(on_event)
        deadline = time.monotonic() + tools.LIMITS["seconds_per_question"]
        messages = self.history + [{"role": "user", "content": question}]
        definitions = llm.tool_definitions(tools.TOOLS)
        last, usage, timed_out, revised = None, llm.Usage(), False, False
        earlier = [m["content"] for m in self.history if isinstance(m.get("content"), str)]
        for i in range(self.max_iterations):
            last = self.provider.complete(SYSTEM, messages, definitions, MAX_TOKENS)
            for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens"):
                setattr(usage, k, getattr(usage, k) + getattr(last.usage, k))
            if time.monotonic() > deadline:
                timed_out = True
                break
            if last.stop_reason == "pause_turn":  # the server has not finished the turn: send it back to continue
                messages = messages + self.provider.assistant_message(last)
                continue
            if last.stop_reason != "tool_use" or not last.tool_calls:
                # One chance, if a model call is left, to correct a change in the wrong direction or a wrong unit.
                if not revised and last.stop_reason == "end_turn" and last.text and i < self.max_iterations - 1:
                    request = revision_request(grounding.check(last.text, list(tools.OUTPUTS),
                                                               unchecked=[question] + earlier,
                                                               documents=list(tools.DOC_OUTPUTS)))
                    if request:
                        revised = True
                        messages = messages + self.provider.assistant_message(last) + [{"role": "user", "content": request}]
                        continue
                break
            messages = messages + self.provider.assistant_message(last) + self.provider.tool_results(self._run_tools(last))

        if last is None:
            return Answer("No response from the model.", list(tools.TRACE), caveats=tools.caveats())
        if last.stop_reason == "refusal":
            text = "The model declined this request."
            refused = True
        else:
            text = last.text
            refused = False
            if last.stop_reason == "max_tokens":
                text += "\n\n[Answer cut off at the token limit.]"
            elif timed_out or last.stop_reason in ("tool_use", "pause_turn"):
                # A question that uses up its time or its tool rounds says so rather than end on nothing.
                text = (text + "\n\n[Stopped at the limit for one question: narrow it and ask again.]").strip()
        # Every figure of the answer must come from this question's tool results. The instructions are not a source
        # (a fact they state must come back from a tool), and neither are the question and the earlier turns: a
        # figure found only there is reported apart, and so is one found only in the reference documents.
        checked = grounding.empty()
        if text and not refused:
            checked = grounding.check(text, list(tools.OUTPUTS), unchecked=[question] + earlier,
                                      documents=list(tools.DOC_OUTPUTS))
        # Follow-ups only after a whole answer: not after a refusal, nor an answer cut off or stopped at a limit.
        complete = bool(text) and not refused and last.stop_reason in ("end_turn", "stop_sequence") and not timed_out
        # Keep only the question and the final answer in the history (append-only).
        self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": text or "(no text)"}]
        published = tools.PUBLISHED[0] if tools.PUBLISHED else results.default_publication(
            tools.RESULTS, tools._table("rounds.csv")["round"].tolist(), tools.LIMITS)
        if published:  # the table or chart carries where it comes from, wherever it is shown
            published = {**published, "provenance": tools.provenance(published["result_id"])}
        return Answer(text, list(tools.TRACE), usage.input_tokens, usage.output_tokens, refused, published, checked,
                      tools.caveats(), cache_read_tokens=usage.cache_read_tokens,
                      cache_creation_tokens=usage.cache_creation_tokens,
                      provenance=tools.provenance(), revised=revised,
                      documents=tools.cited_documents(text) if text and not refused else [],
                      followups=followups.build(question, list(tools.TRACE)) if complete else [])

    def reset(self) -> None:
        self.history.clear()
