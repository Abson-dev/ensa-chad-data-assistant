"""A stand-in for the Anthropic client: it replays scripted tool calls, which the agent's own loop runs through the
real tools, so the tests exercise the whole loop (tools, results, publishing, streaming) with no API key. It says
nothing about how the real model would choose; the live evals (evals/run_evals.py) do that."""
from types import SimpleNamespace as NS


def text(s):
    return NS(type="text", text=s)


def usage():
    return NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)


class ScriptedClient:
    """script = a list of steps; a step is [(tool name, arguments), ...]; `answer` is the final text.

    Each call of beta.messages.create returns the next step as tool calls, then the answer. A new question (the
    last message is the user's text after a question and answer of the history, or none) starts the script again.
    The server's request to correct an answer (the user's text right after this model's reply) does not: it gets
    `revision` when set, else the answer again. `replies`, when set, are returned in order instead."""

    def __init__(self, script, answer="Done."):
        self.script, self.answer = script, answer
        self.calls = []
        self.replies = None
        self.revision = None
        self.step = 0
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        msgs = kw["messages"]
        correction = len(msgs) > 1 and msgs[-2]["role"] == "assistant" and not isinstance(msgs[-2]["content"], str)
        if isinstance(msgs[-1]["content"], str) and not correction:
            self.step = 0
        if self.replies is not None:
            return self.replies.pop(0)
        if correction and isinstance(msgs[-1]["content"], str) and self.revision is not None:
            return NS(content=[text(self.revision)], stop_reason="end_turn", usage=usage())
        step, self.step = self.step, self.step + 1
        if step < len(self.script):
            blocks = [NS(type="tool_use", id=f"toolu_{step}_{i}", name=name, input=args)
                      for i, (name, args) in enumerate(self.script[step])]
            return NS(content=blocks, stop_reason="tool_use", usage=usage())
        return NS(content=[text(self.answer)], stop_reason="end_turn", usage=usage())
