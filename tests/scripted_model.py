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
    last message is the user's text) starts the script again. `replies`, when set, are returned in order instead."""

    def __init__(self, script, answer="Done."):
        self.script, self.answer = script, answer
        self.calls = []
        self.replies = None
        self.step = 0
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        if isinstance(kw["messages"][-1]["content"], str):
            self.step = 0
        if self.replies is not None:
            return self.replies.pop(0)
        step, self.step = self.step, self.step + 1
        if step < len(self.script):
            blocks = [NS(type="tool_use", id=f"toolu_{step}_{i}", name=name, input=args)
                      for i, (name, args) in enumerate(self.script[step])]
            return NS(content=blocks, stop_reason="tool_use", usage=usage())
        return NS(content=[text(self.answer)], stop_reason="end_turn", usage=usage())
