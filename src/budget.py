"""Token-budgeted mini-SWE-agent.

BudgetedAgent is mini-SWE-agent's DefaultAgent with three additions, all done by overriding
`query()`, which the library marks as the place for hooks:

1. Token accounting: input and output tokens of every model call, read from the API's `usage`.
2. A token budget B (Methodology, Section E): before each call, the run stops with exit status
   `TokenBudgetExceeded` if the tokens already used reach B. B counts billed tokens summed over
   calls, not the final context length, because the agent resends its context at every step.
   The call that crosses B is still counted, so a run can end slightly above B.
3. Peak context: the largest `prompt_tokens` of any call, used as the manipulation check.

The same class is reused by every condition so the accounting is identical across conditions.
"""
from __future__ import annotations

from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import FormatError, LimitsExceeded


def _usage(message: dict) -> tuple[int, int]:
    """(prompt_tokens, completion_tokens) of one model message, 0 if the API gave none."""
    response = message.get("extra", {}).get("response") or {}
    usage = response.get("usage") if isinstance(response, dict) else None
    if not usage:
        return 0, 0
    return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


class BudgetedAgent(DefaultAgent):
    def __init__(self, *args, token_budget: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.token_budget = token_budget
        self.tokens_in = 0
        self.tokens_out = 0
        self.peak_prompt_tokens = 0
        self.calls_without_usage = 0

    @property
    def tokens_total(self) -> int:
        return self.tokens_in + self.tokens_out

    def _record(self, message: dict) -> None:
        prompt, completion = _usage(message)
        if prompt == 0 and completion == 0:
            self.calls_without_usage += 1
        self.tokens_in += prompt
        self.tokens_out += completion
        self.peak_prompt_tokens = max(self.peak_prompt_tokens, prompt)

    def query(self) -> dict:
        if 0 < self.token_budget <= self.tokens_total:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "TokenBudgetExceeded",
                    "extra": {"exit_status": "TokenBudgetExceeded", "submission": ""},
                }
            )
        try:
            message = super().query()
        except FormatError as e:
            # The call was billed even though its output could not be parsed.
            self._record(e.messages[0])
            raise
        self._record(message)
        return message

    def token_stats(self) -> dict:
        return {
            "token_budget": self.token_budget,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "tokens_total": self.tokens_total,
            "peak_prompt_tokens": self.peak_prompt_tokens,
            "calls_without_usage": self.calls_without_usage,
        }

    def serialize(self, *extra_dicts) -> dict:
        return super().serialize({"info": {"token_stats": self.token_stats()}}, *extra_dicts)
