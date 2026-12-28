"""Token-budgeted mini-SWE-agent.

BudgetedAgent is mini-SWE-agent's DefaultAgent with three additions, all done by overriding
`query()`, which the library marks as the place for hooks:

1. Token accounting: input and output tokens of every model call, read from the API's `usage`.
2. A token budget B (Methodology, Section E): before each call, the run stops with exit status
   `TokenBudgetExceeded` if the tokens already used reach B. B counts billed tokens summed over
   calls, not the final context length, because the agent resends its context at every step.
   The call that crosses B is still counted, so a run can end slightly above B.
3. Peak context: the largest `prompt_tokens` of any call, used as the manipulation check.
4. Optional pacing, shared across threads, so free tiers stay under their limits instead of hitting
   HTTP 429 and relying on retries. It changes timing only, not what the agent sees.
   - `min_call_interval`: model calls start at least that many seconds apart (requests per minute).
   - `input_tpm`: input tokens sent in any 60 s window stay under this number (input tokens per
     minute). The next call's size is estimated from this agent's last prompt, which grows slowly.

The same class is reused by every condition so the accounting is identical across conditions.
"""
from __future__ import annotations

import collections
import threading
import time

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
    _pace_lock = threading.Lock()
    _last_call = 0.0  # monotonic time of the last model call, shared by all agents in this process
    _window: collections.deque = collections.deque()  # (start time, prompt tokens) of recent calls

    def __init__(self, *args, token_budget: int = 0, min_call_interval: float = 0.0, input_tpm: int = 0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.token_budget = token_budget
        self.min_call_interval = min_call_interval
        self.input_tpm = input_tpm
        self._last_prompt = 0
        self._call_started = 0.0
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
        self._last_prompt = prompt or self._last_prompt
        if self.input_tpm:
            with BudgetedAgent._pace_lock:
                BudgetedAgent._window.append((self._call_started, prompt))

    def query(self) -> dict:
        if 0 < self.token_budget <= self.tokens_total:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "TokenBudgetExceeded",
                    "extra": {"exit_status": "TokenBudgetExceeded", "submission": ""},
                }
            )
        self._pace()
        try:
            message = super().query()
        except FormatError as e:
            # The call was billed even though its output could not be parsed.
            self._record(e.messages[0])
            raise
        self._record(message)
        return message

    def _pace(self) -> None:
        with BudgetedAgent._pace_lock:
            if self.min_call_interval > 0:
                wait = BudgetedAgent._last_call + self.min_call_interval - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            if self.input_tpm > 0:
                # next prompt = last prompt plus the new output and observation; 10 % + 2k is a safe margin
                estimate = int(self._last_prompt * 1.1) + 2000
                win = BudgetedAgent._window
                while True:
                    now = time.monotonic()
                    while win and win[0][0] <= now - 60:
                        win.popleft()
                    if not win or sum(t for _, t in win) + estimate <= self.input_tpm:
                        break
                    time.sleep(win[0][0] + 60 - now + 0.1)
            BudgetedAgent._last_call = time.monotonic()
            self._call_started = BudgetedAgent._last_call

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
