"""Offline tests for BudgetedAgent: a fake model with token usage and a local shell, no API or Docker.

Run: python -m pytest tests/test_budget.py -q
"""
import time

from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.utils.actions_toolcall import format_toolcall_observation_messages

from src.budget import BudgetedAgent

SYSTEM = "You are a test agent."
INSTANCE = "Task: {{task}}"


class FakeUsageModel:
    """Returns scripted bash actions and reports token usage like a LiteLLM response."""

    def __init__(self, commands, prompt_tokens=1000, completion_tokens=50):
        self.commands = list(commands)
        self.prompt_tokens, self.completion_tokens = prompt_tokens, completion_tokens
        self.n = 0
        self.config = type("C", (), {"model_name": "fake", "model_dump": lambda self, **k: {"model_name": "fake"}})()

    def query(self, messages, **kwargs):
        cmd = self.commands[min(self.n, len(self.commands) - 1)]
        self.n += 1
        usage = {"prompt_tokens": self.prompt_tokens * self.n, "completion_tokens": self.completion_tokens}
        return {"role": "assistant", "content": "", "tool_calls": [],
                "extra": {"actions": [{"command": cmd, "tool_call_id": f"call_{self.n}"}],
                          "response": {"usage": usage}, "cost": 0.001, "timestamp": time.time()}}

    def format_message(self, **kwargs):
        return kwargs

    def format_observation_messages(self, message, outputs, template_vars=None):
        return format_toolcall_observation_messages(
            actions=message["extra"]["actions"], outputs=outputs,
            observation_template="{{output.output}}", template_vars=template_vars or {})

    def get_template_vars(self, **kwargs):
        return {}

    def serialize(self):
        return {}


def make_agent(commands, budget, **kw):
    return BudgetedAgent(FakeUsageModel(commands, **kw), LocalEnvironment(), token_budget=budget,
                         system_template=SYSTEM, instance_template=INSTANCE, step_limit=50, cost_limit=0)


def test_budget_stops_run():
    # Prompt tokens grow 1000, 2000, 3000 per call; completion is 50 each.
    # Running totals: 1050, 3100, 6150. The budget of 5000 is first reached after call 3, so call 4 never happens.
    agent = make_agent(["echo hi"], budget=5000)
    info = agent.run("loop forever")
    assert info["exit_status"] == "TokenBudgetExceeded"
    assert agent.n_calls == 3
    assert agent.tokens_total == 6150
    assert agent.peak_prompt_tokens == 3000


def test_submission_and_stats_saved(tmp_path):
    agent = make_agent(["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && echo my-patch"], budget=0)
    agent.run("finish at once")
    data = agent.save(tmp_path / "t.traj.json")
    stats = data["info"]["token_stats"]
    assert stats["tokens_in"] == 1000 and stats["tokens_out"] == 50
    assert data["info"]["exit_status"] == "Submitted"
    assert "my-patch" in data["info"]["submission"]


def test_pacing_spaces_model_calls():
    agent = make_agent(["echo a", "echo b", "echo c"], budget=0)
    agent.min_call_interval = 0.2
    stamps = []
    original = agent.model.query

    def timed(messages, **kwargs):
        stamps.append(time.monotonic())
        return original(messages, **kwargs)

    agent.model.query = timed
    for _ in range(3):
        agent.query()
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert all(g >= 0.19 for g in gaps), gaps


def test_input_tpm_pacing_waits_for_the_window(monkeypatch):
    # Prompts are 10k, 20k, 30k tokens. With a 35k-per-minute limit, call 3 (estimated ~24k)
    # cannot start until call 1 has left the 60 s window, and call 4 waits for call 2.
    import src.budget as budget

    clock = {"t": 1000.0}
    monkeypatch.setattr(budget.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(budget.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    budget.BudgetedAgent._window.clear()
    budget.BudgetedAgent._last_call = 0.0
    agent = make_agent(["echo hi"], budget=0, prompt_tokens=10_000)
    agent.input_tpm = 35_000
    starts = []
    original = agent.model.query

    def timed(messages, **kwargs):
        starts.append(clock["t"])
        return original(messages, **kwargs)

    agent.model.query = timed
    for _ in range(4):
        agent.query()
    assert starts[1] == starts[0]               # 10k + est 13k = 23k fits
    assert starts[2] >= starts[0] + 60          # 30k + est 24k > 35k: wait for call 1 to expire
    assert starts[3] >= starts[1] + 60          # wait for call 2 to expire
    budget.BudgetedAgent._window.clear()
