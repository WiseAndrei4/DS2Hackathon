"""Agent tool loop with a stubbed Claude client (no network, no cost)."""
from types import SimpleNamespace as NS

from app.config import Settings
from app.explain import agent
from app.models import DatasetInfo, Report
from tests.test_analysis import _series
from app.analysis import profiler


class FakeMessages:
    def __init__(self):
        self.requests = []

    def create(self, **kw):
        self.requests.append(kw)
        if len(self.requests) == 1:
            return NS(stop_reason="tool_use", content=[
                NS(type="tool_use", id="t1", name="aggregate",
                   input={"column": "temp", "agg": "max", "group_by": None, "time_bucket": None, "filters": []}),
                NS(type="tool_use", id="t2", name="aggregate",
                   input={"column": "nope", "agg": "max", "group_by": None, "time_bucket": None, "filters": []}),
            ])
        return NS(stop_reason="end_turn", content=[NS(type="text", text="The maximum is 70 °C.")])


def test_agent_loop(monkeypatch):
    fake = FakeMessages()
    monkeypatch.setattr(agent, "get_client", lambda s: NS(beta=NS(messages=fake)))
    df = _series()
    rep = Report(dataset=DatasetInfo(id="x", title="x", source="local"), rows=len(df), columns=4,
                 profile=profiler.profile(df, {}), quality_score=100, quality_issues=[], normalization=[],
                 insights=[], anomalies=[], summary="", summary_source="rules", preview=[])
    res = agent.ask(Settings(anthropic_api_key="x"), "max temp?", df, rep, "farmer")

    assert res.source == "llm" and "70" in res.answer
    assert len(res.tool_calls) == 2 and "error" in res.tool_calls[1]
    second = fake.requests[1]["messages"]
    results = second[-1]["content"]
    # both results returned together in ONE user message; the bad one flagged as error
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert results[1]["is_error"] is True
    assert fake.requests[0]["model"] == "claude-opus-5-5"
