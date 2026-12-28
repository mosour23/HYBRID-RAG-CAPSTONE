"""Rate-limit handling of the shared Groq call, with a fake client."""
from types import SimpleNamespace as NS

import pytest

from src.pipelines import groq_chat


class RateLimited(Exception):
    status_code = 429

    def __init__(self, retry_after):
        super().__init__("rate limit")
        self.response = NS(headers={"retry-after": retry_after})


def chunk(text=None, usage=None):
    return NS(choices=[NS(delta=NS(content=text))], x_groq=NS(usage=usage))


def client(outcomes):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return NS(chat=NS(completions=NS(create=create))), calls


def test_waits_and_reports_the_wait_separately(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(groq_chat.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(groq_chat.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    usage = NS(prompt_tokens=5, completion_tokens=2, total_tokens=7)
    fake, calls = client([RateLimited("20"), [chunk("Par"), chunk("is"), chunk(usage=usage)]])
    result = groq_chat.stream_chat(fake, "openai/gpt-oss-20b", [])
    assert result.text == "Paris" and result.usage["total_tokens"] == 7
    assert result.waited == 21 and result.ttft == 0
    assert calls[0]["temperature"] == 0.0 and calls[0]["reasoning_effort"] == "low"


def test_a_limit_that_resets_much_later_stops_the_run(monkeypatch):
    monkeypatch.setattr(groq_chat.time, "sleep", lambda s: pytest.fail("should not wait"))
    fake, _ = client([RateLimited("5000")])
    with pytest.raises(groq_chat.DailyLimitReached):
        groq_chat.stream_chat(fake, "llama", [])
