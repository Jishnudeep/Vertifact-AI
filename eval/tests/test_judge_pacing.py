"""Per-call pacing for the DeepEval judge: per-minute and per-day request/token limits, 429 handling."""
from __future__ import annotations

from typing import List

import httpx
import pytest

from eval.judge_pacing import (
    JUDGE_PROFILES,
    JudgeLimits,
    JudgeQuotaExhausted,
    RateLimiter,
    estimate_tokens,
    paced_call,
    rate_limit_wait,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: List[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _limiter(clock: FakeClock, **limits) -> RateLimiter:
    base = dict(rpm=100, rpd=10_000, tpm=1_000_000, tpd=10_000_000)
    base.update(limits)
    return RateLimiter(JudgeLimits(**base), clock=clock, sleep=clock.sleep)


def test_requests_per_minute_waits_for_the_oldest_call_to_leave_the_window():
    clock = FakeClock()
    lim = _limiter(clock, rpm=2)
    lim.acquire(10)
    clock.now += 5
    lim.acquire(10)
    lim.acquire(10)                                   # third call in the minute must wait
    assert clock.sleeps and sum(clock.sleeps) == pytest.approx(55.0, abs=0.5)


def test_tokens_per_minute_waits_when_the_estimate_would_overflow():
    clock = FakeClock()
    lim = _limiter(clock, tpm=1000)
    lim.acquire(600)
    lim.acquire(600)
    assert sum(clock.sleeps) == pytest.approx(60.0, abs=0.5)


def test_a_single_call_larger_than_the_minute_budget_still_runs_on_an_empty_window():
    clock = FakeClock()
    lim = _limiter(clock, tpm=1000)
    lim.acquire(5000)
    assert clock.sleeps == []


def test_settle_replaces_the_estimate_with_the_real_usage():
    clock = FakeClock()
    lim = _limiter(clock, tpm=1000)
    ticket = lim.acquire(600)
    lim.settle(ticket, 100)
    lim.acquire(600)                                  # 100 + 600 fits, no wait
    assert clock.sleeps == []
    assert lim.day_tokens == 700


def test_daily_request_cap_stops_without_sleeping():
    clock = FakeClock()
    lim = _limiter(clock, rpd=2)
    lim.acquire(10)
    lim.acquire(10)
    with pytest.raises(JudgeQuotaExhausted, match="requests"):
        lim.acquire(10)
    assert clock.sleeps == []


def test_daily_token_cap_stops_before_the_call():
    clock = FakeClock()
    lim = _limiter(clock, tpd=1000)
    lim.acquire(900)
    with pytest.raises(JudgeQuotaExhausted, match="tokens"):
        lim.acquire(200)


def test_paced_call_retries_a_rate_limit_after_the_wait_and_settles_usage():
    clock = FakeClock()
    lim = _limiter(clock)
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("429")
        return "ok", 42

    out = paced_call(fn, limiter=lim, est_tokens=500,
                     wait_for=lambda exc, attempt: 2.0, sleep=clock.sleep, jitter=lambda: 0.25)
    assert out == "ok"
    assert calls["n"] == 2
    assert 2.25 in clock.sleeps
    # The 429-rejected call is refunded (the provider did not count it); only the real call remains.
    assert lim.day_requests == 1
    assert lim.day_tokens == 42


def test_paced_call_treats_a_long_retry_after_as_quota_exhausted():
    clock = FakeClock()
    lim = _limiter(clock)

    def fn():
        raise RuntimeError("429 daily")

    with pytest.raises(JudgeQuotaExhausted):
        paced_call(fn, limiter=lim, est_tokens=10, wait_for=lambda exc, attempt: 3600.0,
                   sleep=clock.sleep, max_wait_s=120.0)
    assert clock.sleeps == []


def test_paced_call_gives_up_after_max_retries_as_quota_exhausted():
    clock = FakeClock()
    lim = _limiter(clock)
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise RuntimeError("429")

    with pytest.raises(JudgeQuotaExhausted):
        paced_call(fn, limiter=lim, est_tokens=10, wait_for=lambda exc, attempt: 1.0,
                   sleep=clock.sleep, max_retries=3, jitter=lambda: 0.0)
    assert calls["n"] == 4


def test_paced_call_lets_other_errors_through_unchanged():
    clock = FakeClock()
    lim = _limiter(clock)

    def fn():
        raise ValueError("bad schema")

    with pytest.raises(ValueError, match="bad schema"):
        paced_call(fn, limiter=lim, est_tokens=10, wait_for=lambda exc, attempt: None, sleep=clock.sleep)


def _rate_limit_error(headers=None):
    from litellm import RateLimitError

    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, headers=headers or {}, request=request)
    return RateLimitError("rate limited", llm_provider="groq", model="openai/gpt-oss-120b", response=response)


def test_rate_limit_wait_uses_the_retry_after_header():
    assert rate_limit_wait(_rate_limit_error({"retry-after": "7"}), attempt=0) == 7.0


def test_rate_limit_wait_reads_the_headers_litellm_keeps_off_the_response():
    exc = _rate_limit_error()                              # litellm rebuilds the Groq response without headers
    exc.litellm_response_headers = {"Retry-After": "9"}    # a plain dict, so the case can vary
    assert rate_limit_wait(exc, attempt=0) == 9.0


@pytest.mark.parametrize("value", ["0", "-3", "nan", "2m59s", "Tue, 22 Dec 2026 06:27:27 GMT"])
def test_an_unusable_retry_after_falls_back_to_the_backoff(value):
    exc = _rate_limit_error()
    exc.litellm_response_headers = {"retry-after": value}
    assert rate_limit_wait(exc, attempt=2) == rate_limit_wait(_rate_limit_error(), attempt=2) > 0


def test_headers_of_an_unexpected_type_do_not_replace_the_429():
    exc = _rate_limit_error({"retry-after": "7"})
    exc.litellm_response_headers = "junk"
    assert rate_limit_wait(exc, attempt=0) == 7.0


@pytest.fixture
def groq_429(monkeypatch):
    """Raise the error litellm really builds for a Groq 429, from a server on this machine."""
    import http.server
    import threading

    litellm = pytest.importorskip("litellm")
    body = (b'{"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` in organization '
            b'`org_01abcDEF` on requests per day (RPD): Limit 100, Used 100. Please try again in 12m57s.",'
            b'"type":"requests","code":"rate_limit_exceeded"}}')

    requests: List[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(self.path)
            self.rfile.read(int(self.headers.get("content-length", 0)))
            self.send_response(429)
            self.send_header("retry-after", "777")
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call():
        litellm.completion(model="groq/openai/gpt-oss-120b", messages=[{"role": "user", "content": "x"}],
                           api_key="dummy", api_base=f"http://127.0.0.1:{server.server_port}",
                           num_retries=0, timeout=10)

    call.requests = requests
    yield call
    server.shutdown()
    server.server_close()


def test_a_real_litellm_429_stops_on_groqs_wait_and_says_which_limit(groq_429):
    clock = FakeClock()
    lim = _limiter(clock)
    with pytest.raises(JudgeQuotaExhausted) as caught:
        paced_call(groq_429, limiter=lim, est_tokens=10, sleep=clock.sleep, jitter=lambda: 0.0)
    text = str(caught.value)
    assert "777s" in text and "requests per day (RPD)" in text
    assert "org_01abcDEF" not in text                      # the account id stays out of logs
    assert clock.sleeps == [] and lim.day_requests == 0
    assert len(groq_429.requests) == 1                     # no hidden retry inside litellm


def test_running_out_of_retries_reports_the_providers_message():
    clock = FakeClock()

    def fn():
        raise RuntimeError("tokens per minute (TPM): Limit 8000")

    with pytest.raises(JudgeQuotaExhausted, match=r"tokens per minute \(TPM\)"):
        paced_call(fn, limiter=_limiter(clock), est_tokens=10, wait_for=lambda exc, attempt: 1.0,
                   sleep=clock.sleep, jitter=lambda: 0.0)


def test_rate_limit_wait_backs_off_exponentially_without_a_header():
    first = rate_limit_wait(_rate_limit_error(), attempt=0)
    third = rate_limit_wait(_rate_limit_error(), attempt=2)
    assert first is not None and third is not None and third > first


def test_rate_limit_wait_ignores_other_errors():
    assert rate_limit_wait(ValueError("nope"), attempt=0) is None


def test_estimate_tokens_grows_with_the_prompt_and_reserves_output():
    assert estimate_tokens("x" * 3000) > estimate_tokens("x" * 30) > 0


def test_profiles_are_groq_only_and_within_published_free_limits():
    assert JUDGE_PROFILES, "at least one judge profile"
    for name, limits in JUDGE_PROFILES.items():
        assert name.startswith("groq/")
        assert "gemini" not in name
        assert limits.rpm <= 10 and limits.rpd <= 100 and limits.tpm <= 8000 and limits.tpd <= 200_000


# --- Review follow-ups (2026-12-20) ---------------------------------------------------------------

def test_a_call_over_the_minute_budget_waits_for_an_empty_window_when_others_are_in_it():
    clock = FakeClock()
    lim = _limiter(clock, tpm=1000)
    lim.acquire(100)
    lim.acquire(5000)                                 # cannot share the window, so waits for it to empty
    assert sum(clock.sleeps) == pytest.approx(60.0, abs=0.5)


def test_settle_above_the_estimate_raises_the_daily_total_and_restamps_the_call():
    clock = FakeClock()
    lim = _limiter(clock)
    ticket = lim.acquire(100)
    clock.now += 7
    lim.settle(ticket, 900)
    assert lim.day_tokens == 900
    assert ticket.at == clock.now                     # counted from the call's end, as the provider does


def test_a_rejected_429_is_refunded_so_retries_do_not_eat_the_daily_cap():
    clock = FakeClock()
    lim = _limiter(clock, rpd=2)
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] <= 3:
            raise RuntimeError("429")
        return "ok", 10

    # Without refunds the second retry would pass a 2-request daily cap.
    assert paced_call(fn, limiter=lim, est_tokens=10, wait_for=lambda exc, attempt: 1.0,
                      sleep=clock.sleep, jitter=lambda: 0.0) == "ok"
    assert lim.day_requests == 1


def test_the_daily_cap_still_stops_a_retry_when_real_calls_used_it_up():
    clock = FakeClock()
    lim = _limiter(clock, rpd=1)
    lim.acquire(10)                                   # the day's only request, already spent

    with pytest.raises(JudgeQuotaExhausted):
        paced_call(lambda: ("ok", 1), limiter=lim, est_tokens=10, sleep=clock.sleep)


def test_ensure_room_for_stops_before_an_item_the_day_cannot_finish():
    clock = FakeClock()
    lim = _limiter(clock, rpd=7)
    lim.ensure_room_for(5)
    for _ in range(3):
        lim.acquire(10)
    with pytest.raises(JudgeQuotaExhausted):
        lim.ensure_room_for(5)                        # 3 used + 5 needed > 7


def test_limits_must_be_positive():
    with pytest.raises(ValueError):
        JudgeLimits(rpm=0, rpd=100, tpm=8000, tpd=200_000)


def test_the_default_sleep_is_looked_up_at_call_time(monkeypatch):
    import eval.judge_pacing as jp

    slept: List[float] = []
    monkeypatch.setattr(jp.time, "sleep", slept.append)
    clock = FakeClock()
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("429")
        return "ok", 1

    lim = RateLimiter(JudgeLimits(rpm=100, rpd=100, tpm=10_000, tpd=100_000), clock=clock)
    paced_call(fn, limiter=lim, est_tokens=1, wait_for=lambda exc, attempt: 2.0, jitter=lambda: 0.0)
    assert slept == [2.0]                             # the monkeypatched sleep was used, not a captured one
