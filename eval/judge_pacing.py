"""
Per-call pacing for the DeepEval judge (Groq free tier).

One judged item makes several model calls (FaithfulnessMetric about 4, HallucinationMetric 1), so
pacing per item cannot keep a judge under a per-minute limit. RateLimiter paces every call against
the profile's requests and tokens per minute, and stops the run with JudgeQuotaExhausted before a
per-day limit would be crossed. paced_call retries a 429 after the provider's retry-after (plus
jitter), and treats a long or repeated 429 as an exhausted quota: the runner then saves progress
and exits so the same command resumes later.

No deepeval or network import here; deepeval_runner wires this into its LiteLLM judge.
"""
from __future__ import annotations

import random
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, List, Mapping, Optional, Tuple, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class JudgeLimits:
    rpm: int
    rpd: int
    tpm: int
    tpd: int

    def __post_init__(self) -> None:
        if min(self.rpm, self.rpd, self.tpm, self.tpd) <= 0:
            raise ValueError(f"judge limits must all be positive: {self}")


# The judge allowlist. Base limits from https://console.groq.com/docs/rate-limits (read 2026-12-20).
# Groq changes them and an organization can have different ones: check the limits page
# (https://console.groq.com/settings/limits) before sizing a run. The judge sends no response_format
# and validates JSON answers itself (deepeval_runner.validate_judge_output), so a listed model only
# has to follow DeepEval's "return JSON" prompts; both gpt-oss models are reasoning models.
_GROQ_BASE = JudgeLimits(rpm=10, rpd=100, tpm=8_000, tpd=200_000)
JUDGE_PROFILES: dict[str, JudgeLimits] = {
    "groq/openai/gpt-oss-120b": _GROQ_BASE,
    "groq/openai/gpt-oss-20b": _GROQ_BASE,
}

# Room for the judge's reasoning and answer, on top of the prompt estimate.
OUTPUT_TOKEN_RESERVE = 1_200
WINDOW_S = 60.0


def estimate_tokens(prompt: str) -> int:
    """A deliberately high pre-call estimate (about 3 characters per token) plus the output reserve."""
    return len(prompt) // 3 + OUTPUT_TOKEN_RESERVE


class JudgeQuotaExhausted(RuntimeError):
    """The judge's quota is used up for now; save progress and resume later. Not an item failure."""


class _Ticket:
    __slots__ = ("at", "tokens")

    def __init__(self, at: float, tokens: int) -> None:
        self.at, self.tokens = at, tokens


class RateLimiter:
    """
    Sliding one-minute window over requests and tokens, plus per-process daily totals.

    The daily totals only cover this run, so a second run on the same day can still meet a 429;
    paced_call turns that into JudgeQuotaExhausted too. A lock makes the bookkeeping safe if calls
    ever come from several threads, but the runner judges one call at a time.
    """

    def __init__(self, limits: JudgeLimits, clock: Callable[[], float] = time.monotonic,
                 sleep: Optional[Callable[[float], None]] = None, window_s: float = WINDOW_S) -> None:
        self.limits = limits
        self._clock, self._sleep, self._window = clock, sleep, window_s
        self._recent: Deque[_Ticket] = deque()
        self._lock = threading.Lock()
        self.day_requests = 0
        self.day_tokens = 0

    def _pause(self, seconds: float) -> None:
        (self._sleep or time.sleep)(seconds)

    def ensure_room_for(self, requests: int) -> None:
        """Stop before starting work that needs `requests` more calls than today's limit leaves."""
        if self.day_requests + requests > self.limits.rpd:
            raise JudgeQuotaExhausted(f"daily judge requests nearly used up ({self.day_requests}/{self.limits.rpd}; "
                                      f"the next item needs about {requests})")

    def _prune(self, now: float) -> None:
        while self._recent and now - self._recent[0].at >= self._window:
            self._recent.popleft()

    def acquire(self, est_tokens: int) -> _Ticket:
        """Block until a call of about `est_tokens` fits the per-minute limits; refuse past a daily one."""
        with self._lock:
            if self.day_requests + 1 > self.limits.rpd:
                raise JudgeQuotaExhausted(f"daily judge requests used up ({self.day_requests}/{self.limits.rpd})")
            if self.day_tokens + est_tokens > self.limits.tpd:
                raise JudgeQuotaExhausted(f"daily judge tokens would pass the limit "
                                          f"({self.day_tokens} + about {est_tokens} > {self.limits.tpd})")
            while True:
                now = self._clock()
                self._prune(now)
                used = sum(t.tokens for t in self._recent)
                fits_tokens = used + est_tokens <= self.limits.tpm or not self._recent
                if len(self._recent) < self.limits.rpm and fits_tokens:
                    break
                self._pause(max(0.01, self._recent[0].at + self._window - now))
            ticket = _Ticket(self._clock(), est_tokens)
            self._recent.append(ticket)
            self.day_requests += 1
            self.day_tokens += est_tokens
            return ticket

    def settle(self, ticket: _Ticket, actual_tokens: int) -> None:
        """
        Replace a call's estimate with the tokens the provider reported, and restamp it at the
        call's end: the provider counts it from then, so our window must not drop it sooner.
        """
        with self._lock:
            self.day_tokens += actual_tokens - ticket.tokens
            ticket.tokens = actual_tokens
            ticket.at = self._clock()

    def refund(self, ticket: _Ticket) -> None:
        """Take back a call the provider rejected with a 429: it did not count against the quota."""
        with self._lock:
            try:
                self._recent.remove(ticket)
            except ValueError:
                pass
            self.day_requests -= 1
            self.day_tokens -= ticket.tokens


def _retry_after(exc: BaseException) -> Optional[str]:
    """
    The provider's retry-after, wherever LiteLLM left it. For Groq it rebuilds `exc.response` with
    no headers and puts the real ones on `exc.litellm_response_headers`.
    """
    response = getattr(exc, "response", None)
    for headers in (getattr(exc, "litellm_response_headers", None), getattr(response, "headers", None)):
        if not isinstance(headers, Mapping):
            continue
        for name, value in headers.items():
            if str(name).lower() == "retry-after" and value:
                return str(value)
    return None


def _provider_message(exc: BaseException) -> str:
    """The 429's own text, which names the limit that was hit, with account ids and keys masked."""
    return re.sub(r"\b(org|project|gsk)_\w+", r"\1_***", " ".join(str(exc).split()))[:400]


def rate_limit_wait(exc: BaseException, attempt: int, base_s: float = 2.0, cap_s: float = 60.0) -> Optional[float]:
    """Seconds to wait before retrying a 429, or None when `exc` is not a rate limit."""
    try:
        from litellm import RateLimitError
    except ImportError:                                   # pragma: no cover - litellm is a core dependency
        return None
    if not isinstance(exc, RateLimitError):
        return None
    header = _retry_after(exc)
    if header:
        try:
            seconds = float(header)
        except ValueError:
            seconds = 0.0
        if seconds > 0:                                   # 0, negative, NaN or a date: back off instead
            return seconds
    return min(cap_s, base_s * (2 ** attempt))


def paced_call(
    fn: Callable[[], Tuple[T, Optional[int]]],
    *,
    limiter: RateLimiter,
    est_tokens: int,
    wait_for: Callable[[BaseException, int], Optional[float]] = rate_limit_wait,
    sleep: Optional[Callable[[float], None]] = None,
    jitter: Callable[[], float] = lambda: random.uniform(0.0, 1.0),
    max_retries: int = 4,
    max_wait_s: float = 120.0,
) -> T:
    """
    Run `fn` (returning (result, tokens_used)) under the limiter. A rate-limited call is retried
    after the provider's wait plus jitter; a wait over `max_wait_s` (a daily limit) or running out
    of retries raises JudgeQuotaExhausted. Any other error propagates unchanged. A 429-rejected
    call is refunded to the limiter, since the provider did not count it; any other failed call
    keeps its estimate, which errs on the side of fewer calls.
    """
    pause_for = sleep or time.sleep
    waits: List[float] = []
    for attempt in range(max_retries + 1):
        ticket = limiter.acquire(est_tokens)
        try:
            result, used = fn()
        except Exception as exc:  # noqa: BLE001 - classified just below; non-429 errors are re-raised
            wait = wait_for(exc, attempt)
            if wait is None:
                raise
            limiter.refund(ticket)
            if wait > max_wait_s:
                raise JudgeQuotaExhausted(f"judge rate limit asks for a {wait:.0f}s wait "
                                          f"(over {max_wait_s:.0f}s): treating it as a daily limit. "
                                          f"Provider said: {_provider_message(exc)}") from exc
            if attempt == max_retries:
                raise JudgeQuotaExhausted(f"judge still rate limited after {max_retries} retries "
                                          f"(waited {sum(waits):.0f}s). "
                                          f"Provider said: {_provider_message(exc)}") from exc
            pause = wait + jitter()
            waits.append(pause)
            pause_for(pause)
            continue
        if used is not None:
            limiter.settle(ticket, used)
        return result
    raise AssertionError("unreachable")                   # pragma: no cover
