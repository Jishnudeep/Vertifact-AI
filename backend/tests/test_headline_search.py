import asyncio
import logging
import pytest
from unittest.mock import AsyncMock
from google.genai import types

from app.config import settings
from app.services import budget
from app.services.errors import EvidenceAPIError, EvidenceBudgetExceeded
from app.services.headline_search import HeadlineLookup, clean_headline, find_headline, validate_headline
from app.utils import adk_helpers


def _chunk(uri: str, title: str = "", domain: str = "") -> types.GroundingChunk:
    return types.GroundingChunk(web=types.GroundingChunkWeb(uri=uri, title=title, domain=domain))


def _md(uri: str = "https://apnews.com/article/123", domain: str = "apnews.com", title: str = "AP News") -> types.GroundingMetadata:
    return types.GroundingMetadata(
        grounding_chunks=[_chunk(uri=uri, title=title, domain=domain)],
        web_search_queries=["ap news query"],
    )


class _FakeSessionService:
    def __init__(self):
        self.created = []
        self.deleted = []

    async def create_session(self, **kwargs):
        self.created.append(kwargs)

    async def delete_session(self, **kwargs):
        self.deleted.append(kwargs)


class _FakeEvent:
    def __init__(self, grounding_metadata=None, text: str = "", error_code=None, partial: bool = False, thought: bool = False):
        self.grounding_metadata = grounding_metadata
        self.error_code = error_code
        self.partial = partial
        self.content = types.Content(role="model", parts=[types.Part(text=text, thought=thought)]) if text else None


def _install_fake_runner(monkeypatch, events=None, exc=None):
    created = {}

    class FakeRunner:
        def __init__(self, agent=None, *, app_name=None, **_kwargs):
            created["agent"] = agent
            created["app_name"] = app_name
            self.agent = agent
            self.app_name = app_name
            self.session_service = _FakeSessionService()
            created["session_service"] = self.session_service

        async def run_async(self, *, user_id, session_id, new_message):
            created["prompt"] = new_message.parts[0].text
            for event in events or []:
                yield event
            if exc is not None:
                raise exc

    monkeypatch.setattr(adk_helpers, "InMemoryRunner", FakeRunner)
    monkeypatch.setattr(adk_helpers, "_grounded_runner_cache", {})
    return created


@pytest.fixture
def gemini_key(monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "dummy_gemini_key")


# 1. Same-domain match: returns the headline
@pytest.mark.anyio
@pytest.mark.live_search
async def test_find_headline_same_domain_match(monkeypatch, gemini_key):
    md = _md(uri="https://apnews.com/article/mars-water", domain="apnews.com")
    _install_fake_runner(monkeypatch, events=[
        _FakeEvent(grounding_metadata=md, text='  "NASA confirms water ice found on Mars"  ')
    ])
    res = await find_headline("https://apnews.com/article/mars-water?utm_source=twitter")
    assert res is not None
    assert isinstance(res, HeadlineLookup)
    assert res.headline == "NASA confirms water ice found on Mars"
    assert res.domain == "apnews.com"


# 2. Domain mismatch: returns None, including look-alike domain
@pytest.mark.anyio
@pytest.mark.live_search
async def test_find_headline_domain_mismatch_returns_none(monkeypatch, gemini_key):
    # Cited domain is a look-alike attacker domain
    md = _md(uri="https://apnews.com.evil.io/article/1", domain="apnews.com.evil.io")
    _install_fake_runner(monkeypatch, events=[
        _FakeEvent(grounding_metadata=md, text="NASA confirms water ice found on Mars")
    ])
    res = await find_headline("https://apnews.com/article/1")
    assert res is None

    # Another mismatch
    md2 = _md(uri="https://reuters.com/article/1", domain="reuters.com")
    _install_fake_runner(monkeypatch, events=[
        _FakeEvent(grounding_metadata=md2, text="NASA confirms water ice found on Mars")
    ])
    res2 = await find_headline("https://apnews.com/article/1")
    assert res2 is None


# Item 1: find_headline raises when answer text is empty -> sources + empty answer text returns None (text="")
@pytest.mark.anyio
@pytest.mark.live_search
async def test_find_headline_empty_answer_text_returns_none(monkeypatch, gemini_key):
    md = _md(uri="https://apnews.com/article/1", domain="apnews.com")
    _install_fake_runner(monkeypatch, events=[_FakeEvent(grounding_metadata=md, text="")])
    res = await find_headline("https://apnews.com/article/1")
    assert res is None


# Item 3: Remove fallback to source title: headline is grounded answer text only
@pytest.mark.anyio
@pytest.mark.live_search
async def test_find_headline_no_fallback_to_source_title(monkeypatch, gemini_key):
    md = _md(uri="https://apnews.com/article/1", domain="apnews.com", title="NASA Discovers Water Ice On Mars Surface")
    _install_fake_runner(monkeypatch, events=[_FakeEvent(grounding_metadata=md, text="")])
    res = await find_headline("https://apnews.com/article/1")
    assert res is None


# Item 7: Test the rejection rules separately.
# Each rule is tested with inputs that pass all other rules, so that rule is the only reason for rejection.
@pytest.mark.anyio
@pytest.mark.live_search
async def test_rejection_rule_empty(monkeypatch, gemini_key):
    # a. empty input
    assert validate_headline("", "apnews.com") is None
    assert validate_headline("   ", "apnews.com") is None

    md = _md(uri="https://apnews.com/article/1", domain="apnews.com")
    _install_fake_runner(monkeypatch, events=[_FakeEvent(grounding_metadata=md, text="   ")])
    assert await find_headline("https://apnews.com/article/1") is None


@pytest.mark.anyio
@pytest.mark.live_search
async def test_rejection_rule_fewer_than_3_words(monkeypatch, gemini_key):
    # b. fewer than 3 words (passes: not empty, <=300 chars, not a URL, does not equal domain)
    two_words = "Two words"
    assert validate_headline(two_words, "apnews.com") is None

    md = _md(uri="https://apnews.com/article/1", domain="apnews.com")
    _install_fake_runner(monkeypatch, events=[_FakeEvent(grounding_metadata=md, text=two_words)])
    assert await find_headline("https://apnews.com/article/1") is None


@pytest.mark.anyio
@pytest.mark.live_search
async def test_rejection_rule_longer_than_300_characters(monkeypatch, gemini_key):
    # c. longer than 300 characters (passes: not empty, >=3 words, not a URL, does not equal domain)
    long_text = "word " * 65  # 325 characters, 65 words
    assert len(long_text) > 300
    assert validate_headline(long_text, "apnews.com") is None

    md = _md(uri="https://apnews.com/article/1", domain="apnews.com")
    _install_fake_runner(monkeypatch, events=[_FakeEvent(grounding_metadata=md, text=long_text)])
    assert await find_headline("https://apnews.com/article/1") is None


@pytest.mark.anyio
@pytest.mark.live_search
async def test_rejection_rule_is_url(monkeypatch, gemini_key):
    # d. is itself a URL (passes: not empty, >=3 words, <=300 chars, does not equal domain)
    url_headline = "https://apnews.com/article/one two three"
    words = url_headline.split()
    assert len(words) >= 3
    assert len(url_headline) <= 300
    assert validate_headline(url_headline, "apnews.com") is None

    md = _md(uri="https://apnews.com/article/1", domain="apnews.com")
    _install_fake_runner(monkeypatch, events=[_FakeEvent(grounding_metadata=md, text=url_headline)])
    assert await find_headline("https://apnews.com/article/1") is None


@pytest.mark.anyio
@pytest.mark.live_search
async def test_rejection_rule_equals_domain(monkeypatch, gemini_key):
    # e. equals the domain (passes: not empty, >=3 words, <=300 chars, not a URL)
    domain_headline = "one two three"
    words = domain_headline.split()
    assert len(words) >= 3
    assert len(domain_headline) <= 300
    assert validate_headline(domain_headline, "one two three") is None

    # In find_headline, extract_domain("http://one two three/article") -> "one two three"
    md = _md(uri="http://one two three/article", domain="one two three")
    _install_fake_runner(monkeypatch, events=[_FakeEvent(grounding_metadata=md, text=domain_headline)])
    assert await find_headline("http://one two three/article") is None


@pytest.mark.anyio
@pytest.mark.live_search
async def test_headline_valid_passes():
    valid = validate_headline('  "NASA confirms water ice found on Mars"  ', "apnews.com")
    assert valid == "NASA confirms water ice found on Mars"


# Item 6: Add a timeout. A timeout returns None.
@pytest.mark.anyio
@pytest.mark.live_search
async def test_find_headline_timeout_returns_none(monkeypatch, gemini_key):
    async def slow_run_async(*_args, **_kwargs):
        await asyncio.sleep(10)
        yield _FakeEvent()

    class HangingRunner:
        def __init__(self, *args, **kwargs):
            self.session_service = _FakeSessionService()
            self.app_name = "test"

        def run_async(self, **kwargs):
            return slow_run_async()

    monkeypatch.setattr(adk_helpers, "InMemoryRunner", HangingRunner)
    monkeypatch.setattr(adk_helpers, "_grounded_runner_cache", {})
    monkeypatch.setattr(settings, "agent_timeout_s", 0.05)
    res = await find_headline("https://apnews.com/article/1")
    assert res is None


# Item 2: Skip non-answer text parts: ignore part.thought and event.partial
@pytest.mark.anyio
@pytest.mark.live_search
async def test_find_headline_skips_thought_and_partial_parts(monkeypatch, gemini_key):
    md = _md(uri="https://apnews.com/article/mars-water", domain="apnews.com")
    _install_fake_runner(monkeypatch, events=[
        _FakeEvent(text="internal thought process", thought=True),
        _FakeEvent(text="partial streaming event", partial=True),
        _FakeEvent(grounding_metadata=md, text="NASA confirms water ice found on Mars", partial=False),
    ])
    res = await find_headline("https://apnews.com/article/mars-water")
    assert res is not None
    assert res.headline == "NASA confirms water ice found on Mars"


# 4. Budget exhausted: returns None, logs at INFO/WARNING, charges nothing further
@pytest.mark.anyio
@pytest.mark.live_search
async def test_find_headline_budget_exhausted(monkeypatch, gemini_key, caplog):
    b = budget.get_search_budget()
    b.try_charge(b.limit)
    used_before = b.used
    with caplog.at_level(logging.INFO):
        res = await find_headline("https://apnews.com/article/1")
    assert res is None
    assert b.used == used_before
    # Item 9: log level on headline path is INFO/WARNING, not ERROR
    error_logs = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert not error_logs


# 5. API error: returns None
@pytest.mark.anyio
@pytest.mark.live_search
async def test_find_headline_api_error_returns_none(monkeypatch, gemini_key):
    _install_fake_runner(monkeypatch, exc=RuntimeError("Google search API connection failed"))
    res = await find_headline("https://apnews.com/article/1")
    assert res is None

    # Missing Gemini key returns None
    monkeypatch.setattr(settings, "gemini_api_key", None)
    res2 = await find_headline("https://apnews.com/article/1")
    assert res2 is None
