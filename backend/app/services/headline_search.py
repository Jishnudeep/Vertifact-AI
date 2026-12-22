"""
Headline lookup service for blocked or unreadable article links.
"""
import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

from app.config import settings
from app.services.errors import EvidenceBudgetExceeded
from app.services.grounded_search import grounded_search_with_text
from app.utils.text_processing import extract_domain
from app.utils.validators import neutralize_for_prompt, sanitize_text

logger = logging.getLogger(__name__)

__all__ = ["HeadlineLookup", "find_headline", "clean_headline", "validate_headline"]

MAX_HEADLINE_CHARS = 300
MIN_HEADLINE_WORDS = 3
_WS = re.compile(r"\s+")
_URL_RE = re.compile(r"^(?:https?://|www\.)\S+$", re.IGNORECASE)


@dataclass(frozen=True)
class HeadlineLookup:
    headline: str
    domain: str


def _clean_url_for_log(url: str) -> str:
    try:
        parts = urlsplit(url)
        return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    except Exception:
        return url.split("?")[0].split("#")[0]


def _is_url(text: str) -> bool:
    t = text.strip()
    if _URL_RE.match(t):
        return True
    try:
        parts = urlsplit(t)
        if parts.scheme in ("http", "https") and parts.netloc:
            return True
    except Exception:
        pass
    return False


def clean_headline(raw: str) -> str:
    # 1. sanitize_text, then neutralize_for_prompt
    cleaned = neutralize_for_prompt(sanitize_text(raw))
    # 2. whitespace collapsed to single spaces
    cleaned = _WS.sub(" ", cleaned).strip()
    # 3. surrounding quotes stripped
    cleaned = cleaned.strip("\"'“”‘’`").strip()
    return cleaned


def validate_headline(raw_text: str, domain: str) -> Optional[str]:
    """
    Clean and validate candidate headline text against rejection rules.
    Returns cleaned headline if valid, or None if rejected.
    """
    if not raw_text:
        return None

    headline = clean_headline(raw_text)

    # Rejection rules:
    # - is empty
    if not headline:
        return None

    # - is longer than 300 characters
    if len(headline) > MAX_HEADLINE_CHARS:
        return None

    # - is itself a URL
    if _is_url(headline):
        return None

    # - equals the domain
    if headline.lower() == domain.lower():
        return None

    # - has fewer than 3 words
    words = headline.split()
    if len(words) < MIN_HEADLINE_WORDS:
        return None

    return headline


async def find_headline(url: str) -> Optional[HeadlineLookup]:
    """
    Look up the article headline for `url` using one grounded search.
    Enforces the same-domain rule and rejection rules.
    Wrapped in settings.agent_timeout_s. Never raises exceptions.
    """
    clean_log_url = _clean_url_for_log(url)
    target_domain = extract_domain(url)
    if not target_domain:
        logger.info("Headline lookup failed: invalid or missing domain for %s", clean_log_url)
        return None

    try:
        gs, raw_answer_text = await asyncio.wait_for(
            grounded_search_with_text("headline", url),
            timeout=settings.agent_timeout_s,
        )
    except TimeoutError:
        logger.info("Headline lookup timed out for %s", clean_log_url)
        return None
    except EvidenceBudgetExceeded:
        logger.info("Headline lookup failed: daily search budget exhausted for %s", clean_log_url)
        return None
    except Exception as exc:
        logger.info("Headline lookup failed (%s) for %s", type(exc).__name__, clean_log_url)
        return None

    if not gs.sources:
        logger.info("Headline lookup found no cited sources for %s", clean_log_url)
        return None

    # Same-domain rule: cited source's normalized domain equals url's normalized domain
    matched_source = None
    for s in gs.sources:
        if extract_domain(s.domain) == target_domain or extract_domain(s.url) == target_domain:
            matched_source = s
            break

    if not matched_source:
        logger.info("Headline lookup domain mismatch for %s (target %s)", clean_log_url, target_domain)
        return None

    # The headline is the grounded answer text only (Item 3: no fallback to source title)
    # Item 1: if raw_answer_text is empty, return None
    if not raw_answer_text:
        logger.info("Headline lookup found no answer text for %s", clean_log_url)
        return None

    headline = validate_headline(raw_answer_text, target_domain)
    if not headline:
        logger.info("Headline lookup rejected headline for %s", clean_log_url)
        return None

    logger.info("Headline lookup succeeded for %s: '%s' (%s)", clean_log_url, headline, target_domain)
    return HeadlineLookup(headline=headline, domain=target_domain)
