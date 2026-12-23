"""
Stance of a web page towards a claim: supports, refutes or neutral.

The NLI model is trained on sentence pairs, so it is asked about sentences. Given a page excerpt as one
long premise it answers "neutral" even when the page's own title debunks the claim (claim-005: WHO's title
scores contradiction 0.99 alone and 0.01 with the page text behind it). It also calls unrelated sentences
contradictions ("Your cart is empty" scores 0.99 against a vaccine claim), so sentences are first filtered
by embedding similarity to the claim, and only the closest few are judged.

A lone sentence has the opposite risk: "5G spreads the virus. Scientists call it nonsense." contains a sentence that
supports the claim on a page that does not. Support must therefore come from the text, not only from the title,
and hold again with the neighbouring sentences.

Known gap: a short rebuttal can fall under the similarity floor of a long compound claim (WHO's title scores 0.57
against claim-005, floor 0.6). It is then not judged, and the page is neutral unless its text refutes the claim.

Thresholds are calibrated in eval/calibrate_nli.py. Synchronous and CPU-bound: call via asyncio.to_thread.
"""
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from app.config import settings
from app.services.embedding import embed_texts
from app.services.nli import classify_pairs

# C1: a sentence takes a side only when the NLI model is at least this sure.
STANCE_MIN_PROB = 0.6
# Evidence is taken from this much of the page text. On the pages recorded on 2026-10-26, reading 4000 added false refutes.
EXCERPT_MAX_CHARS = 1000
# Sentences judged per page, the title included.
MAX_EVIDENCE_SENTENCES = 3
# Shorter pieces ("Read more.", "Yes.") carry no statement.
_MIN_SENTENCE_CHARS = 15
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“‘'\[(])")
# A full stop that ends an abbreviation or an initial, not a sentence. When unsure, do not split: a merged
# sentence keeps its negation ("no evidence that Dr. | Fauci created the virus").
_ABBREVIATION = re.compile(
    r"\b(?:[A-Z](?:\.[A-Z])*|Dr|Mr|Mrs|Ms|Prof|Sen|Rep|Gov|Gen|Lt|Col|Maj|Sgt|Capt|Rev|Hon|Pres|St|Mt|Jr|Sr|No|vs|Inc|Ltd|Co|Corp"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec|a\.m|p\.m|approx)\.$")

Page = Tuple[Optional[str], Optional[str]]          # (title, text)
Stance = Tuple[str, Optional[float]]                # (label, probability of the deciding sentence; None if neutral)


@dataclass(frozen=True)
class SentenceScores:
    """NLI scores of one evidence sentence against the claim."""
    entailment: float
    contradiction: float
    # Entailment with the neighbouring sentences. 0.0 when not checked: no lean to support, or a title.
    context_entailment: float


@dataclass(frozen=True)
class PageSentences:
    pieces: List[str]                       # the whole text in order, short fragments and repeats included
    evidence: Dict[str, Optional[int]]      # sentences that may be judged -> position in `pieces`; None = the title
    title: str

    def context(self, position: int) -> str:
        """The piece with the one before it (the title, for the first) and the two after it."""
        title = self.title if self.evidence.get(self.title, 0) is None else ""       # empty when the text repeats it
        before = self.pieces[position - 1] if position else title
        window = [before, *self.pieces[position:position + 3]]
        return " ".join(p if p[-1] in ".!?" else p + "." for p in window if p)


def _split(text: str) -> List[Tuple[str, int]]:
    """(piece, end offset) for every sentence or fragment of the text."""
    pieces, start = [], 0
    for end, following in [m.span() for m in _SENTENCE_END.finditer(text)] + [(len(text), len(text))]:
        piece = text[start:end]
        if piece and (end == len(text) or not _ABBREVIATION.search(piece)):
            pieces.append((piece, end))
            start = following
    return pieces


def read_page(page: Page) -> PageSentences:
    """
    The page's sentences. Evidence comes from the title and the excerpt: distinct whole sentences that end within
    EXCERPT_MAX_CHARS. The pieces keep the rest, so that a context can show a "This is false." or a later rebuttal.
    """
    title, text = ((part or "").strip() for part in page)
    split = _split(text)
    evidence: Dict[str, Optional[int]] = {}
    for position, (piece, end) in enumerate(split):
        if end <= EXCERPT_MAX_CHARS and len(piece) >= _MIN_SENTENCE_CHARS:
            evidence.setdefault(piece, position)
    # Pages often open by repeating their title, give or take the full stop: keep the copy in the text.
    if title and not any(piece.rstrip(".") == title.rstrip(".") for piece in evidence):
        evidence = {title: None, **evidence}
    return PageSentences([piece for piece, _ in split], evidence, title)


def _rank_evidence(claims: Sequence[str], pages: Sequence[PageSentences], floor: float) -> List[List[str]]:
    """For each claim and page: the page's sentences closest to the claim, best first, that clear the relevance floor."""
    unique = list(dict.fromkeys(t for claim, page in zip(claims, pages) if page.evidence for t in (claim, *page.evidence)))
    if not unique:
        return [[] for _ in claims]
    vectors = dict(zip(unique, embed_texts(unique)))
    evidence = []
    for claim, page in zip(claims, pages):
        ranked = sorted(((float(vectors[claim] @ vectors[s]), s) for s in page.evidence), key=lambda pair: -pair[0])
        evidence.append([s for relevance, s in ranked[:MAX_EVIDENCE_SENTENCES] if relevance >= floor])
    return evidence


def score_evidence(items: Sequence[Tuple[str, Page]], min_relevance: Optional[float] = None) -> List[List[SentenceScores]]:
    """
    Scores of each (claim, page)'s evidence sentences; premise = sentence, hypothesis = claim. A sentence that
    leans towards support is judged a second time with its neighbours, to catch a claim the page only repeats.
    A title gets no second look: it often names a topic ("Vaccines and Autism: A Review"), so it can refute the
    claim or conflict with the text, but not support the claim by itself.
    """
    claims = [claim for claim, _ in items]
    pages = [read_page(page) for _, page in items]
    evidence = _rank_evidence(claims, pages, settings.stance_min_relevance if min_relevance is None else min_relevance)
    flat = [(n, s) for n, found in enumerate(evidence) for s in found]
    alone = classify_pairs([(s, claims[n]) for n, s in flat])
    leaning = [i for i, ((n, s), a) in enumerate(zip(flat, alone))
               if a.entailment >= max(a.contradiction, a.neutral) and pages[n].evidence[s] is not None]
    checked = classify_pairs([(pages[n].context(pages[n].evidence[s]), claims[n]) for n, s in (flat[i] for i in leaning)])
    in_context = {i: scores.entailment for i, scores in zip(leaning, checked)}
    results: List[List[SentenceScores]] = [[] for _ in items]
    for i, ((n, _), a) in enumerate(zip(flat, alone)):
        results[n].append(SentenceScores(a.entailment, a.contradiction, in_context.get(i, 0.0)))
    return results


def resolve_stance(scores: Sequence[SentenceScores], min_prob: float = STANCE_MIN_PROB) -> Stance:
    """
    One label from a page's evidence sentences. A wrong side is worse than no side, so a page is neutral when it has
    a sentence on each side (debunking pages restate the claim), or when its support does not survive its context.
    """
    refute = max((s.contradiction for s in scores), default=0.0)
    supporting = [s for s in scores if s.entailment >= min_prob]
    if supporting and refute < min_prob:
        support = max(min(s.entailment, s.context_entailment) for s in supporting)
        return ("supports", round(support, 3)) if support >= min_prob else ("neutral", None)
    if refute >= min_prob and not supporting:
        return "refutes", round(refute, 3)
    return "neutral", None


def page_stances(claim: str, pages: Sequence[Page]) -> List[Stance]:
    """
    The stance of each page on the claim, in order.

    Raises:
        Exception: an embedding or NLI failure (callers degrade, they never guess).
    """
    return [resolve_stance(scores) for scores in score_evidence([(claim, page) for page in pages])]
