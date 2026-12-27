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

A compound claim is close to no single sentence: "Earth is round, not flat" is 0.43 similar to "The Earth is flat and
encased in a giant dome ..." and 0.64 to its first half. So sentences are also selected for each part of the claim
(services/claim_parts). Refuting one part refutes the claim, but supporting one part does not support it. The NLI model
also calls a different event a contradiction ("The purchase of Alaska in 1867" against "Alaska became a state in 1959"),
so for such a claim one sentence must contradict both the whole claim and the part.

Thresholds are calibrated in eval/calibrate_nli.py. Synchronous and CPU-bound: call via asyncio.to_thread.
"""
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from app.config import settings
from app.services.claim_parts import ClaimParts, split_claim
from app.services.embedding import embed_texts
from app.services.nli import NLIScores, classify_pairs

# C1: a sentence takes a side only when the NLI model is at least this sure.
STANCE_MIN_PROB = 0.6
# Evidence is taken from this much of the page text. On the pages recorded on 2026-10-26, reading 4000 added false refutes.
EXCERPT_MAX_CHARS = 1000
# Sentences judged per page for the claim, and again for each of its parts, the title included.
MAX_EVIDENCE_SENTENCES = 3
# The relevance floor is this much lower for a part: a refutation there must also contradict the whole claim.
PART_RELEVANCE_MARGIN = 0.1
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
    # False: the sentence was selected for a part only, so it says nothing about the whole claim by itself.
    about_claim: bool = True
    # One entry per part of the claim, None where the sentence was not judged. Empty when no sentence contradicts the claim.
    parts: Tuple[Optional[NLIScores], ...] = ()


@dataclass(frozen=True)
class PageScores:
    sentences: Sequence[SentenceScores] = ()
    # The parts together say all that the claim says, so refuting the claim means refuting one of them.
    parts_cover_claim: bool = False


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


def _select_evidence(statements: Sequence[Sequence[str]], pages: Sequence[PageSentences], floor: float) -> List[List[List[str]]]:
    """
    For each page, and each of its statements (the claim, then its parts): the page's sentences closest to the
    statement, best first, that clear the relevance floor.
    """
    unique = list(dict.fromkeys(t for said, page in zip(statements, pages) if page.evidence for t in (*said, *page.evidence)))
    if not unique:
        return [[[] for _ in said] for said in statements]
    vectors = dict(zip(unique, embed_texts(unique)))

    def closest(statement: str, page: PageSentences, floor: float) -> List[str]:
        ranked = sorted(((float(vectors[statement] @ vectors[s]), s) for s in page.evidence), key=lambda pair: -pair[0])
        return [s for relevance, s in ranked[:MAX_EVIDENCE_SENTENCES] if relevance >= floor]

    return [[closest(statement, page, floor - PART_RELEVANCE_MARGIN if n else floor) for n, statement in enumerate(said)]
            for said, page in zip(statements, pages)]


def score_evidence(items: Sequence[Tuple[str, Page]], min_relevance: Optional[float] = None) -> List[PageScores]:
    """
    Scores of each (claim, page)'s evidence sentences; premise = sentence, hypothesis = claim. A sentence that
    leans towards support is judged a second time with its neighbours, to catch a claim the page only repeats.
    A title gets no second look: it often names a topic ("Vaccines and Autism: A Review"), so it can refute the
    claim or conflict with the text, but not support the claim by itself.
    On a page with a sentence that leans towards contradiction, the sentences are also judged against the claim's parts.
    """
    pages = [read_page(page) for _, page in items]
    known = {claim: split_claim(claim) for claim in dict.fromkeys(c for (c, _), page in zip(items, pages) if page.evidence)}
    claims = [(claim, known.get(claim, ClaimParts())) for claim, _ in items]
    evidence = _select_evidence([(claim, *split.parts) for claim, split in claims], pages,
                                settings.stance_min_relevance if min_relevance is None else min_relevance)

    # Keys are (page, sentence), and (page, sentence, part) below.
    chosen = list(dict.fromkeys((n, s) for n, found in enumerate(evidence) for sentences in found for s in sentences))
    alone = dict(zip(chosen, classify_pairs([(s, claims[n][0]) for n, s in chosen])))

    leaning = [(n, s) for (n, s), a in alone.items() if s in evidence[n][0] and pages[n].evidence[s] is not None
               and a.entailment >= max(a.contradiction, a.neutral)]
    in_context = dict(zip(leaning, classify_pairs([(pages[n].context(pages[n].evidence[s]), claims[n][0]) for n, s in leaning])))

    contradicted = {n for (n, _), a in alone.items() if a.contradiction >= max(a.entailment, a.neutral)}
    on_parts = [(n, s, i) for n, s in chosen if n in contradicted for i in range(len(claims[n][1].parts))
                if s in evidence[n][0] or s in evidence[n][i + 1]]
    by_part = dict(zip(on_parts, classify_pairs([(s, claims[n][1].parts[i]) for n, s, i in on_parts])))

    sentences: List[List[SentenceScores]] = [[] for _ in items]
    for (n, s), a in alone.items():
        parts = tuple(by_part.get((n, s, i)) for i in range(len(claims[n][1].parts))) if n in contradicted else ()
        context = in_context[n, s].entailment if (n, s) in in_context else 0.0
        sentences[n].append(SentenceScores(a.entailment, a.contradiction, context, s in evidence[n][0], parts))
    return [PageScores(found, split.cover_claim) for found, (_, split) in zip(sentences, claims)]


def _refuted_part(sentences: Sequence[SentenceScores], min_prob: float) -> float:
    """How sure the best refutation of a part is; 0.0 without one. A part that another sentence states is not refuted."""
    best = 0.0
    for judged in zip(*(s.parts for s in sentences)):
        found = [(s, part) for s, part in zip(sentences, judged) if part is not None]
        if not any(part.entailment >= min_prob for _, part in found):
            best = max([best, *(min(s.contradiction, part.contradiction) for s, part in found)])
    return best


def resolve_stance(page: PageScores, min_prob: float = STANCE_MIN_PROB) -> Stance:
    """
    One label from a page's evidence sentences. A wrong side is worse than no side, so a page is neutral when it has
    a sentence on each side (debunking pages restate the claim), or when its support does not survive its context.
    A claim fully split into parts is refuted only through one of them; support always means the whole claim.
    """
    about_claim = [s for s in page.sentences if s.about_claim]
    contradiction = max((s.contradiction for s in about_claim), default=0.0)
    refute = _refuted_part(page.sentences, min_prob)
    if not page.parts_cover_claim:
        refute = max(refute, contradiction)
    supporting = [s for s in about_claim if s.entailment >= min_prob]
    if supporting and max(refute, contradiction) < min_prob:
        support = max(min(s.entailment, s.context_entailment) for s in supporting)
        return ("supports", round(support, 3)) if support >= min_prob else ("neutral", None)
    if refute >= min_prob and not any(s.entailment >= min_prob for s in page.sentences):
        return "refutes", round(refute, 3)
    return "neutral", None


def page_stances(claim: str, pages: Sequence[Page]) -> List[Stance]:
    """
    The stance of each page on the claim, in order.

    Raises:
        Exception: an embedding, NLI or claim-parsing failure (callers degrade, they never guess).
    """
    return [resolve_stance(scores) for scores in score_evidence([(claim, page) for page in pages])]
