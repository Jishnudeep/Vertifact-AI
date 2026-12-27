"""
Split a compound claim into the statements it joins: "The Earth is flat and encased in a dome" states two things.

Every part must follow from the claim, so that refuting a part refutes the claim. The splitter reads the spaCy parse, and
leaves the claim whole when a word or phrase might hold for more than one part ("probably took bribes and lied", "legal and
cheap in Texas"), when a part would lose one ("no longer safe and open"), or when the claim is a condition, a comparison
or somebody's statement (", prosecutors say,"). An opening phrase ("According to police, ...") and what describes a shared
subject are kept in every part.

Known limits: in "X does A and does B in small doses", the last phrase counts as B's alone; an unusual remark that the parser
misreads (", to hear critics tell it,") can still be lost.

Synchronous and CPU-bound (a few ms): call via asyncio.to_thread.
"""
from dataclasses import dataclass
from typing import Iterable, List, Optional, Set, Tuple

from spacy.tokens import Doc, Token

from app.agents.linguistic_agent import get_spacy_nlp

# More statements than this and the claim stays whole: each part costs NLI calls, and none may be dropped.
MAX_PARTS = 4

_SUBJECT = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
_AUXILIARY = {"aux", "auxpass"}
_COMPLEMENT = {"dobj", "attr", "acomp", "prep", "agent", "npadvmod", "xcomp", "dative", "oprd", "prt", "advcl"}
# A word whose meaning spans the whole sentence, so that a part without it would say something else.
_SPANS_CLAIM = {"if", "unless", "whether", "would", "either", "neither", "nor", "respectively", "allegedly", "reportedly",
                "supposedly", "rarely", "seldom", "hardly", "barely", '"', "“", "”", "?"}
# "No vaccine is safe and effective" does not say that no vaccine is safe.
_NARROWS = {"no", "none", "nobody", "nothing", "not", "neither", "few", "fewer", "less", "only"}
# Leaving these out only weakens a statement: "completely flat and encased in ice" does say "encased in ice".
_INTENSIFIER = {"completely", "totally", "entirely", "fully", "absolutely", "perfectly", "very", "really"}
_JOINING_MARKS = {",", ";", ":"}
# Past tenses that are not also participles. "was arrested and deported" may mean "was deported"; "... and went" is active.
_PAST_ONLY = {"ate", "became", "began", "broke", "came", "chose", "did", "drank", "drew", "drove", "fell", "flew", "froze", "gave",
              "grew", "knew", "ran", "rose", "sang", "sank", "saw", "spoke", "stole", "swam", "took", "threw", "went", "wore", "wrote"}
_SUBORDINATE = {"relcl", "acl", "advcl", "pcomp", "xcomp"}
_REPORTING = {"say", "claim", "allege", "report", "find", "argue", "believe", "suggest", "insist", "assert", "state", "warn", "reveal",
              "show", "hear", "learn", "conclude", "tell", "confirm", "admit", "announce", "testify", "think", "fear", "estimate", "note",
              "tweet", "post", "maintain", "contend", "concede", "predict", "indicate", "imply", "write", "acknowledge", "put"}
_NAMES = ("PROPN", "NUM")
_DASHES = {"-", "–", "—"}
# "made of cheese", "linked to autism": the phrase completes the participle. "sold in Canada" may limit what came before.
_COMPLETES_PARTICIPLE = {"by", "with", "of", "to", "from", "as"}
_HELD_IN = {"encased", "enclosed", "covered", "wrapped", "coated", "contained", "trapped", "buried"}


@dataclass(frozen=True)
class ClaimParts:
    """`cover_claim`: together the parts say all that the claim says. Not so when a stated cause was left out."""
    parts: Tuple[str, ...] = ()
    cover_claim: bool = False


def split_claim(claim: str) -> ClaimParts:
    """The claim's parts, or no parts when it makes one statement or cannot be split safely."""
    doc = get_spacy_nlp()(claim.strip())
    sentences = list(doc.sents)
    # The parser's own mark for a word it cannot place is "dep".
    if len(sentences) != 1 or any(t.lower_ in _SPANS_CLAIM or t.dep_ == "dep" for t in doc):
        return ClaimParts()
    root = sentences[0].root
    subject = _subject(root)
    if (root.pos_ not in ("VERB", "AUX") or not subject or _children(root, {"ccomp"})
            or any(t.lower_ == "according" and t.i > subject[0].i for t in doc) or _names_a_source_in_passing(doc)):
        return ClaimParts()
    verbs, adjectives = _joined_verbs(root), _joined_adjectives(root)
    if len(verbs) < 2 and len(adjectives) < 2:
        return ClaimParts(tuple(_without_cause(doc, root)))
    parts = _split_verbs(doc, verbs) if len(verbs) > 1 else _split_adjectives(doc, root, subject, adjectives)
    said = {t for part in parts for t in part}
    if any(t not in said and t.dep_ != "cc" and not t.is_punct for t in doc):       # a misparse dropped a word
        return ClaimParts()
    return ClaimParts(tuple(_sentence(part) for part in parts), cover_claim=True)


def _children(token: Token, deps: Set[str]) -> List[Token]:
    return [c for c in token.children if c.dep_ in deps]


def _subject(verb: Token) -> List[Token]:
    """The words of the verb's own subject; empty without one, or when "no", "few" or "only" narrows it."""
    found = _children(verb, _SUBJECT)
    words = list(found[0].subtree) if len(found) == 1 else []
    return [] if any(t.lower_ in _NARROWS for t in words) else words


def _sentence(tokens: Iterable[Token]) -> str:
    kept = sorted(set(tokens), key=lambda t: t.i)
    text = "".join(t.text + (t.whitespace_ if after and after.i == t.i + 1 else " ") for t, after in zip(kept, [*kept[1:], None]))
    text = text.strip(" ,;:.!")
    return text[:1].upper() + text[1:] + "."


def _joined_verbs(root: Token) -> List[Token]:
    chain = [root]
    for verb in chain:
        # "designed and built the bridge": without a complement of its own, the first verb shares the next one's.
        if _children(verb, _COMPLEMENT):
            chain += [c for c in _children(verb, {"conj"}) if c.pos_ in ("VERB", "AUX")]
    return sorted(chain, key=lambda t: t.i)


def _joined_adjectives(root: Token) -> List[Token]:
    """The adjectives and participles joined after one "is"."""
    for first in _children(root, {"acomp", "attr"}) if root.pos_ == "AUX" else []:
        joined = [first, *_children(first, {"conj"})]
        if all(t.pos_ in ("ADJ", "VERB") for t in joined):
            return joined
    return []


def _joiners(doc: Doc, following: List[Token]) -> Optional[Set[Token]]:
    """The "and", "but" and commas in front of each statement but the first; None when something else joins them."""
    joiners: Set[Token] = set()
    words: Set[str] = set()
    for statement in following:
        words = set()                                           # in the end: those before the last statement
        i = min(t.i for t in statement.subtree) - 1
        while i > 0 and (doc[i].dep_ == "cc" or doc[i].text in _JOINING_MARKS):
            joiners.add(doc[i])
            if doc[i].dep_ == "cc":
                words.add(doc[i].lower_)
            i -= 1
    return joiners if words and all(t.dep_ != "cc" or t.lower_ in ("and", "but") for t in joiners) else None


def _own_words(token: Token, others: Iterable[Token], joiners: Set[Token]) -> List[Token]:
    nested = {t for other in others if token in other.ancestors for t in other.subtree}
    return [t for t in token.subtree if t not in nested and t not in joiners]


def _names_a_source_in_passing(doc: Doc) -> bool:
    """Whether punctuation sets off a remark such as ", prosecutors say," or "(in the view of critics)". Read from the text,
    because the parser attaches these to almost anything."""
    if any(t.text in _DASHES and t.i > 0 and (t.nbor(-1).whitespace_ or t.text == "—") for t in doc):
        return True
    start, bracket = None, False
    for t in doc:
        ends = t.i == len(doc) - 1
        if t.text not in {",", "(", ")"} and not ends:
            continue
        stretch = doc[start + 1:t.i + (ends and not t.is_punct)] if start is not None else []
        if len(stretch) and (stretch[-1].lemma_.lower() in _REPORTING or stretch[-1].lower_ in _REPORTING
                             or any(w.lower_ == "told" for w in stretch[1:-1]) or (bracket and (len(stretch) > 1 or stretch[0].is_lower))):
            return True
        if t.text == "," and not ends and t.nbor(1).lower_ in ("say", "says", "said", "writes", "wrote", "reports", "reported"):
            return True                                         # ", said the Guardian,"
        start, bracket = t.i, t.text == "("
    return False


def _may_set_off_a_remark(token: Token) -> bool:
    """Any comma may, except in "phones, laptops and tablets", "Paris, France" and "May, 2010"."""
    if token.text != ",":
        return False
    in_list = token.head.pos_ not in ("VERB", "AUX") and any(c.i > token.i for c in _children(token.head, {"conj"}))
    after = token.i + 1
    while after < len(token.doc) and token.doc[after].pos_ in _NAMES:
        after += 1
    # "Paris, France in", but not "in January, Amnesty International notes"
    names = token.nbor(-1).pos_ in _NAMES and after > token.i + 1 and (
        after == len(token.doc) or token.doc[after].pos_ in ("ADP", "CCONJ", "PUNCT"))
    return not (in_list or names)


def _has_an_aside(verbs: List[Token], joiners: Set[Token]) -> bool:
    """Whether a source or limit is slipped in that may hold for every statement: "took bribes, prosecutors say, and lied"."""
    doc = verbs[0].doc
    subjects = {t for v in verbs for s in _children(v, _SUBJECT) for t in s.subtree}
    for t in doc[min(s.i for s in _children(verbs[0], _SUBJECT)):]:
        if t in verbs or t in subjects or t in joiners:
            continue
        own_clause = _children(t, _SUBJECT) and t.dep_ not in _SUBORDINATE and not any(a.dep_ in _SUBORDINATE for a in t.ancestors)
        if own_clause or (t.pos_ == "VERB" and t.lemma_ in _REPORTING) or _may_set_off_a_remark(t):
            return True
    # Between a subject and its verb: lost when a later statement has a subject of its own.
    with_subject = [v for v in verbs if _children(v, _SUBJECT)]
    for verb in with_subject[:-1]:
        words = list(_children(verb, _SUBJECT)[0].subtree)
        between = [c for c in verb.children if words[-1].i < c.i < verb.i]
        if any(t.text in {",", "("} for t in words) or any(c.dep_ not in _AUXILIARY | {"neg", "cc", "punct", "advmod"} for c in between):
            return True
    return False


def _may_hold_for_next(verb: Token, following: Token) -> bool:
    """Whether words of this statement could also hold for the next verb, which has no subject of its own."""
    complements = [c.i for c in _children(verb, _COMPLEMENT) if c.i > verb.i]
    start = min(complements, default=verb.i) if verb.pos_ == "AUX" else verb.i
    subject = _children(verb, _SUBJECT)
    after_subject = max(t.i for t in subject[0].subtree) if subject else -1
    # "probably took bribes and lied", "The senator, according to prosecutors, took bribes and lied"
    if any(after_subject < c.i < start and c.dep_ not in _AUXILIARY | {"neg", "cc", "punct"} for c in verb.children):
        return True
    # "appears to have resigned and left"; "causes weight gain and raises blood sugar, but only in mice"
    return bool(_children(verb, {"xcomp"})) or any(
        t.i > following.i and not t.is_punct and t != following and following not in t.ancestors for t in verb.subtree)


def _split_verbs(doc: Doc, verbs: List[Token]) -> List[List[Token]]:
    joiners = _joiners(doc, verbs[1:])
    if joiners is None or len(verbs) > MAX_PARTS or any(_children(v, {"ccomp"}) for v in verbs):
        return []
    first = _subject(verbs[0])
    if not first:
        return []
    if _has_an_aside(verbs, joiners):
        return []
    # "... when taken with food" after the last verb may be a condition on all of them.
    if any(t.dep_ == "mark" or t.tag_ == "WRB" for clause in _children(verbs[-1], {"advcl"}) for t in clause.children):
        return []
    opening = list(doc[:min(t.i for t in first)])               # "In 2025, ..." holds for every part
    parts: List[List[Token]] = []
    subject: List[Token] = []
    auxiliaries: List[Token] = []
    for n, verb in enumerate(verbs):
        own = _own_words(verb, [v for v in verbs if v != verb], joiners)
        if _children(verb, _SUBJECT):
            subject, auxiliaries = _subject(verb), _children(verb, _AUXILIARY)
            parts.append([*opening, *own])
            continue
        # The verb shares the closest subject before it, and what stands between that subject and its verb.
        previous = verbs[n - 1]
        if not subject or _may_hold_for_next(previous, verb):
            return []
        if {t.lower_ for t in subject if t.pos_ in ("NOUN", "PROPN")} & {t.lower_ for t in own}:
            return []                                           # a misparse: "Israel fired missiles at Israel"
        shared: List[Token] = []
        if verb.pos_ != "AUX" and not _children(verb, _AUXILIARY):
            if _children(previous, {"neg"}):                    # "did not X and Y": is Y denied too?
                return []
            helpers = [*auxiliaries, previous] if previous.pos_ == "AUX" else auxiliaries
            active = verb.lower_ in _PAST_ONLY and not any(h.tag_ == "MD" for h in helpers)
            present = any(h.tag_ in ("VBZ", "VBP") for h in helpers)
            # "could rise and destroy", "was built and opened". spaCy may tag a participle as a past tense: "is banned and punished".
            shares = not active and (verb.tag_ in ("VB", "VBN", "VBG") or _children(verb, {"agent"}) or (verb.tag_ == "VBD" and present))
            unclear = verb.tag_ == "VBD" and not active and not shares
            if unclear and (auxiliaries or (previous in helpers and not _children(verb, {"dobj"}))):
                return []                                       # "was arrested and deported", "may have hacked and leaked"
            if shares:
                shared = helpers
                if previous in helpers and any(not _completes(verb, c) for c in verb.children if c in own and c.i > verb.i and not c.is_punct):
                    return []                                   # "legal and sold in Canada"
        else:
            auxiliaries = _children(verb, _AUXILIARY)
            if auxiliaries and auxiliaries[0].tag_ in ("VB", "VBN", "VBG"):     # "has not collapsed and been closed"
                return []
        parts.append([*opening, *subject, *shared, *own])
    return parts


def _split_adjectives(doc: Doc, root: Token, subject: List[Token], adjectives: List[Token]) -> List[List[Token]]:
    joiners = _joiners(doc, adjectives[1:])
    opening = list(doc[:min(t.i for t in subject)])
    known = {*opening, *subject, *adjectives, *_children(root, _AUXILIARY), *(joiners or ())}
    # "no longer safe and open", "legal and sold when ...": a word that belongs to the "is" holds for every part.
    if joiners is None or len(adjectives) > MAX_PARTS or any(c not in known and not c.is_punct for c in root.children):
        return []
    if any(_may_set_off_a_remark(t) for t in doc[subject[-1].i + 1:] if t not in joiners):
        return []
    parts = []
    for adjective in adjectives:
        own = _own_words(adjective, [a for a in adjectives if a != adjective], joiners)
        if any(t.i < adjective.i and t.lower_ not in _INTENSIFIER for t in own) and adjective != adjectives[-1]:
            return []                                           # "nearly blind and deaf"
        if any(not _completes(adjective, c) for c in adjective.children if c in own and c.i > adjective.i and not c.is_punct):
            return []                                           # "legal and cheap in Texas"
        parts.append([*opening, *subject, *_children(root, _AUXILIARY), root, *own])
    return parts


def _completes(adjective: Token, phrase: Token) -> bool:
    """Whether the phrase belongs to a participle, and so does not limit an adjective before it."""
    return adjective.tag_ in ("VBN", "VBD") and phrase.dep_ in ("prep", "agent") and (
        phrase.lower_ in _COMPLETES_PARTICIPLE or (phrase.lower_ == "in" and adjective.lower_ in _HELD_IN))


def _without_cause(doc: Doc, root: Token) -> List[str]:
    """[the claim up to its "because ..." or "due to ..."]: "X because of Y" says that X."""
    causes = [t.i for t in doc if t.lower_ == "because"
              or (t.lower_ == "due" and t.i + 2 < len(doc) and doc[t.i + 1].lower_ == "to" and doc[t.i + 2].pos_ != "VERB")]
    if len(causes) != 1 or causes[0] <= root.i or any(_may_set_off_a_remark(t) for t in doc[root.i:]):
        return []
    end = causes[0]
    while end > root.i + 1 and doc[end - 1].pos_ == "ADV" and doc[end - 1].lower_ not in _NARROWS:      # "partly because"
        end -= 1
    effect = doc[:end]
    if any(t.dep_ == "neg" or t.lower_ in _NARROWS for t in effect):      # "not X because of Y" may still mean X
        return []
    if root.pos_ == "AUX" and not any(c.i < end for c in _children(root, _COMPLEMENT)):     # "The crash was due to ice"
        return []
    return [_sentence(effect)]
