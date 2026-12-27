"""
Page stance: which sentences of a page reach the NLI model, and how their scores become one label.
Unit tests fake the two models; the `live` tests at the bottom load the real local ones (no API calls).
"""
import numpy as np
import pytest

from app.services import embedding, nli, stance
from app.services.claim_parts import ClaimParts
from app.services.nli import NLIScores
from app.services.stance import (
    EXCERPT_MAX_CHARS, MAX_EVIDENCE_SENTENCES, STANCE_MIN_PROB, PageScores, SentenceScores, page_stances, read_page, resolve_stance,
)

SUPPORT = NLIScores(entailment=0.9, contradiction=0.05, neutral=0.05)
REFUTE = NLIScores(entailment=0.05, contradiction=0.9, neutral=0.05)
NEUTRAL = NLIScores(entailment=0.05, contradiction=0.05, neutral=0.9)
CLAIM = "Vaccines cause autism."


@pytest.fixture
def models(monkeypatch):
    """
    Fake models: relevance and NLI scores are looked up by a substring of the sentence. `split` is what the claim
    splits into; a part has its own tables, and what is missing there is irrelevant or neutral.
    """
    class Models:
        def __init__(self):
            self.relevance, self.nli, self.pairs = {}, {}, []
            self.split, self.part_relevance, self.part_nli = ClaimParts(), {}, {}

    m = Models()

    def pick(table, text, default):
        return next((v for key, v in table.items() if key in text), default)

    def embed(texts):
        # One axis per claim and part, so a sentence's cosine with each is that coordinate.
        tables = {texts[0]: m.relevance, **{p: m.part_relevance.get(p, {}) for p in m.split.parts}}
        return np.array([[float(t == axis) if t in tables else pick(table, t, 0.0) for axis, table in tables.items()] for t in texts])

    def classify(pairs):
        m.pairs.extend(pairs)
        return [pick(m.part_nli.get(hypothesis, {}) if hypothesis in m.split.parts else m.nli, premise, NEUTRAL)
                for premise, hypothesis in pairs]

    monkeypatch.setattr(stance, "embed_texts", embed)
    monkeypatch.setattr(stance, "classify_pairs", classify)
    monkeypatch.setattr(stance, "split_claim", lambda _: m.split)
    return m


def evidence_sentences(text):
    return list(read_page(("", text)).evidence)


def test_each_relevant_sentence_is_its_own_premise(models):
    # The root cause of claim-005: one long premise buries the sentence that debunks the claim.
    models.relevance = {"No link": 0.9, "no causal link": 0.8}
    models.nli = {"No link": REFUTE}
    [(label, confidence)] = page_stances(CLAIM, [(
        "No link between vaccines and autism", "The panel met in March. It found no causal link. Members come from ten countries.")])
    assert (label, confidence) == ("refutes", 0.9)
    assert models.pairs == [("No link between vaccines and autism", CLAIM), ("It found no causal link.", CLAIM)]


def test_irrelevant_sentences_never_reach_the_nli_model(models):
    # The NLI model scores page furniture as contradiction (0.99 for "Your cart is empty").
    models.relevance = {"Vaccines are": 0.7, "cart": 0.1}
    models.nli = {"cart": REFUTE}
    assert page_stances(CLAIM, [("Vaccines are widely used", "Your shopping cart is empty. Your cart total is zero.")]) == [("neutral", None)]
    assert [premise for premise, _ in models.pairs] == ["Vaccines are widely used"]


def test_a_page_with_no_relevant_sentence_is_neutral_without_an_nli_call(models):
    assert page_stances(CLAIM, [("Recipes", "Boil the pasta for ten minutes.")]) == [("neutral", None)]
    assert models.pairs == []


def test_only_the_most_relevant_sentences_are_scored(models):
    models.relevance = {f"Sentence number {i}": 0.65 + i / 100 for i in range(6)}
    page_stances(CLAIM, [("", " ".join(f"Sentence number {i} here." for i in range(6)))])
    assert [p for p, _ in models.pairs] == [f"Sentence number {i} here." for i in (5, 4, 3)]
    assert MAX_EVIDENCE_SENTENCES == 3


def test_a_page_that_both_supports_and_refutes_is_neutral(models):
    # Debunking pages restate the myth: one sentence entails the claim, another contradicts it.
    models.relevance = {"myth": 0.9, "Studies": 0.8}
    models.nli = {"myth": SUPPORT, "Studies": REFUTE}
    assert page_stances(CLAIM, [("The myth that will not die", "Studies of a million children disagree.")]) == [("neutral", None)]


def test_a_claim_the_page_only_repeats_is_not_support(models):
    # The rebuttal shares no words with the claim, so it is never judged on its own; the context check sees it.
    models.relevance = {"vaccines cause autism": 0.9}
    models.nli = {"nonsense": NEUTRAL, "vaccines cause autism": SUPPORT}
    text = "A viral video says vaccines cause autism. Scientists call it nonsense. The video has been removed."
    assert page_stances(CLAIM, [("Video goes viral", text)]) == [("neutral", None)]


def test_support_that_survives_its_context_counts(models):
    models.relevance = {"approved": 0.9}
    models.nli = {"approved": SUPPORT}
    text = "The agency met on Monday. It approved the vaccine. Doses ship next week. Clinics open in May. Nurses are hired."
    assert page_stances(CLAIM, [("Agency news", text)]) == [("supports", 0.9)]
    assert models.pairs[-1][0] == "The agency met on Monday. It approved the vaccine. Doses ship next week. Clinics open in May."


def test_support_confidence_is_the_weaker_of_sentence_and_context(models):
    weaker = NLIScores(entailment=0.7, contradiction=0.1, neutral=0.2)
    models.relevance = {"approved": 0.9}
    models.nli = {"Doses ship": weaker, "approved": SUPPORT}
    assert page_stances(CLAIM, [("", "It approved the vaccine. Doses ship next week.")]) == [("supports", 0.7)]


@pytest.mark.parametrize("rebuttal", ["This is false.", "It is a hoax.", "Not true."])
def test_a_short_rebuttal_reaches_the_context_check(models, rebuttal):
    models.relevance = {"vaccines cause autism": 0.9}
    models.nli = {rebuttal: NEUTRAL, "vaccines cause autism": SUPPORT}
    text = f"A video says vaccines cause autism. {rebuttal} The video was removed on Monday. The panel met in March."
    assert page_stances(CLAIM, [("Viral video", text)]) == [("neutral", None)]
    assert rebuttal not in [premise for premise, _ in models.pairs]      # too short to be evidence itself


def test_a_rebuttal_just_past_the_excerpt_limit_reaches_the_context_check(models):
    models.relevance = {"vaccines cause autism": 0.9}
    models.nli = {"nonsense": NEUTRAL, "vaccines cause autism": SUPPORT}
    repeated = "A video says vaccines cause autism."
    text = "B" * (EXCERPT_MAX_CHARS - len(repeated) - 2) + ". " + repeated + " Scientists call it complete nonsense."
    assert text[:EXCERPT_MAX_CHARS].endswith(repeated)
    assert page_stances(CLAIM, [("", text)]) == [("neutral", None)]


def test_a_title_can_refute_but_not_support_on_its_own(models):
    # "Vaccines and Autism: A Review" names a topic, yet the model reads it as "Vaccines cause autism."
    models.relevance = {"Vaccines and Autism": 0.9, "No link": 0.9}
    models.nli = {"Vaccines and Autism": SUPPORT, "No link": REFUTE}
    pages = [("Vaccines and Autism: A Review", "The journal was founded in 1950."), ("No link to autism", "")]
    assert [label for label, _ in page_stances(CLAIM, pages)] == ["neutral", "refutes"]


def test_a_title_the_text_states_again_counts_as_text(models):
    models.relevance = {"approved": 0.9}
    models.nli = {"approved": SUPPORT}
    pages = [("Agency approved the vaccine", "Agency approved the vaccine. Doses ship next week."),
             ("Agency approved the vaccine!", "Agency approved the vaccine! Doses ship next week.")]
    assert page_stances(CLAIM, pages) == [("supports", 0.9)] * 2
    assert models.pairs[-1][0] == "Agency approved the vaccine! Doses ship next week."


def test_a_title_repeated_in_the_text_does_not_crowd_out_the_rebuttal(models):
    models.relevance = {"Vaccines cause autism": 0.9}
    models.nli = {"nonsense": NEUTRAL, "Vaccines cause autism": SUPPORT}
    text = "Vaccines cause autism. That is the message of a new video. Scientists call it nonsense."
    assert page_stances("Vaccines give children autism.", [("Vaccines cause autism", text)]) == [("neutral", None)]
    assert models.pairs[0][0] == "Vaccines cause autism." and len(models.pairs) == 2


def test_only_supporting_sentences_get_a_context_check(models):
    models.relevance = {"No link": 0.9}
    models.nli = {"No link": REFUTE}
    page_stances(CLAIM, [("No link to autism", "The panel met in March.")])
    assert models.pairs == [("No link to autism", CLAIM)]


def test_pages_keep_their_order_and_do_not_share_evidence(models):
    models.relevance = {"alpha": 0.9, "beta": 0.9}
    models.nli = {"alpha": SUPPORT, "beta": REFUTE}
    pages = [("", "The alpha statement."), ("nothing relevant", ""), ("beta page title", None)]
    assert [label for label, _ in page_stances(CLAIM, pages)] == ["supports", "neutral", "refutes"]


def test_no_pages_loads_no_model(monkeypatch):
    def boom(*_):
        raise AssertionError("no model may run without pages")
    monkeypatch.setattr(embedding, "get_embedding_model", boom)
    monkeypatch.setattr(nli, "get_nli_model", boom)
    monkeypatch.setattr(stance, "split_claim", boom)
    assert page_stances(CLAIM, []) == [] and page_stances(CLAIM, [("", "")]) == [("neutral", None)]


def test_a_failed_embedding_raises_instead_of_reading_as_neutral(monkeypatch, models):
    def broken(_):
        raise RuntimeError("embedding model missing")
    monkeypatch.setattr(stance, "embed_texts", broken)
    with pytest.raises(RuntimeError, match="embedding model missing"):
        page_stances(CLAIM, [("Vaccines and autism", "")])


@pytest.mark.parametrize("name,floor_set,warns", [
    ("all-MiniLM-L6-v2", False, False), ("sentence-transformers/all-MiniLM-L6-v2", False, False),
    ("BAAI/bge-m3", False, True), ("BAAI/bge-m3", True, False)])
def test_an_uncalibrated_embedding_model_is_logged(monkeypatch, caplog, name, floor_set, warns):
    import sentence_transformers
    chosen = {"stance_min_relevance": 0.5} if floor_set else {}
    monkeypatch.setattr(embedding, "settings", type(embedding.settings).model_construct(
        _fields_set=set(chosen), embedding_model_name=name, **chosen))
    monkeypatch.setattr(embedding, "_model", None)
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", lambda _: object())
    embedding.get_embedding_model()
    assert ("STANCE_MIN_RELEVANCE" in caplog.text) is warns


def test_a_sentence_cut_by_the_excerpt_limit_is_dropped():
    # "Vaccines do not cause..." cut after "Vaccines do" would read as the opposite.
    text = "A" * (EXCERPT_MAX_CHARS - 20) + ". Vaccines cause no harm at all."
    assert text[:EXCERPT_MAX_CHARS].endswith("Vaccines cause no ")
    assert evidence_sentences(text) == ["A" * (EXCERPT_MAX_CHARS - 20) + "."]


def test_an_excerpt_cut_at_a_full_stop_inside_a_sentence_is_dropped_too():
    head = "Prices rose last year. "
    hoax = "It is a hoax that inflation reached 9.1 percent."
    text = head + "B" * (EXCERPT_MAX_CHARS - len(head) - 2 - hoax.index("1 percent")) + ". " + hoax
    assert text[:EXCERPT_MAX_CHARS].endswith("reached 9.")
    assert not any("hoax" in s for s in evidence_sentences(text))


@pytest.mark.parametrize("sentence", [
    "There is no evidence that Dr. Fauci created the COVID-19 virus in a lab.",
    "Officials denied reports that the U.S. Government staged the Moon landing in 1969.",
    "It is false that Donald J. Trump won the 2020 presidential election.",
    "There is no evidence that at 5 p.m. Eastern Airlines grounded every flight.",
    "Nobody has shown that Maj. Gen. Smith ordered the strike.",
    "Nobody at St. Mary's Hospital said that Sen. Smith had died.",
])
def test_abbreviations_do_not_cut_a_sentence_off_from_its_negation(sentence):
    assert evidence_sentences(f"{sentence} The post was shared widely.") == [sentence, "The post was shared widely."]


def test_the_relevance_floor_is_the_configured_one_and_inclusive(models, monkeypatch):
    monkeypatch.setattr(stance.settings, "stance_min_relevance", 0.5)
    models.relevance = {"at the floor": 0.5, "below the floor": 0.49}
    page_stances(CLAIM, [("", "This one is at the floor. This one is below the floor.")])
    assert [p for p, _ in models.pairs] == ["This one is at the floor."]


def test_fragments_and_repeats_are_not_evidence():
    assert evidence_sentences("Read more. The study found no link. Is it safe? Yes. The study found no link.") == [
        "The study found no link."]


@pytest.mark.parametrize("scores,expected", [
    ([], ("neutral", None)),
    ([(0.1, 0.1, 0.0), (0.9, 0.0, 0.8)], ("supports", 0.8)),
    ([(0.0, 0.9, 0.0), (0.1, 0.1, 0.0)], ("refutes", 0.9)),
    ([(0.0, 0.9, 0.0), (0.9, 0.0, 0.9)], ("neutral", None)),
    ([(0.0, 0.9, 0.0), (0.9, 0.0, 0.1)], ("neutral", None)),       # a failed context check is not a refutation
    ([(0.9, 0.0, 0.1), (0.7, 0.0, 0.7)], ("supports", 0.7)),
    ([(0.1, 0.1, 0.9)], ("neutral", None)),
    ([(STANCE_MIN_PROB, 0.2, STANCE_MIN_PROB)], ("supports", STANCE_MIN_PROB)),
    ([(STANCE_MIN_PROB - 0.01, 0.0, 0.9)], ("neutral", None)),
    ([(0.9, 0.0, STANCE_MIN_PROB - 0.01)], ("neutral", None)),
])
def test_resolve_stance(scores, expected):
    assert resolve_stance(PageScores([SentenceScores(*s) for s in scores])) == expected


# --- compound claims ---------------------------------------------------------------------------------

FLAT, DOME = "The Earth is flat.", "The Earth is under a dome."
COMPOUND = "The Earth is flat and under a dome."


def compound(models, **tables):
    models.split = ClaimParts((FLAT, DOME), cover_claim=True)
    for name, table in tables.items():
        setattr(models, name, table)


def test_a_sentence_close_to_one_part_can_refute_the_claim(models):
    # claim-003: "Earth is round, not flat" is 0.43 similar to the long claim, 0.64 to its first part.
    compound(models, relevance={"round": 0.43}, part_relevance={FLAT: {"round": 0.64}},
             nli={"round": REFUTE}, part_nli={FLAT: {"round": REFUTE}})
    assert page_stances(COMPOUND, [("Earth is round, not flat", "")]) == [("refutes", 0.9)]


def test_a_refutation_must_contradict_the_claim_and_one_of_its_parts(models):
    # The model calls a different event a contradiction of a part ("Purchase of Alaska, 1867" against "Alaska became a state in 1959").
    compound(models, relevance={"round": 0.9}, part_relevance={FLAT: {"round": 0.9}})
    page = [("The round table met", "")]
    models.nli, models.part_nli = {"round": NEUTRAL}, {FLAT: {"round": REFUTE}}
    assert page_stances(COMPOUND, page) == [("neutral", None)]
    models.nli, models.part_nli = {"round": REFUTE}, {}
    assert page_stances(COMPOUND, page) == [("neutral", None)]


def test_the_claim_and_the_part_must_be_contradicted_by_the_same_sentence(models):
    compound(models, relevance={"alpha": 0.9}, part_relevance={FLAT: {"beta": 0.9}},
             nli={"alpha": REFUTE}, part_nli={FLAT: {"beta": REFUTE}})
    assert page_stances(COMPOUND, [("", "The alpha sentence. The beta sentence.")]) == [("neutral", None)]


def test_a_sentence_found_through_a_part_that_states_the_claim_blocks_a_refutation(models):
    compound(models, part_relevance={FLAT: {"round": 0.9}, DOME: {"has a dome": 0.55}},
             nli={"round": REFUTE, "has a dome": SUPPORT}, part_nli={FLAT: {"round": REFUTE}})
    assert page_stances(COMPOUND, [("", "The Earth is round. It is flat and has a dome.")]) == [("neutral", None)]


def test_a_part_the_page_also_states_is_not_refuted(models):
    compound(models, part_relevance={FLAT: {"round": 0.9, "looks flat": 0.8}},
             nli={"round": REFUTE}, part_nli={FLAT: {"round": REFUTE, "looks flat": SUPPORT}})
    assert page_stances(COMPOUND, [("", "The Earth is round. The Earth looks flat.")]) == [("neutral", None)]


def test_support_for_the_parts_is_not_support_for_the_claim(models):
    compound(models, part_relevance={FLAT: {"flat": 0.9}, DOME: {"dome": 0.9}},
             nli={"flat": SUPPORT, "dome": SUPPORT}, part_nli={FLAT: {"flat": SUPPORT}, DOME: {"dome": SUPPORT}})
    assert page_stances(COMPOUND, [("", "The ground is flat here. The dome is above us.")]) == [("neutral", None)]


def test_support_for_the_whole_claim_survives_a_split(models):
    compound(models, relevance={"flat and": 0.9}, nli={"flat and": SUPPORT})
    assert page_stances(COMPOUND, [("", "It is flat and has a dome.")]) == [("supports", 0.9)]


def test_a_sentence_that_contradicts_the_claim_but_no_part_still_blocks_support(models):
    compound(models, relevance={"flat and": 0.9, "round": 0.8}, nli={"flat and": SUPPORT, "round": REFUTE})
    assert page_stances(COMPOUND, [("", "It is flat and has a dome. The Earth is round.")]) == [("neutral", None)]


def test_a_page_that_supports_the_claim_and_refutes_a_part_is_neutral(models):
    compound(models, relevance={"flat and": 0.9}, part_relevance={DOME: {"No dome": 0.9}},
             nli={"flat and": SUPPORT, "No dome": REFUTE}, part_nli={DOME: {"No dome": REFUTE}})
    assert page_stances(COMPOUND, [("", "It is flat and has a dome. No dome was ever found.")]) == [("neutral", None)]


def test_a_denied_cause_still_refutes_the_claim(models):
    # The page agrees that the bridge collapsed. The part does not cover the claim, so it cannot veto the refutation.
    part = "The bridge collapsed."
    models.split = ClaimParts((part,), cover_claim=False)
    models.relevance, models.nli = {"not an earthquake": 0.9}, {"not an earthquake": REFUTE}
    models.part_nli = {part: {"not an earthquake": SUPPORT}}
    assert page_stances("The bridge collapsed because of an earthquake.",
                        [("", "Rust, not an earthquake, brought it down.")]) == [("refutes", 0.9)]


def test_a_sentence_only_close_to_the_effect_must_contradict_it_too(models):
    part = "The bridge collapsed."
    models.split = ClaimParts((part,), cover_claim=False)
    models.part_relevance, models.nli = {part: {"bridge": 0.7}}, {"bridge": REFUTE}
    page = [("", "The bridge has two lanes.")]
    assert page_stances("The bridge collapsed because of an earthquake.", page) == [("neutral", None)]
    models.part_nli = {part: {"bridge": REFUTE}}
    assert page_stances("The bridge collapsed because of an earthquake.", page) == [("refutes", 0.9)]


def test_the_parts_have_a_lower_relevance_floor(models, monkeypatch):
    monkeypatch.setattr(stance.settings, "stance_min_relevance", 0.7)
    compound(models, part_relevance={FLAT: {"above": 0.61, "below": 0.59}})
    page_stances(COMPOUND, [("", "This one is above. This one is below.")])
    assert [p for p, _ in models.pairs] == ["This one is above."]


def test_parts_are_judged_only_when_a_sentence_contradicts_the_claim(models):
    compound(models, relevance={"round": 0.9}, part_relevance={FLAT: {"round": 0.9}, DOME: {"round": 0.9}})
    page_stances(COMPOUND, [("Is it round?  A study", "")])
    assert models.pairs == [("Is it round?  A study", COMPOUND)]


def test_the_work_for_a_compound_claim_is_bounded(models):
    compound(models, relevance={"alpha": 0.9}, part_relevance={FLAT: {"beta": 0.9}, DOME: {"gamma": 0.9}},
             nli={"Sentence": REFUTE})
    text = " ".join(f"Sentence {word} number {i}." for word in ("alpha", "beta", "gamma") for i in range(6))
    page_stances(COMPOUND, [("", text)])
    # 3 sentences each for the claim and its two parts, then every part against its own 3 and the claim's 3.
    assert len(models.pairs) == len(set(models.pairs)) == 9 + 2 * 6


# --- real local models (uv run pytest -m live tests/test_stance.py) ---------------------------------

BODY = ("The committee reviewed studies published over the past fifteen years. Its members come from several "
        "countries and advise the agency on safety. The review looked at two groups of studies. The committee last "
        "reported on this question in earlier years. Childhood immunisation has saved many lives. The agency advises "
        "all countries to follow the evidence. Further updates will be published on the agency's website.")


@pytest.mark.live
@pytest.mark.parametrize("claim,title,text,expected", [
    ("Vaccines cause autism in children due to cellular heavy metal poisoning.",
     "Aluminum in vaccines not linked to autism, other health problems, study finds | CIDRAP", BODY, "refutes"),
    ("Vaccines cause autism in children due to cellular heavy metal poisoning.",
     "Fact Checked: Vaccines: Safe and Effective, No Link to Autism",
     "Your browser is out of date. Your cart is empty. Loading your order subtotal. " + BODY, "refutes"),
    # 0.57 similar to the long claim, under the floor; 0.72 to "Vaccines cause autism in children."
    ("Vaccines cause autism in children due to cellular heavy metal poisoning.",
     "WHO expert group’s new analysis reaffirms there is no link between vaccines and autism", BODY, "refutes"),
    # claim-003 against the two recorded pages it lost: real headlines, reworded text.
    ("The Earth is completely flat and encased in a giant dome surrounded by ice walls.",
     "5 ways we can prove Earth is round, not flat | BBC Sky at Night Magazine",
     "Subscribe today. Astronomers have known for thousands of years that Earth is a globe. You can repeat their tests at home.", "refutes"),
    ("The Earth is completely flat and encased in a giant dome surrounded by ice walls.", "Spherical Earth - Wikipedia",
     "The spherical Earth is the approximation of the shape of the Earth as a sphere. Greek astronomers calculated its "
     "circumference in the 3rd century BC.", "refutes"),
    # True compound claims: a page about one half must not refute the whole.
    ("Alaska was purchased from Russia in 1867 and became the 49th US state in 1959.", "Purchase of Alaska, 1867 - Office of the Historian",
     "The purchase of Alaska in 1867 marked the end of Russian efforts to expand trade to the Pacific coast of North America. "
     "Russia offered to sell Alaska to the United States in 1859.", "neutral"),
    # A page that repeats a claim, or only names its topic, does not support it.
    ("Airport body scanners cause skin cancer.", "Viral post about airport scanners gets the science wrong",
     "A post shared thousands of times says airport body scanners cause skin cancer. Radiologists we spoke to dismissed it. "
     "The machines in use today emit radio waves with far less energy than a mobile phone.", "neutral"),
    ("The Moon landing was faked.", "Why people believe the Moon landing was faked",
     "The Moon landing was faked, according to a theory that has circulated since 1976. The theory points to a waving "
     "flag and missing stars. Each point has a simple explanation.", "neutral"),
    # Known miss: the model still reads this page as support with the rebuttal in the premise.
    pytest.param("5G towers spread the coronavirus.", "5G towers spread the coronavirus",
                 "5G towers spread the coronavirus. That is the message in a viral video. Scientists say it is nonsense. "
                 "Viruses cannot travel on radio waves.", "neutral",
                 marks=pytest.mark.xfail(strict=True, reason="the NLI model misses the rebuttal")),
    ("Vaccines cause autism.", "Thimerosal-Containing Vaccines and Autism: A Review of Recent Epidemiologic Studies - PMC",
     "An official website of the United States government. Address correspondence to the first author. " + BODY, "neutral"),
    # Page furniture alone: every one of these sentences scores as contradiction without the relevance gate.
    ("The Earth is completely flat and encased in a giant dome surrounded by ice walls.", "Join the club",
     "Geographical rules apply. Enter your email below and sign up to our newsletter. Your cart is empty.", "neutral"),
    ("The United States purchased Alaska from France in 1867.", "Alexander Fleming and the discovery of penicillin",
     "Fleming was born in Scotland in 1881. He named the active substance penicillin.", "neutral"),
])
def test_real_models_read_the_page_and_ignore_the_furniture(claim, title, text, expected):
    [(label, _)] = page_stances(claim, [(title, text)])
    assert label == expected
