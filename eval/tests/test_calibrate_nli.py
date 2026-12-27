import pytest

from app.services.nli import NLIScores
from app.services.stance import PageScores, SentenceScores
from eval.calibrate_nli import load_long_claim_rows, load_stance_rows, recommend, stance_metrics, sweep_equivalence, sweep_stance


def S(e, c, n):
    return NLIScores(entailment=e, contradiction=c, neutral=n)


def P(e, c, in_context=None):
    return SentenceScores(entailment=e, contradiction=c, context_entailment=e if in_context is None else in_context)


def pages(*sentences):
    return [PageScores(s) for s in sentences]


def test_stance_sweep_accuracy_per_threshold():
    rows = [{"label": "supports"}, {"label": "refutes"}, {"label": "neutral"}]
    scores = pages([P(0.7, 0.2)], [P(0.1, 0.65), P(0.1, 0.1)], [])     # evidence sentences per page
    sweep = {r["threshold"]: r for r in sweep_stance(rows, scores, [0.6, 0.7])}
    assert sweep[0.6]["accuracy"] == 1.0
    assert sweep[0.7]["accuracy"] == pytest.approx(2 / 3, abs=1e-4)   # refutes at 0.65 falls to neutral


def test_stance_metrics_count_wrong_sides():
    rows = [{"label": "neutral"}, {"label": "supports"}, {"label": "refutes"}, {"label": "refutes"}]
    scores = pages([P(0.0, 0.9)], [P(0.0, 0.9)], [P(0.9, 0.0)], [P(0.0, 0.9)])
    assert stance_metrics(rows, scores, 0.6) == {"accuracy": 0.25, "false_refutes": 2, "false_supports": 1, "refutes_found": "1/2"}


def test_stance_rows_are_labelled_and_include_page_length_text():
    rows = load_stance_rows()
    assert {r["label"] for r in rows} == {"supports", "refutes", "neutral"}
    assert len({(r["title"], r["text"], r["claim"]) for r in rows}) == len(rows)
    assert sum(len(r["text"]) > 300 for r in rows) >= 50


def test_long_claim_rows_are_labelled_and_the_held_out_articles_are_new():
    tuning, held_out = load_long_claim_rows("tuning"), load_long_claim_rows("held_out")
    for rows in (tuning, held_out):
        assert {r["label"] for r in rows} == {"supports", "refutes", "neutral"}
        assert all(r["text"] and len(r["claim"].split()) >= 9 for r in rows)
    seen = {r["title"] for r in load_stance_rows()} | {r["title"] for r in tuning}
    assert not seen & {r["title"] for r in held_out}


def test_equivalence_sweep_counts_false_positives():
    rows = [{"a": "x", "b": "y", "equivalent": True}, {"a": "p", "b": "q", "equivalent": False}]
    # each row has (forward, backward) scores
    scores = [(S(0.9, 0.05, 0.05), S(0.85, 0.05, 0.1)), (S(0.82, 0.1, 0.08), S(0.81, 0.1, 0.09))]
    sweep = {r["threshold"]: r for r in sweep_equivalence(rows, scores, [0.8, 0.83])}
    assert sweep[0.8]["false_positives"] == 1
    assert sweep[0.83]["false_positives"] == 0
    assert sweep[0.83]["true_positives"] == 1


def test_recommend_requires_zero_false_positives():
    stance = [{"threshold": 0.6, "accuracy": 0.9}, {"threshold": 0.7, "accuracy": 0.9}]
    equiv = [{"threshold": 0.8, "false_positives": 1, "true_positives": 5},
             {"threshold": 0.85, "false_positives": 0, "true_positives": 4},
             {"threshold": 0.9, "false_positives": 0, "true_positives": 2}]
    rec = recommend(stance, equiv)
    assert rec["stance_min_prob"] == 0.7          # tie -> higher threshold
    assert rec["equivalence_min_entailment"] == 0.85


def test_recommend_returns_none_when_no_safe_equivalence_threshold():
    rec = recommend([{"threshold": 0.6, "accuracy": 0.8}],
                    [{"threshold": 0.9, "false_positives": 2, "true_positives": 3}])
    assert rec["equivalence_min_entailment"] is None


@pytest.fixture(scope="module")
def calibration():
    from eval.calibrate_nli import run_calibration
    return run_calibration()


@pytest.mark.live
def test_committed_thresholds_have_zero_equivalence_false_positives(calibration):
    """Guardrail with the real model: the shipped EQUIVALENCE_MIN_ENTAILMENT must never
    call a negation/antonym/entity-swap/scope/number pair equivalent."""
    assert calibration["current"]["equivalence_false_positives"] == 0


@pytest.mark.live
def test_committed_stance_settings_do_not_regress(calibration):
    """Measured 2026-12-27 on 150 rows: 83 correct, 5 false refutes, 2 false supports. The page-length
    premise this replaced got 63 correct with 10 false refutes and 1 false support. 41 rows are pages that repeat a
    claim to debunk or report it: judged sentence by sentence without the context check, 11 of them read as support."""
    # Limits per group: the hard rows would hide a drop on ordinary pages.
    ordinary = calibration["current"]["stance_ordinary_rows"]
    assert ordinary["accuracy"] >= 0.67
    assert ordinary["false_refutes"] <= 3 and ordinary["false_supports"] <= 1
    repeated = calibration["current"]["stance_repeats_claim_rows"]
    assert repeated["accuracy"] >= 0.19
    assert repeated["false_refutes"] <= 2 and repeated["false_supports"] <= 1


@pytest.mark.live
def test_long_claims_are_refuted_without_refuting_true_ones(calibration):
    """Measured 2026-12-27. Judged only as a whole, these claims got 6 of 13 and 11 of 20 refutes with 2 and 4 false ones."""
    tuning, held_out = (calibration["current"][f"stance_long_claims_{split}"] for split in ("tuning", "held_out"))
    assert int(tuning["refutes_found"].split("/")[0]) >= 9 and int(held_out["refutes_found"].split("/")[0]) >= 13
    assert tuning["false_refutes"] == 0 and held_out["false_refutes"] <= 1
    assert tuning["false_supports"] == held_out["false_supports"] == 0
