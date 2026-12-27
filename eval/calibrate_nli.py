"""
Calibrate the provisional NLI thresholds from Plans 1-2 on labeled pair sets.
  stance:       STANCE_MIN_PROB (services/stance) — maximize accuracy, ties -> stricter. Read the recommendation
                next to false_refutes and false_supports: accuracy counts a wrong side like a missed one
  relevance:    stance_min_relevance (config) — reported per floor; prefer fewer false refutes
  equivalence:  EQUIVALENCE_MIN_ENTAILMENT (claim_equivalence) — lowest threshold with ZERO
                false positives; a missed cache hit is cheap, a wrong one is a safety failure.
Usage: uv run python eval/calibrate_nli.py   (loads the real model; prints a JSON report)
Changing a threshold is a code change in the backend, made by hand and reviewed.
"""
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
for p in (BASE_DIR, BASE_DIR / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.services.nli import NLIScores, classify_pairs  # noqa: E402
from app.services.stance import STANCE_MIN_PROB, PageScores, resolve_stance, score_evidence  # noqa: E402

DATASETS = BASE_DIR / "eval" / "datasets"
THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]  # 0.50 .. 0.95
RELEVANCE_FLOORS = [0.0, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7]


def load_stance_rows() -> List[Dict[str, Any]]:
    """
    {title, text, claim, label, repeats_claim} rows: one-sentence pairs plus whole articles. The articles matter: the
    one-sentence pairs could not show that a decisive sentence is lost inside a page-length premise. `repeats_claim` marks pages
    that repeat a claim to debunk, report or attribute it.
    """
    pairs = json.loads((DATASETS / "stance_pairs.json").read_text(encoding="utf-8"))
    articles = json.loads((DATASETS / "stance_articles.json").read_text(encoding="utf-8"))
    return [{"title": "", "text": p["premise"], "claim": p["claim"], "label": p["label"], "repeats_claim": False}
            for p in pairs] + [
        {"title": a["title"], "text": a["text"], "repeats_claim": a.get("repeats_claim", False), **c}
        for a in articles for c in a["claims"]]


def load_long_claim_rows(split: str) -> List[Dict[str, Any]]:
    """
    Compound and causal claims, kept apart from the rows above: they test whether a sentence that settles one part of a
    claim reaches the whole. "tuning" claims use the articles in stance_articles.json; "held_out" claims have their own
    and were not used to choose the splitting rules or the floor. A page refutes a claim when it contradicts any part of it.
    """
    groups = json.loads((DATASETS / "stance_long_claims.json").read_text(encoding="utf-8"))[split]
    articles = {a["title"]: a["text"] for a in json.loads((DATASETS / "stance_articles.json").read_text(encoding="utf-8"))}
    return [{"title": g.get("title") or g["article"], "text": g.get("text") or articles[g["article"]], **c}
            for g in groups for c in g["claims"]]


def stance_metrics(rows: List[Dict[str, Any]], scores: Sequence[PageScores], threshold: float) -> Dict[str, Any]:
    """Accuracy, plus the errors that cost most: a source counted on a side it does not take."""
    labels = [resolve_stance(s, threshold)[0] for s in scores]
    return {
        "accuracy": round(sum(got == r["label"] for got, r in zip(labels, rows)) / len(rows), 4),
        "false_refutes": sum(got == "refutes" != r["label"] for got, r in zip(labels, rows)),
        "false_supports": sum(got == "supports" != r["label"] for got, r in zip(labels, rows)),
        "refutes_found": f"{sum(got == r['label'] == 'refutes' for got, r in zip(labels, rows))}/{sum(r['label'] == 'refutes' for r in rows)}",
    }


def sweep_stance(rows: List[Dict[str, Any]], scores: Sequence[PageScores], thresholds: Sequence[float]) -> List[Dict[str, Any]]:
    """`scores` holds each row's evidence-sentence scores (services/stance.score_evidence)."""
    return [{"threshold": t, **stance_metrics(rows, scores, t)} for t in thresholds]


def sweep_equivalence(rows: List[Dict[str, Any]], scores: Sequence[Tuple[NLIScores, NLIScores]], thresholds: Sequence[float]) -> List[Dict[str, Any]]:
    out = []
    for t in thresholds:
        tp = fp = 0
        for r, (fwd, bwd) in zip(rows, scores):
            predicted = fwd.entailment >= t and bwd.entailment >= t
            if predicted and r["equivalent"]:
                tp += 1
            elif predicted and not r["equivalent"]:
                fp += 1
        out.append({"threshold": t, "true_positives": tp, "false_positives": fp})
    return out


def recommend(stance_sweep: List[Dict[str, Any]], equivalence_sweep: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    best_stance = max(stance_sweep, key=lambda r: (r["accuracy"], r["threshold"]))["threshold"]
    safe = [r for r in equivalence_sweep if r["false_positives"] == 0]
    best_equiv = min(safe, key=lambda r: r["threshold"])["threshold"] if safe else None
    return {"stance_min_prob": best_stance, "equivalence_min_entailment": best_equiv}


def run_calibration() -> Dict[str, Any]:
    from app.config import settings
    from app.services.claim_equivalence import EQUIVALENCE_MIN_ENTAILMENT, numbers_match

    stance_rows = load_stance_rows()
    items = [(r["claim"], (r["title"], r["text"])) for r in stance_rows]
    equiv_rows = json.loads((DATASETS / "equivalence_pairs.json").read_text(encoding="utf-8"))

    stance_scores = score_evidence(items)
    relevance_sweep = [
        {"min_relevance": floor, **stance_metrics(stance_rows, score_evidence(items, floor), STANCE_MIN_PROB)}
        for floor in RELEVANCE_FLOORS]
    # The number guard runs before NLI in production; mirror that here.
    nli_rows = [r for r in equiv_rows if numbers_match(r["a"], r["b"])]
    flat = classify_pairs([p for r in nli_rows for p in ((r["b"], r["a"]), (r["a"], r["b"]))])
    equiv_scores = list(zip(flat[0::2], flat[1::2]))

    def group_metrics(repeats_claim: bool) -> Dict[str, Any]:
        rows, scores = zip(*[(r, s) for r, s in zip(stance_rows, stance_scores) if r["repeats_claim"] is repeats_claim])
        return stance_metrics(list(rows), scores, STANCE_MIN_PROB)

    def long_claim_metrics(split: str) -> Dict[str, Any]:
        rows = load_long_claim_rows(split)
        scores = score_evidence([(r["claim"], (r["title"], r["text"])) for r in rows])
        return {"rows": len(rows), **stance_metrics(rows, scores, STANCE_MIN_PROB)}

    stance_sweep = sweep_stance(stance_rows, stance_scores, THRESHOLDS)
    equiv_sweep = sweep_equivalence(nli_rows, equiv_scores, THRESHOLDS)
    current_equiv = sweep_equivalence(nli_rows, equiv_scores, [EQUIVALENCE_MIN_ENTAILMENT])[0]
    return {
        "stance_sweep": stance_sweep,
        "relevance_sweep": relevance_sweep,
        "equivalence_sweep": equiv_sweep,
        "recommendation": recommend(stance_sweep, equiv_sweep),
        "current": {
            "stance_min_prob": STANCE_MIN_PROB,
            "stance_min_relevance": settings.stance_min_relevance,
            "stance": stance_metrics(stance_rows, stance_scores, STANCE_MIN_PROB),
            "stance_ordinary_rows": group_metrics(False),
            "stance_repeats_claim_rows": group_metrics(True),
            "stance_long_claims_tuning": long_claim_metrics("tuning"),
            "stance_long_claims_held_out": long_claim_metrics("held_out"),
            "equivalence_min_entailment": EQUIVALENCE_MIN_ENTAILMENT,
            "equivalence_false_positives": current_equiv["false_positives"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_calibration(), indent=2))
