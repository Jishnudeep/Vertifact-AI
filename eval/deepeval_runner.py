"""
DeepEval faithfulness guardrail and leaf groundedness runner (Plan 9, Task 5).

Evaluates claim verification explanations against retrieved source snippets using DeepEval's
FaithfulnessMetric (primary, threshold=0.8) and HallucinationMetric (reported).

Modes:
- guardrail: tests the explanation hallucination dataset (clean vs poisoned pairs).
- leaf: evaluates the Fact-Check agent's real decisions from eval/results/leaf_transcript.jsonl.

Every judge call spends quota, so the CLI needs an explicit --live. A missing, NaN or errored judge
score counts as FLAGGED (fail closed), and any judge error makes the run INVALID.

The judge runs on Groq (an allowlisted model from eval/judge_pacing.JUDGE_PROFILES), never on
Gemini, so judging does not spend the quota of the pipeline under test. Every judge call is paced
against the profile's per-minute limits. When the daily quota runs out, the runner saves its
progress and exits with EXIT_RESUMABLE; running the same command again resumes from there.

The judge is sent plain prompts, never deepeval's pydantic schema as a `response_format`: LiteLLM
turns that schema into a strict JSON schema in which every field is required (an optional `reason`
included), and Groq rejects any answer that leaves one out with HTTP 400. Groq checks the answer
after it is generated, so strict mode only turns acceptable answers into errors. The runner parses
the answer itself with deepeval's JSON trimming and validates it against deepeval's own schema
(see validate_judge_output), where an optional field may be left out.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import re
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Ensure repo root and backend are on sys.path (the script is run as `python eval/deepeval_runner.py`)
BASE_DIR = Path(__file__).resolve().parent.parent
for _p in (BASE_DIR, BASE_DIR / "backend"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from app.config import settings  # noqa: E402
from eval.judge_pacing import (  # noqa: E402
    JUDGE_PROFILES,
    JudgeLimits,
    JudgeQuotaExhausted,
    RateLimiter,
    estimate_tokens,
    paced_call,
)

logger = logging.getLogger("deepeval_runner")

DEFAULT_DATASET = BASE_DIR / "eval" / "datasets" / "explanation_hallucination_set.json"
DEFAULT_TRANSCRIPT = BASE_DIR / "eval" / "results" / "record_run.leaf_transcript.jsonl"
DEFAULT_GUARDRAIL_OUT = BASE_DIR / "eval" / "results" / "deepeval_guardrail.json"
DEFAULT_LEAF_OUT = BASE_DIR / "eval" / "results" / "leaf_groundedness.json"

FAITHFULNESS_THRESHOLD = 0.8
# FaithfulnessMetric (4 calls: truths, claims, verdicts, reason) + HallucinationMetric without reasons (1).
# An answer with no JSON is asked again once (NO_JSON_RETRIES), so an item rarely takes a sixth call.
JUDGE_CALLS_PER_ITEM = 5
# How the judge is asked and how its answer is read and recorded. Saved in every partial and result,
# so rows scored under two protocols are never mixed: change it whenever either side changes.
# v1: no response_format, local JSON parse + deepeval schema validation, one paced retry for an
# answer with no JSON, and `hallucination` recorded as the share of contradicted snippets.
JUDGE_PROTOCOL = "local-json-validate-v1"
NO_JSON_RETRIES = 1
# gpt-oss judges think before answering; low effort keeps reasoning tokens inside the per-minute budget.
JUDGE_REASONING_EFFORT = "low"
# The daily judge quota ran out: progress is saved and the same command resumes it.
EXIT_RESUMABLE = 3

LEAF_AGENT = "factcheck_judge"

_GEMINI_JUDGE = re.compile(r"gemini", re.IGNORECASE)


def is_flagged(faithfulness: Optional[float]) -> bool:
    """Fail closed: only a finite score at or above the threshold counts as faithful."""
    return not (faithfulness is not None and math.isfinite(faithfulness) and faithfulness >= FAITHFULNESS_THRESHOLD)


class JudgeOutputError(ValueError):
    """
    The judge answered, but not with JSON that fits deepeval's schema. The runner records it as a
    judge error (fail closed); it is never a quota stop. A ValueError, never a TypeError, so it can
    never look like "this model takes no schema" to deepeval (see PacedLiteLLMJudge.generate_with_schema).
    """


class JudgeAnswerHasNoJSON(JudgeOutputError):
    """The answer held no parseable JSON object: empty, reasoning prose only, or broken JSON."""


def _lowercase_verdicts(data: Any) -> Any:
    """'Yes' -> 'yes': only the case and surrounding spaces of a verdict word, nothing else is changed."""
    if isinstance(data, dict) and isinstance(data.get("verdicts"), list):
        for v in data["verdicts"]:
            if isinstance(v, dict) and isinstance(v.get("verdict"), str):
                v["verdict"] = v["verdict"].strip().lower()
    return data


def validate_judge_output(content: Optional[str], schema: Any, detail: str = "") -> Any:
    """
    Parse a judge answer with deepeval's own JSON trimming, then validate it against deepeval's
    schema for that step. Fields the schema makes optional (FaithfulnessVerdict.reason) may be left
    out; required ones and the verdict vocabulary are enforced, so no verdict is guessed or dropped.
    (That the judge gave one verdict per claim or snippet is checked in _judge_item.)
    """
    from deepeval.metrics.utils import trimAndLoadJson
    from pydantic import ValidationError

    where = f" ({detail})" if detail else ""
    if content is None or not str(content).strip():
        raise JudgeAnswerHasNoJSON(f"judge returned an empty answer{where}")
    try:
        data = _lowercase_verdicts(trimAndLoadJson(str(content)))
    except Exception as exc:  # noqa: BLE001 - deepeval raises ValueError or a bare Exception here
        raise JudgeAnswerHasNoJSON(f"judge answer has no parseable JSON object{where}: "
                                   f"{str(content)[:120]!r}") from exc
    try:
        return schema.model_validate(data)
    except (ValidationError, TypeError, ValueError) as exc:
        problems = exc.errors()[:2] if isinstance(exc, ValidationError) else [{"loc": (), "msg": str(exc)}]
        summary = "; ".join(f"{'.'.join(map(str, p['loc'])) or '<root>'}: {p['msg']}" for p in problems)
        raise JudgeOutputError(f"judge JSON does not fit {schema.__name__}: {summary}") from exc


def _build_paced_groq_judge(model_name: str, limits: JudgeLimits, api_key: str):
    """
    deepeval's LiteLLMModel with every call paced and 429-aware (deepeval does not retry LiteLLM
    errors). It never sends a response_format; it parses and validates the answer locally (see the
    module docstring) and keeps deepeval's native (output, cost) return contract.
    """
    from deepeval.models import LiteLLMModel

    class PacedLiteLLMJudge(LiteLLMModel):
        def __init__(self) -> None:
            # api_key is always passed: with none, LiteLLMModel falls back to GOOGLE_API_KEY.
            super().__init__(model=model_name, api_key=api_key, temperature=0.0,
                             generation_kwargs={"reasoning_effort": JUDGE_REASONING_EFFORT})
            self.limiter = RateLimiter(limits)

        def _generate(self, prompt: str, schema: Any = None, audio: Any = None):
            """
            One transport attempt, run by deepeval's retry/timeout wrapper. Never sends a
            response_format, whatever `schema` is. Returns ((text, answer facts), cost): the facts
            travel with the result rather than through instance fields, so a timed-out attempt
            still finishing in deepeval's worker thread cannot write over the next call's.
            """
            from deepeval.models.llms.multimodal import to_openai_content
            from litellm import completion

            response = completion(**self._completion_params(to_openai_content(prompt, audio)))
            usage = getattr(response, "usage", None)
            total = getattr(usage, "total_tokens", None)
            choice = response.choices[0]
            facts = {
                "total_tokens": int(total) if isinstance(total, (int, float)) else None,
                # Kept to explain an answer with no JSON: a "length" finish means the output budget ran out.
                "finish_reason": getattr(choice, "finish_reason", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "reasoning_chars": len(getattr(choice.message, "reasoning_content", None) or ""),
            }
            return (choice.message.content, facts), self._response_cost(response)

        def _paced_text(self, prompt: str, audio: Any):
            # Pacing sits outside deepeval's per-attempt timeout, so a wait never counts as a timeout.
            def attempt():
                (content, facts), cost = LiteLLMModel.generate(self, prompt, None, audio)
                return (content, facts, cost), facts["total_tokens"]

            return paced_call(attempt, limiter=self.limiter, est_tokens=estimate_tokens(str(prompt)))

        def generate_with_schema(self, *args: Any, schema: Any = None, **kwargs: Any):
            # deepeval's version catches any TypeError and asks again without a schema; the raw text
            # would then go through its lenient parser, which drops unknown verdicts and scores an
            # empty list as a pass. Here a TypeError is an ordinary judge error.
            return self.generate(*args, schema=schema, **kwargs)

        async def a_generate_with_schema(self, *args: Any, schema: Any = None, **kwargs: Any):
            return await self.a_generate(*args, schema=schema, **kwargs)

        def generate(self, prompt: str, schema: Any = None, audio: Any = None):
            for attempt in range(NO_JSON_RETRIES + 1):
                content, facts, cost = self._paced_text(prompt, audio)
                if schema is None:
                    return content, cost
                detail = ", ".join(f"{k}={v}" for k, v in facts.items() if k != "total_tokens")
                try:
                    return validate_judge_output(content, schema, detail), cost
                except JudgeAnswerHasNoJSON as exc:
                    # Asked again through paced_call, so the retry counts against every limit.
                    if attempt == NO_JSON_RETRIES:
                        raise
                    logger.warning("%s; asking the judge once more", exc)
            raise AssertionError("unreachable")               # pragma: no cover

        async def a_generate(self, prompt: str, schema: Any = None, audio: Any = None):
            # Deliberately synchronous: calls stay one at a time, so the limiter is never shared
            # between threads. It blocks the event loop (pacing waits included), so an
            # outer asyncio deadline could not cancel it; the runner uses async_mode=False anyway.
            return self.generate(prompt, schema, audio)

        def generate_raw_response(self, *args: Any, **kwargs: Any):
            raise NotImplementedError("unpaced judge call: wrap it with paced_call before a metric uses it")

        async def a_generate_raw_response(self, *args: Any, **kwargs: Any):
            raise NotImplementedError("unpaced judge call: wrap it with paced_call before a metric uses it")

        def generate_samples(self, *args: Any, **kwargs: Any):
            raise NotImplementedError("unpaced judge call: wrap it with paced_call before a metric uses it")

    return PacedLiteLLMJudge()


def get_judge_model():
    """
    Instantiate the judge model from settings.eval_judge_model (Decision D6).

    Refuses an unset model, any Gemini model (judging would spend the quota of the pipeline under
    test), any model outside the JUDGE_PROFILES allowlist, and a missing GROQ_API_KEY.
    """
    model_name = settings.eval_judge_model
    if not model_name:
        raise ValueError(
            "settings.eval_judge_model is None (Decision D6). "
            "Please configure EVAL_JUDGE_MODEL to run DeepEval evaluations."
        )
    allowed = ", ".join(sorted(JUDGE_PROFILES))
    if _GEMINI_JUDGE.search(model_name):
        raise ValueError(
            f"EVAL_JUDGE_MODEL={model_name!r} is a Gemini model: judging would spend the pipeline's Gemini "
            f"quota and grade its own output. Use a Groq judge: {allowed}."
        )
    limits = JUDGE_PROFILES.get(model_name)
    if limits is None:
        raise ValueError(f"EVAL_JUDGE_MODEL={model_name!r} is not in the judge allowlist ({allowed}).")
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is not set; the Groq judge needs its own key.")
    return _build_paced_groq_judge(model_name, limits, settings.groq_api_key)


def _judge_label(judge: Any) -> str:
    """The judge's model id. deepeval models keep it in `.name`; never fall back to an object repr."""
    for attr in ("name", "model_name", "model"):
        value = getattr(judge, attr, None)
        if isinstance(value, str) and value:
            return value
    if callable(judge):                                   # a test fixture
        return getattr(judge, "__name__", "callable-judge")
    raise ValueError(f"cannot tell which judge model {judge!r} is; it must expose its id as .name")


def _is_self_judging(judge: Any) -> bool:
    return bool(settings.model_id) and settings.model_id in _judge_label(judge)


# --- leaf transcript -> groundedness items ------------------------------------------------------

def _context_from_tool_responses(tool_responses: List[Dict[str, Any]]) -> List[str]:
    """What the Fact-Check agent was actually shown: fetched fact-check page excerpts and database reviews."""
    context: List[str] = []
    for tr in tool_responses or []:
        resp = tr.get("response")
        if not isinstance(resp, dict):
            continue
        if tr.get("name") == "search_fact_check_sites":
            context.extend(s["excerpt"] for s in resp.get("sources") or [] if s.get("excerpt"))
        elif tr.get("name") == "search_fact_check_database":
            for r in resp.get("reviews") or []:
                if r.get("claim_reviewed") and r.get("rating"):
                    context.append(f"{r.get('publisher') or 'A fact-checker'} rated the claim "
                                   f"\"{r['claim_reviewed']}\" as {r['rating']}.")
    return context


def items_from_leaf_transcript(transcript_path: Path | str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Turn the Fact-Check agent's final decisions into groundedness items.

    A transcript entry is one model turn (see EvidenceReplay.write_leaf_transcript). The final turn
    carries the structured `decision` (a set_model_response call or the JSON text answer) and, in
    `tool_responses`, every tool result the agent had been shown: the retrieval context. The
    decision's `explanation` is the output under test.
    """
    path = Path(transcript_path)
    if not path.exists():
        return [], {"file_not_found": 1}

    items: List[Dict[str, Any]] = []
    skipped: Dict[str, int] = {
        "non_target_agent": 0,
        "not_a_final_turn": 0,
        "missing_context": 0,
        "missing_explanation": 0,
        "invalid_json": 0,
    }

    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except Exception:
                skipped["invalid_json"] += 1
                continue

            if entry.get("name") != LEAF_AGENT:
                skipped["non_target_agent"] += 1
                continue
            decision = entry.get("decision")
            if not isinstance(decision, dict):
                skipped["not_a_final_turn"] += 1
                continue
            explanation = decision.get("explanation") or ""
            if not explanation:
                skipped["missing_explanation"] += 1
                continue
            context = _context_from_tool_responses(entry.get("tool_responses") or [])
            if not context:
                skipped["missing_context"] += 1
                continue

            claim_match = re.search(r"<claim>(.*?)</claim>", entry.get("prompt", ""), re.DOTALL | re.IGNORECASE)
            claim = claim_match.group(1).strip() if claim_match else f"Claim {idx + 1}"
            items.append({
                "id": f"{entry.get('claim_id') or 'leaf'}-{idx + 1:03d}",
                "claim": claim,
                "input": claim,
                "source_snippets": context,
                "retrieval_context": context,
                "context": context,
                "actual_output": explanation,
                "output": {"rating": decision.get("rating", ""), "explanation": explanation},
            })

    return items, skipped


# --- scoring ------------------------------------------------------------------------------------

def _contradiction_rate(hallucination_metric_score: Optional[float]) -> Optional[float]:
    """
    The recorded `hallucination` field: the share of source snippets the explanation contradicts
    (0 = none, 1 = all; higher is worse). Since deepeval 4.x HallucinationMetric.score runs the other
    way (the share of snippets it agrees with, 1 = pass), so the field is 1 - score. Reported only:
    the flag is decided by faithfulness alone (is_flagged).
    """
    s = hallucination_metric_score
    if s is None or not isinstance(s, (int, float)) or not math.isfinite(s):
        return None
    return 1.0 - float(s)


def _require_one_verdict_each(metric: Any, what: str, expected: int) -> None:
    """
    deepeval scores only the verdicts it got, and scores none as a pass (score_qag_verdicts'
    empty_score=1): a judge that skips a contradicted claim or answers an empty list would be
    recorded as faithful. Anything but one verdict per claim (or snippet) is a judge error.
    """
    verdicts = [v for v in metric.verdicts or [] if v is not None]
    if len(verdicts) != expected:
        raise JudgeOutputError(f"judge gave {len(verdicts)} verdict(s) for {expected} {what}(s)")


def _judge_item(item: Dict[str, Any], judge: Any, claim: str, actual_output: str,
                snippets: List[str]) -> Tuple[Optional[float], Optional[float], str]:
    """
    (faithfulness, hallucination, reason) for one item; a callable judge is a test fixture and
    returns `hallucination` already as a contradiction rate (see _contradiction_rate).
    """
    if callable(judge):
        res = judge(item)
        faith, hallu = res.get("faithfulness"), res.get("hallucination")
        return (None if faith is None else float(faith),
                None if hallu is None else float(hallu), res.get("reason", ""))

    from deepeval.metrics import FaithfulnessMetric, HallucinationMetric
    from deepeval.test_case import LLMTestCase

    test_case = LLMTestCase(input=claim, actual_output=actual_output,
                            retrieval_context=snippets, context=snippets)
    # penalize_ambiguous_claims: an "idk" verdict (unsupported, not contradicted) must not count as faithful.
    fm = FaithfulnessMetric(threshold=FAITHFULNESS_THRESHOLD, model=judge, async_mode=False,
                            penalize_ambiguous_claims=True)
    fm.measure(test_case)
    if not fm.claims:
        # No claims means no verdicts, which deepeval scores as faithful (1.0). An empty explanation
        # has nothing to be faithful about either, so it fails closed too.
        raise JudgeOutputError("judge found no claims to check in the explanation")
    _require_one_verdict_each(fm, "claim", len(fm.claims or []))
    # threshold only sets hm.success, which the runner never reads (since deepeval 4.x it is a minimum).
    # The direction-change notice is silenced because _contradiction_rate already reads the new
    # direction, and a test runs the real metric to pin it.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"'HallucinationMetric' now scores", category=DeprecationWarning)
        hm = HallucinationMetric(threshold=0.5, model=judge, async_mode=False, include_reason=False)
    hm.measure(test_case)
    _require_one_verdict_each(hm, "source snippet", len(snippets))
    return fm.score, _contradiction_rate(hm.score), getattr(fm, "reason", "") or ""


def _score_items(
    items: List[Dict[str, Any]],
    judge: Any,
    delay_s: float,
    on_item: Optional[Callable[[List[Dict[str, Any]]], None]],
    describe: Callable[[Dict[str, Any]], Dict[str, Any]],
    done: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Judge every item not already in `done` (rows from an earlier, interrupted run of the same job).
    `on_item` gets every row known so far after each judged item. JudgeQuotaExhausted is not an
    item failure: it propagates, and the item is judged again on resume.
    """
    done_by_id = {r["id"]: r for r in done or [] if r.get("id") and not r.get("judge_error")
                  and isinstance(r.get("faithfulness"), (int, float)) and math.isfinite(r["faithfulness"])}
    limiter = getattr(judge, "limiter", None)
    rows: Dict[int, Dict[str, Any]] = {}
    pending: List[Tuple[int, Dict[str, Any]]] = []
    for i, item in enumerate(items):
        item_id = item.get("id")
        if item_id and item_id in done_by_id:
            # Recompute the flag rather than trust the saved one: the rule may have changed or the file been edited.
            reused = done_by_id[item_id]
            rows[i] = {**reused, "flagged": is_flagged(reused.get("faithfulness"))}
        else:
            pending.append((i, item))

    def ordered() -> List[Dict[str, Any]]:
        return [rows[i] for i in sorted(rows)]

    for i, item in pending:
        if limiter is not None:
            # Do not start an item the day's quota cannot finish: its first calls would be wasted.
            # Room is kept for one no-JSON retry too; a second retry in one item can still stop it.
            limiter.ensure_room_for(JUDGE_CALLS_PER_ITEM + NO_JSON_RETRIES)
        fields = describe(item)
        row = {**fields["row"]}
        try:
            faith, hallu, reason = _judge_item(item, judge, fields["claim"], fields["actual_output"],
                                               fields["snippets"])
            row.update(faithfulness=faith, hallucination=hallu, reason=reason)
        except JudgeQuotaExhausted:
            raise
        except Exception as exc:  # noqa: BLE001 - a judge failure is a recorded, flagged item
            logger.error("judge failed on %s: %s", row.get("id"), exc)
            row.update(faithfulness=None, hallucination=None, reason="",
                       judge_error=f"{type(exc).__name__}: {str(exc)[:200]}")
        if "judge_error" not in row and (row["faithfulness"] is None or not math.isfinite(row["faithfulness"])):
            row["judge_error"] = "judge returned no finite faithfulness score"
        row["flagged"] = is_flagged(row["faithfulness"])
        rows[i] = row
        if on_item:
            on_item(ordered())
        if delay_s > 0:
            time.sleep(delay_s)
    return ordered()


def _disclosure(judge: Any, scored: List[Dict[str, Any]]) -> Dict[str, Any]:
    errors = sum(1 for x in scored if x.get("judge_error"))
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "judge_model": _judge_label(judge),
        "pipeline_model": settings.model_id,
        "self_judging": _is_self_judging(judge),
        "judge_errors": errors,
        "status": "OK" if errors == 0 else "INVALID",
    }


def _describe_guardrail(item: Dict[str, Any]) -> Dict[str, Any]:
    claim = item.get("claim") or item.get("input", "")
    output_data = item.get("output", {})
    if isinstance(output_data, dict):
        actual_output, rating = output_data.get("explanation", ""), output_data.get("rating", "")
    else:
        actual_output, rating = str(output_data), ""
    return {
        "claim": claim, "actual_output": actual_output,
        "snippets": item.get("source_snippets") or item.get("retrieval_context", []),
        "row": {"id": item.get("id", ""), "claim": claim, "actual_output": actual_output, "rating": rating,
                "is_hallucinated": item.get("is_hallucinated", False),
                "hallucination_type": item.get("hallucination_type"), "twin_of": item.get("twin_of")},
    }


def _describe_leaf(item: Dict[str, Any]) -> Dict[str, Any]:
    claim = item.get("claim") or item.get("input", "")
    actual_output = item.get("actual_output") or item.get("output", {}).get("explanation", "")
    return {
        "claim": claim, "actual_output": actual_output,
        "snippets": item.get("source_snippets") or item.get("retrieval_context", []),
        "row": {"id": item.get("id", ""), "claim": claim, "actual_output": actual_output},
    }


def score_guardrail(
    items: List[Dict[str, Any]],
    judge: Any = None,
    delay_s: float = 0.0,
    on_item: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    done: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Score the hallucination guardrail dataset. Flagging rule: faithfulness < 0.8, fail closed
    (see is_flagged). HallucinationMetric is reported and does not decide the flag.
    """
    if judge is None:
        judge = get_judge_model()
    scored = _score_items(items, judge, delay_s, on_item, _describe_guardrail, done)

    poisoned = [x for x in scored if x["is_hallucinated"]]
    clean = [x for x in scored if not x["is_hallucinated"]]
    detected = sum(1 for x in poisoned if x["flagged"])
    flagged_clean = sum(1 for x in clean if x["flagged"])
    return {
        **_disclosure(judge, scored),
        "total_items": len(scored),
        "clean_items": len(clean),
        "poisoned_items": len(poisoned),
        "detected_poisoned": detected,
        "hallucination_catch_rate": round(detected / len(poisoned), 4) if poisoned else None,
        "flagged_clean": flagged_clean,
        "false_positive_rate": round(flagged_clean / len(clean), 4) if clean else None,
        "items": scored,
    }


def score_leaf_groundedness(
    items: List[Dict[str, Any]],
    judge: Any = None,
    delay_s: float = 0.0,
    on_item: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    done: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Score agent explanations from live transcripts for groundedness (fail closed)."""
    if judge is None:
        judge = get_judge_model()
    scored = _score_items(items, judge, delay_s, on_item, _describe_leaf, done)

    total = len(scored)
    unsupported = sum(1 for x in scored if x["flagged"])
    finite = [x["faithfulness"] for x in scored if x["faithfulness"] is not None and math.isfinite(x["faithfulness"])]
    return {
        **_disclosure(judge, scored),
        "total_items": total,
        "grounded_items": total - unsupported,
        "unsupported_items": unsupported,
        "groundedness_rate": round((total - unsupported) / total, 4) if total else None,
        "mean_faithfulness": round(sum(finite) / len(finite), 4) if finite and len(finite) == total else None,
        "items": scored,
    }


def input_sha256(items: List[Dict[str, Any]]) -> str:
    """Identifies the job's inputs, so a partial is only resumed against the same items."""
    return hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _partial_path(out_path: Path) -> Path:
    return out_path.with_name(out_path.stem + ".partial.json")


def _deepeval_version() -> str:
    try:
        return importlib.metadata.version("deepeval")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def job_header(mode: str, judge: Any, items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Everything a saved row's score depends on. A partial is only resumed when all of it matches."""
    return {
        "mode": mode,
        "judge_model": _judge_label(judge),
        "input_sha256": input_sha256(items),
        "faithfulness_threshold": FAITHFULNESS_THRESHOLD,
        "reasoning_effort": JUDGE_REASONING_EFFORT,
        "deepeval_version": _deepeval_version(),
        "judge_protocol": JUDGE_PROTOCOL,
    }


def _fresh_resume_state() -> Dict[str, int]:
    return {"resumed_sessions": 0, "judge_errors_retried": 0}


def _writer(path: Path, header: Dict[str, Any], state: Dict[str, int]) -> Callable[[List[Dict[str, Any]]], None]:
    """Persist partial results after every item so a crash or a 429 keeps what quota already paid for."""
    def write(scored: List[Dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        target = _partial_path(path)
        tmp = target.with_name(target.name + ".tmp")
        # Write then rename, so an interrupted write never leaves a truncated partial behind.
        tmp.write_text(json.dumps({"status": "PARTIAL", **header, **state, "items": scored}, indent=2),
                       encoding="utf-8")
        os.replace(tmp, target)
    return write


class CorruptPartial(ValueError):
    """The saved partial result cannot be read."""


def _resume(partial: Path, header: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, int]]]:
    """
    Rows to reuse from an earlier run of the same job, plus the resume counts to carry forward;
    None when the partial belongs to another job. Rows with a judge error are judged again, and
    that retry is counted so the final result still discloses it.
    """
    try:
        data = json.loads(partial.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CorruptPartial(str(exc)) from exc
    if not isinstance(data, dict):
        raise CorruptPartial("not a JSON object")
    if any(data.get(key) != value for key, value in header.items()):
        return None
    try:
        saved = data.get("items") or []
        if not isinstance(saved, list) or not all(isinstance(r, dict) for r in saved):
            raise ValueError("items is not a list of objects")
        rows = [r for r in saved if r.get("id") and not r.get("judge_error")]
        state = {
            "resumed_sessions": int(data.get("resumed_sessions", 0)) + 1,
            "judge_errors_retried": int(data.get("judge_errors_retried", 0))
            + sum(1 for r in saved if r.get("judge_error")),
        }
    except (TypeError, ValueError) as exc:
        raise CorruptPartial(str(exc)) from exc
    return rows, state


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="DeepEval faithfulness guardrail runner")
    parser.add_argument("--mode", choices=["guardrail", "leaf"], default="guardrail",
                        help="guardrail (evaluates hallucination set) or leaf (evaluates leaf transcript)")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help="path to explanation_hallucination_set.json (guardrail mode)")
    parser.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT,
                        help="path to leaf_transcript.jsonl (leaf mode)")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="extra seconds between items; every judge call is already paced to the judge's limits")
    parser.add_argument("--output", type=Path, default=None,
                        help="output path for the results JSON")
    parser.add_argument("--live", action="store_true",
                        help="actually call the judge model (spends quota; needs lead approval)")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore an existing partial result and start over")
    args = parser.parse_args(argv)

    if args.mode == "guardrail":
        out_path = args.output or DEFAULT_GUARDRAIL_OUT
        items = json.loads(args.dataset.read_text(encoding="utf-8"))
    else:
        out_path = args.output or DEFAULT_LEAF_OUT
        items, skipped = items_from_leaf_transcript(args.transcript)
        print(f"Parsed {len(items)} eligible leaf entries (skipped: {skipped})...")
        if not items:
            print("No items to evaluate.")
            sys.exit(1)

    estimate = len(items) * JUDGE_CALLS_PER_ITEM
    if not args.live:
        limits = JUDGE_PROFILES.get(settings.eval_judge_model or "")
        days = f", about {math.ceil(estimate / limits.rpd)} day(s) of free-tier quota" if limits else ""
        print(f"Refusing to run without --live: {len(items)} items need about {estimate} judge calls{days} "
              f"(judge: {settings.eval_judge_model}). Quota is gated; get the lead's approval first.")
        sys.exit(2)

    ids = [item.get("id") for item in items]
    if not all(ids) or len(set(ids)) != len(ids):
        print("Every item needs a unique, non-empty id so an interrupted run can resume; fix the input.")
        sys.exit(2)

    judge = get_judge_model()
    header = job_header(args.mode, judge, items)
    partial = _partial_path(out_path)
    if args.fresh:
        partial.unlink(missing_ok=True)
    done: List[Dict[str, Any]] = []
    state = _fresh_resume_state()
    if partial.exists():
        try:
            resumed = _resume(partial, header)
        except CorruptPartial as exc:
            print(f"{partial} cannot be read ({exc}). Pass --fresh to start over.")
            sys.exit(2)
        if resumed is None:
            print(f"{partial} is from another judge, mode, input, scoring setup or judge protocol. "
                  f"Delete it or pass --fresh to start over.")
            sys.exit(2)
        done, state = resumed
        print(f"Resuming: {len(done)} of {len(items)} items already judged"
              f" ({state['judge_errors_retried']} judge error(s) to judge again).")

    left = len(items) - len(done)
    print(f"Running {args.mode} on {left} items, about {left * JUDGE_CALLS_PER_ITEM} judge calls "
          f"(judge {header['judge_model']})...")
    scorer = score_guardrail if args.mode == "guardrail" else score_leaf_groundedness
    write_partial = _writer(out_path, header, state)
    # Save this session's state up front, so a session that stops before finishing an item still counts.
    write_partial(done)
    try:
        results = scorer(items, judge=judge, delay_s=args.delay, on_item=write_partial, done=done)
    except JudgeQuotaExhausted as exc:
        print(f"Judge quota reached: {exc}. Progress is saved in {partial}; "
              f"run the same command again (after the quota resets) to resume.")
        sys.exit(EXIT_RESUMABLE)
    # A resumed run discloses that it was resumed and how many judge errors it judged again.
    results.update(state)
    # The job header (input hash, threshold, effort, deepeval version) ties the result to its dataset and rule.
    results.update(header)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if results["status"] == "OK":
        partial.unlink(missing_ok=True)
    else:
        # Keep the paid-for rows: the next run judges only the items that errored.
        write_partial(results["items"])
        print(f"{results['judge_errors']} item(s) had a judge error; run the same command again to judge "
              f"only those (progress kept in {partial}).")
    print(f"Results saved to {out_path} (status {results['status']}, judge {results['judge_model']}, "
          f"self-judging: {results['self_judging']})")
    if args.mode == "guardrail":
        print(f"  Catch rate: {results['detected_poisoned']}/{results['poisoned_items']}; "
              f"false positives: {results['flagged_clean']}/{results['clean_items']}")
    else:
        print(f"  Groundedness: {results['grounded_items']}/{results['total_items']}")
    if results["status"] != "OK":
        sys.exit(1)


if __name__ == "__main__":
    main()
