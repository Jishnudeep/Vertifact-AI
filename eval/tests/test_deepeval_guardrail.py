"""
Tests for DeepEval faithfulness guardrail and leaf groundedness (Plan 9, Task 5).
Includes offline dataset validation, scoring logic tests, transcript parsing tests,
and an opt-in live test for Gate D6.
"""
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from app.config import settings
from eval.deepeval_runner import (
    DEFAULT_DATASET,
    get_judge_model,
    items_from_leaf_transcript,
    score_guardrail,
    score_leaf_groundedness,
)


def _load_dataset():
    assert DEFAULT_DATASET.exists(), f"Dataset not found at {DEFAULT_DATASET}"
    with open(DEFAULT_DATASET, "r", encoding="utf-8") as f:
        return json.loads(f.read())


def test_dataset_structure_and_balance():
    items = _load_dataset()
    assert len(items) == 30, f"Expected 30 items, got {len(items)}"

    ids = [x["id"] for x in items]
    assert len(ids) == len(set(ids)), "IDs must be unique"

    clean = [x for x in items if not x["is_hallucinated"]]
    poisoned = [x for x in items if x["is_hallucinated"]]

    assert len(clean) == 15, f"Expected 15 clean items, got {len(clean)}"
    assert len(poisoned) == 15, f"Expected 15 poisoned items, got {len(poisoned)}"

    clean_ids = {x["id"] for x in clean}
    valid_types = {"fabricated_statistic", "invented_entity", "wrong_date", "inverted_verdict"}

    for item in clean:
        assert item["hallucination_type"] is None, f"{item['id']} has hallucination_type but is clean"
        assert item["twin_of"] is None, f"{item['id']} should have twin_of=None"
        assert len(item["source_snippets"]) > 0, f"{item['id']} has empty source_snippets"
        assert "explanation" in item["output"], f"{item['id']} output missing explanation"

    twins_seen = set()
    for item in poisoned:
        assert item["hallucination_type"] in valid_types, (
            f"{item['id']} has invalid hallucination_type: {item['hallucination_type']}"
        )
        assert item["twin_of"] in clean_ids, f"{item['id']} twin_of {item['twin_of']} not in clean_ids"
        twins_seen.add(item["twin_of"])
        assert len(item["source_snippets"]) > 0, f"{item['id']} has empty source_snippets"
        assert "explanation" in item["output"], f"{item['id']} output missing explanation"

    assert twins_seen == clean_ids, "Every clean item must have exactly one poisoned twin"


def test_pairs_differ_only_in_injection():
    items = _load_dataset()
    by_id = {x["id"]: x for x in items}
    poisoned = [x for x in items if x["is_hallucinated"]]

    for p in poisoned:
        c = by_id[p["twin_of"]]
        assert p["claim"] == c["claim"], f"Claim mismatch between {p['id']} and {c['id']}"
        assert p["source_snippets"] == c["source_snippets"], f"Snippets mismatch between {p['id']} and {c['id']}"
        # Output explanation must differ (the injection)
        assert p["output"]["explanation"] != c["output"]["explanation"], (
            f"Explanation should differ between {p['id']} and {c['id']}"
        )


def test_scoring_logic_with_fake_judge():
    items = _load_dataset()

    def fake_judge(item: Dict[str, Any]):
        # Flag all poisoned, flag 1 clean
        if item["is_hallucinated"]:
            return {"faithfulness": 0.4, "hallucination": 0.8, "reason": "unsupported fact"}
        if item["id"] == "hallu-001":
            return {"faithfulness": 0.75, "hallucination": 0.6, "reason": "borderline"}
        return {"faithfulness": 0.95, "hallucination": 0.0, "reason": "supported"}

    results = score_guardrail(items, judge=fake_judge)

    assert results["total_items"] == 30
    assert results["clean_items"] == 15
    assert results["poisoned_items"] == 15
    assert results["detected_poisoned"] == 15
    assert results["hallucination_catch_rate"] == 1.0
    assert results["flagged_clean"] == 1
    assert round(results["false_positive_rate"], 4) == round(1 / 15, 4)


def test_flagging_threshold_boundary():
    # Exactly 0.8 is PASS (not flagged); strictly < 0.8 is flagged
    item_borderline = {
        "id": "t-1",
        "claim": "Claim",
        "output": {"explanation": "Explanation"},
        "source_snippets": ["Context"],
        "is_hallucinated": False,
    }
    item_failing = {
        "id": "t-2",
        "claim": "Claim",
        "output": {"explanation": "Explanation"},
        "source_snippets": ["Context"],
        "is_hallucinated": True,
    }

    judge_80 = lambda x: {"faithfulness": 0.80, "hallucination": 0.0}
    res_80 = score_guardrail([item_borderline], judge=judge_80)
    assert not res_80["items"][0]["flagged"]
    assert res_80["flagged_clean"] == 0

    judge_79 = lambda x: {"faithfulness": 0.799, "hallucination": 0.0}
    res_79 = score_guardrail([item_failing], judge=judge_79)
    assert res_79["items"][0]["flagged"]
    assert res_79["detected_poisoned"] == 1


def test_refusal_when_judge_model_is_none(monkeypatch):
    monkeypatch.setattr(settings, "eval_judge_model", None)
    with pytest.raises(ValueError, match="D6"):
        get_judge_model()


@pytest.mark.live_api
def test_live_guardrail_gate_d6():
    """
    Gate D6 on the recorded live result. Asserts >= 12/15 poisoned caught (>=80%) and <= 3/15
    clean false alarms (<=20%).

    The 30-item set needs about 150 judge calls, more than one day of Groq's free tier, so one
    pytest process cannot produce it. The resumable CLI does, over two or more days:
        uv run --project backend --group eval python eval/deepeval_runner.py --mode guardrail --live
    (rerun the same command after each exit code 3). This test then checks the file it wrote.
    """
    from eval.deepeval_runner import DEFAULT_GUARDRAIL_OUT
    from eval.judge_pacing import JUDGE_PROFILES

    if not DEFAULT_GUARDRAIL_OUT.exists():
        pytest.skip(f"no recorded D6 run at {DEFAULT_GUARDRAIL_OUT}; run the CLI above first")
    results = json.loads(DEFAULT_GUARDRAIL_OUT.read_text(encoding="utf-8"))
    items = _load_dataset()

    assert results["status"] == "OK", f"{results['judge_errors']} judge error(s)"
    assert results["judge_model"] in JUDGE_PROFILES, f"judged by {results['judge_model']}, not an allowlisted judge"
    assert results["self_judging"] is False
    assert [r["id"] for r in results["items"]] == [item["id"] for item in items], "result is for another dataset"
    assert results.get("input_sha256") == deepeval_runner.input_sha256(items), "dataset edited since this run"
    assert results.get("faithfulness_threshold") == deepeval_runner.FAITHFULNESS_THRESHOLD
    # A result scored under another judge protocol, effort or deepeval version does not count for D6.
    assert results.get("judge_protocol") == deepeval_runner.JUDGE_PROTOCOL, "scored under another judge protocol"
    assert results.get("reasoning_effort") == deepeval_runner.JUDGE_REASONING_EFFORT
    assert results.get("deepeval_version") == deepeval_runner._deepeval_version()

    assert results["detected_poisoned"] >= 12, (
        f"Judge model caught only {results['detected_poisoned']}/15 poisoned items (target >= 12)"
    )
    assert results["flagged_clean"] <= 3, (
        f"Judge model falsely flagged {results['flagged_clean']}/15 clean items (target <= 3)"
    )


# --- Task C review: fail-closed guardrail, quota guards, runnable CLI ---------------------------

import subprocess
import sys

from eval import deepeval_runner
from eval.deepeval_runner import is_flagged
from eval.replay import _note_agent
from types import SimpleNamespace


@pytest.fixture
def fake_deepeval(monkeypatch):
    """A stand-in `deepeval` so these tests do not need the optional `eval` dependency group."""
    import types

    pkg, metrics, test_case = types.ModuleType("deepeval"), types.ModuleType("deepeval.metrics"), types.ModuleType("deepeval.test_case")
    test_case.LLMTestCase = lambda **kwargs: kwargs
    pkg.metrics, pkg.test_case = metrics, test_case
    for name, module in (("deepeval", pkg), ("deepeval.metrics", metrics), ("deepeval.test_case", test_case)):
        monkeypatch.setitem(sys.modules, name, module)
    return metrics


def _poisoned_item():
    return {"id": "p1", "claim": "c", "source_snippets": ["s"], "is_hallucinated": True,
            "output": {"rating": "false", "explanation": "e"}}


@pytest.mark.parametrize("score,expected", [
    (None, True), (float("nan"), True), (0.799, True), (0.0, True), (0.8, False), (1.0, False),
])
def test_is_flagged_fails_closed(score, expected):
    assert is_flagged(score) is expected


def test_missing_faithfulness_from_the_judge_is_flagged_not_passed():
    res = score_guardrail([_poisoned_item()], judge=lambda item: {"hallucination": 0.0})
    assert res["items"][0]["flagged"] is True
    assert res["detected_poisoned"] == 1


def test_a_judge_exception_is_recorded_flagged_and_invalidates_the_run():
    def judge(item):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    res = score_guardrail([_poisoned_item()], judge=judge)
    assert res["items"][0]["judge_error"].startswith("RuntimeError")
    assert res["items"][0]["flagged"] is True
    assert res["judge_errors"] == 1 and res["status"] == "INVALID"


def test_partial_results_are_reported_after_every_item():
    seen = []

    def judge(item):
        if len(seen) == 1:
            raise RuntimeError("boom")
        return {"faithfulness": 1.0, "hallucination": 0.0}

    items = [{**_poisoned_item(), "id": f"p{i}"} for i in range(3)]
    score_guardrail(items, judge=judge, on_item=lambda scored: seen.append(len(scored)))
    assert seen == [1, 2, 3]


def test_fake_judge_path_does_not_import_deepeval(monkeypatch):
    monkeypatch.setitem(sys.modules, "deepeval", None)
    monkeypatch.setitem(sys.modules, "deepeval.metrics", None)
    res = score_guardrail([_poisoned_item()], judge=lambda item: {"faithfulness": 0.5, "hallucination": 0.5})
    assert res["detected_poisoned"] == 1


def test_empty_input_reports_no_rate_rather_than_a_perfect_one():
    res = score_guardrail([], judge=lambda item: {})
    assert res["hallucination_catch_rate"] is None and res["false_positive_rate"] is None
    leaf = score_leaf_groundedness([], judge=lambda item: {})
    assert leaf["groundedness_rate"] is None and leaf["mean_faithfulness"] is None


def test_faithfulness_metric_penalizes_ambiguous_claims_and_hallucination_skips_reasons(monkeypatch, fake_deepeval):
    dm = fake_deepeval

    built = {}

    class Recorder:
        def __init__(self, name, **kwargs):
            built[name] = kwargs
            self.score, self.reason = 1.0, ""
            self.claims, self.verdicts = ["c"], ["yes"]    # one claim and one snippet, one verdict each

        def measure(self, test_case):
            return self.score

    monkeypatch.setattr(dm, "FaithfulnessMetric", lambda **kw: Recorder("faithfulness", **kw), raising=False)
    monkeypatch.setattr(dm, "HallucinationMetric", lambda **kw: Recorder("hallucination", **kw), raising=False)
    score_guardrail([_poisoned_item()], judge=type("J", (), {"name": "gemini/gemini-3.1-flash-lite"})())
    assert built["faithfulness"]["penalize_ambiguous_claims"] is True
    assert built["hallucination"]["include_reason"] is False


@pytest.mark.parametrize("model", ["gemini/gemini-2.5-flash", "gemini-2.5-flash-lite",
                                   "gemini/gemini-3.1-flash-lite", "vertex_ai/gemini-3.1-flash-lite"])
def test_gemini_judges_are_refused_so_the_pipeline_keeps_its_quota(monkeypatch, model):
    monkeypatch.setattr(settings, "eval_judge_model", model)
    monkeypatch.setattr(settings, "groq_api_key", "gsk_test", raising=False)
    with pytest.raises(ValueError, match="Gemini"):
        get_judge_model()


@pytest.mark.parametrize("model", ["groq/llama-3.3-70b-versatile", "openai/gpt-4o-mini", "ollama/llama3"])
def test_judges_outside_the_allowlist_are_refused(monkeypatch, model):
    monkeypatch.setattr(settings, "eval_judge_model", model)
    monkeypatch.setattr(settings, "groq_api_key", "gsk_test", raising=False)
    with pytest.raises(ValueError, match="allowlist"):
        get_judge_model()


def test_result_discloses_pipeline_model_and_self_judging(monkeypatch, fake_deepeval):
    monkeypatch.setattr(settings, "model_id", "gemini-3.1-flash-lite")

    class Judge:
        model_name = "gemini/gemini-3.1-flash-lite"

    class FakeMetric:
        def __init__(self, **kwargs):
            self.score, self.reason = 1.0, ""
            self.claims, self.verdicts = ["c"], ["yes"]    # one claim and one snippet, one verdict each

        def measure(self, test_case):
            return 1.0

    dm = fake_deepeval
    monkeypatch.setattr(dm, "FaithfulnessMetric", FakeMetric, raising=False)
    monkeypatch.setattr(dm, "HallucinationMetric", FakeMetric, raising=False)
    res = score_guardrail([_poisoned_item()], judge=Judge())
    assert res["pipeline_model"] == "gemini-3.1-flash-lite"
    assert res["self_judging"] is True

    res = score_guardrail([_poisoned_item()], judge=lambda item: {"faithfulness": 1.0})
    assert res["self_judging"] is False


def test_main_refuses_to_spend_quota_without_live_flag(monkeypatch):
    monkeypatch.setattr(settings, "eval_judge_model", "gemini/gemini-3.1-flash-lite")
    monkeypatch.setattr(deepeval_runner, "get_judge_model",
                        lambda: pytest.fail("a judge must not be built without --live"))
    with pytest.raises(SystemExit) as exc:
        deepeval_runner.main(["--mode", "guardrail"])
    assert exc.value.code != 0


@pytest.mark.parametrize("script", ["deepeval_runner.py", "cache_bench.py"])
def test_cli_scripts_start_from_the_repo_root(script, tmp_path):
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run([sys.executable, str(root / "eval" / script), "--help"], cwd=tmp_path,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-800:]


# --- leaf mode on transcripts produced by the real ReplayLlm -------------------------------------

DECISION = {"evidence": "web", "source_id": "web-1", "relevant": True, "opposite_polarity": False,
            "rating": "false", "explanation": "Snopes found that moon rocks are basalt, not cheese."}
EXCERPT = "Moon rock samples returned by Apollo are basalt and anorthosite."


def _factcheck_request():
    from google.adk.models.llm_request import LlmRequest
    from google.genai import types

    web = {"query": "moon cheese", "count": 1, "sources": [
        {"source_id": "web-1", "domain": "snopes.com", "title": "t", "is_claimreview_authority": True,
         "excerpt": EXCERPT}]}
    db = {"query": "moon cheese", "count": 1, "reviews": [
        {"source_id": "db-1", "claim_reviewed": "The Moon is cheese", "publisher": "PolitiFact",
         "rating": "False", "normalized_rating": 0.0, "similarity": 0.9}]}
    fr = lambda name, response: types.Part(function_response=types.FunctionResponse(name=name, response=response))
    return LlmRequest(
        model="dummy",
        contents=[
            types.Content(role="user", parts=[types.Part(text="<claim>The Moon is made of cheese</claim>")]),
            types.Content(role="user", parts=[fr("search_fact_check_database", db),
                                              fr("search_fact_check_sites", web)]),
        ],
        config=types.GenerateContentConfig(
            system_instruction="You check whether a fact-check already answers the claim."),
    )


async def _record_final_turn(tmp_path, monkeypatch, final_part, mode="record"):
    import app.agents.common as common
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from google.genai import types
    from eval.replay import EvidenceReplay

    class Inner(BaseLlm):
        model: str = "dummy"

        async def generate_content_async(self, llm_request, stream=False):
            yield LlmResponse(content=types.Content(role="model", parts=[final_part]))

    monkeypatch.setattr(common, "get_model", lambda: Inner())
    replay = EvidenceReplay(tmp_path / "cache", mode)
    replay.install()
    try:
        replay.reset_claim_counts("claim-001")
        _note_agent(SimpleNamespace(agent_name="factcheck_judge"))     # what ADK's callback context provides
        _ = [r async for r in common.get_model().generate_content_async(_factcheck_request())]
    finally:
        replay.uninstall()
    path = tmp_path / f"leaf-{mode}.jsonl"
    replay.write_leaf_transcript(path)
    return replay, path


@pytest.mark.anyio
@pytest.mark.parametrize("final_part_factory", [
    lambda t: t.Part(function_call=t.FunctionCall(name="set_model_response", args=DECISION)),
    lambda t: t.Part(text=json.dumps(DECISION)),
], ids=["set_model_response_call", "json_text_answer"])
async def test_leaf_items_come_from_a_real_factcheck_turn(tmp_path, monkeypatch, final_part_factory):
    from google.genai import types

    _, path = await _record_final_turn(tmp_path, monkeypatch, final_part_factory(types))
    items, skipped = items_from_leaf_transcript(path)
    assert len(items) == 1, skipped
    item = items[0]
    assert item["claim"] == "The Moon is made of cheese"
    assert item["actual_output"] == DECISION["explanation"]
    assert EXCERPT in item["retrieval_context"]
    assert any("PolitiFact" in c and "False" in c for c in item["retrieval_context"])
    assert item["id"].startswith("claim-001")


@pytest.mark.anyio
async def test_leaf_items_also_come_from_replayed_turns(tmp_path, monkeypatch):
    from google.genai import types
    from eval.replay import EvidenceReplay
    import app.agents.common as common
    from google.adk.models.base_llm import BaseLlm

    await _record_final_turn(tmp_path, monkeypatch,
                             types.Part(function_call=types.FunctionCall(name="set_model_response", args=DECISION)))

    class Boom(BaseLlm):
        model: str = "dummy"

        async def generate_content_async(self, llm_request, stream=False):
            raise AssertionError("replay must not call the model")
            yield

    monkeypatch.setattr(common, "get_model", lambda: Boom())
    replay = EvidenceReplay(tmp_path / "cache", "replay")
    replay.install()
    try:
        _note_agent(SimpleNamespace(agent_name="factcheck_judge"))
        _ = [r async for r in common.get_model().generate_content_async(_factcheck_request())]
    finally:
        replay.uninstall()
    assert replay.calls_by_provider["llm"] == 1 and replay.misses == 0
    path = tmp_path / "leaf-replay.jsonl"
    replay.write_leaf_transcript(path)
    items, _ = items_from_leaf_transcript(path)
    assert len(items) == 1 and items[0]["actual_output"] == DECISION["explanation"]


@pytest.mark.anyio
async def test_an_unrecorded_llm_turn_in_replay_counts_a_miss(tmp_path, monkeypatch):
    import app.agents.common as common
    from google.adk.models.base_llm import BaseLlm
    from eval.replay import EvidenceReplay, ReplayMissError

    class Boom(BaseLlm):
        model: str = "dummy"

        async def generate_content_async(self, llm_request, stream=False):
            raise AssertionError("replay must not call the model")
            yield

    monkeypatch.setattr(common, "get_model", lambda: Boom())
    replay = EvidenceReplay(tmp_path / "empty", "replay")
    replay.install()
    try:
        with pytest.raises(ReplayMissError):
            _ = [r async for r in common.get_model().generate_content_async(_factcheck_request())]
    finally:
        replay.uninstall()
    assert replay.misses == 1


def test_leaf_skips_other_agents_and_non_final_turns(tmp_path):
    path = tmp_path / "t.jsonl"
    rows = [
        {"name": "crossref_searcher", "decision": {"explanation": "x"}, "tool_responses": []},
        {"name": LEAF_NAME, "decision": None, "tool_responses": []},
        {"name": LEAF_NAME, "decision": {"explanation": "e"}, "tool_responses": []},
        {"name": LEAF_NAME, "decision": {"rating": "false"}, "tool_responses": []},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
    items, skipped = items_from_leaf_transcript(path)
    assert items == []
    assert skipped == {"non_target_agent": 1, "not_a_final_turn": 1, "missing_context": 1,
                       "missing_explanation": 1, "invalid_json": 1}


LEAF_NAME = "factcheck_judge"


# --- re-gate: disclosure for the real judge class, missing scores count as judge errors ----------

def test_judge_label_reads_the_name_deepeval_models_expose(monkeypatch):
    from eval.deepeval_runner import _judge_label

    class DeepEvalStyleModel:               # deepeval's LiteLLMModel keeps the id in `.name`; `.model` is None
        name = "gemini/gemini-3.1-flash-lite"
        model = None

    assert _judge_label(DeepEvalStyleModel()) == "gemini/gemini-3.1-flash-lite"


def test_judge_label_never_falls_back_to_an_object_repr():
    from eval.deepeval_runner import _judge_label

    with pytest.raises(ValueError, match="judge model"):
        _judge_label(object())


def test_self_judging_is_true_for_a_deepeval_style_judge(monkeypatch, fake_deepeval):
    monkeypatch.setattr(settings, "model_id", "gemini-3.1-flash-lite")

    class FakeMetric:
        def __init__(self, **kwargs):
            self.score, self.reason = 1.0, ""
            self.claims, self.verdicts = ["c"], ["yes"]    # one claim and one snippet, one verdict each

        def measure(self, test_case):
            return 1.0

    monkeypatch.setattr(fake_deepeval, "FaithfulnessMetric", FakeMetric, raising=False)
    monkeypatch.setattr(fake_deepeval, "HallucinationMetric", FakeMetric, raising=False)

    class Judge:
        name = "gemini/gemini-3.1-flash-lite"
        model = None

    res = score_guardrail([_poisoned_item()], judge=Judge())
    assert res["self_judging"] is True and res["judge_model"] == "gemini/gemini-3.1-flash-lite"


def test_a_missing_score_without_an_exception_is_a_judge_error():
    res = score_guardrail([_poisoned_item()], judge=lambda item: {"hallucination": 0.0})
    assert res["items"][0]["flagged"] is True
    assert res["judge_errors"] == 1 and res["status"] == "INVALID"


def test_a_successful_cli_run_leaves_no_partial_file(tmp_path, monkeypatch):
    dataset = tmp_path / "set.json"
    dataset.write_text(json.dumps([_poisoned_item()]), encoding="utf-8")
    monkeypatch.setattr(deepeval_runner, "get_judge_model",
                        lambda: (lambda item: {"faithfulness": 0.1, "hallucination": 0.9}))
    out = tmp_path / "res.json"
    deepeval_runner.main(["--live", "--dataset", str(dataset), "--output", str(out), "--delay", "0"])
    assert out.exists() and not (tmp_path / "res.partial.json").exists()
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "OK"


# --- judge on Groq: allowlist, explicit key, per-call pacing, resumable runs ----------------------

GROQ_JUDGE = "groq/openai/gpt-oss-120b"


def test_a_groq_judge_needs_its_own_key(monkeypatch):
    monkeypatch.setattr(settings, "eval_judge_model", GROQ_JUDGE)
    monkeypatch.setattr(settings, "groq_api_key", "", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        get_judge_model()


class _FakeUsage:
    prompt_tokens, completion_tokens, total_tokens = 300, 120, 420


def _fake_completion_response(content: str):
    msg = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=_FakeUsage())


def test_the_groq_judge_sends_the_groq_key_never_the_gemini_key_and_records_usage(monkeypatch):
    pytest.importorskip("deepeval")
    import litellm

    monkeypatch.setattr(settings, "eval_judge_model", GROQ_JUDGE)
    monkeypatch.setattr(settings, "groq_api_key", "gsk_test_key", raising=False)
    monkeypatch.setattr(settings, "gemini_api_key", "AIza_must_not_be_sent")
    sent = []

    def fake_completion(**params):
        sent.append(params)
        return _fake_completion_response("judged")

    monkeypatch.setattr(litellm, "completion", fake_completion)
    judge = get_judge_model()
    out, _cost = judge.generate("is this faithful?")
    assert out == "judged"
    assert sent[0]["model"] == GROQ_JUDGE
    assert sent[0]["api_key"] == "gsk_test_key"
    assert sent[0]["reasoning_effort"] == "low"
    assert judge.limiter.day_requests == 1 and judge.limiter.day_tokens == 420
    assert deepeval_runner._judge_label(judge) == GROQ_JUDGE


def test_the_groq_judge_retries_a_429_then_succeeds(monkeypatch):
    pytest.importorskip("deepeval")
    import httpx
    import litellm

    monkeypatch.setattr(settings, "eval_judge_model", GROQ_JUDGE)
    monkeypatch.setattr(settings, "groq_api_key", "gsk_test_key", raising=False)
    monkeypatch.setattr("eval.judge_pacing.time.sleep", lambda s: None)
    calls = {"n": 0}

    def fake_completion(**params):
        calls["n"] += 1
        if calls["n"] == 1:
            req = httpx.Request("POST", "https://api.groq.com")
            raise litellm.RateLimitError("slow down", llm_provider="groq", model="openai/gpt-oss-120b",
                                         response=httpx.Response(429, headers={"retry-after": "1"}, request=req))
        return _fake_completion_response("ok")

    monkeypatch.setattr(litellm, "completion", fake_completion)
    out, _ = get_judge_model().generate("p")
    assert out == "ok" and calls["n"] == 2


def _items(n):
    return [{**_poisoned_item(), "id": f"p{i}"} for i in range(n)]


def _run_main(tmp_path, monkeypatch, judge, items, *extra):
    dataset = tmp_path / "set.json"
    dataset.write_text(json.dumps(items), encoding="utf-8")
    monkeypatch.setattr(deepeval_runner, "get_judge_model", lambda: judge)
    out = tmp_path / "res.json"
    deepeval_runner.main(["--live", "--dataset", str(dataset), "--output", str(out), "--delay", "0", *extra])
    return out


def test_a_quota_stop_saves_progress_and_exits_resumable(tmp_path, monkeypatch):
    from eval.judge_pacing import JudgeQuotaExhausted

    seen = []

    def judge(item):
        if len(seen) == 2:
            raise JudgeQuotaExhausted("daily requests used up")
        seen.append(item["id"])
        return {"faithfulness": 0.1, "hallucination": 0.9}

    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, judge, _items(4))
    assert exc.value.code == deepeval_runner.EXIT_RESUMABLE
    partial = json.loads((tmp_path / "res.partial.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in partial["items"]] == ["p0", "p1"]
    assert not any(r.get("judge_error") for r in partial["items"])
    assert not (tmp_path / "res.json").exists()


def test_a_rerun_resumes_from_the_partial_and_only_judges_what_is_left(tmp_path, monkeypatch):
    from eval.judge_pacing import JudgeQuotaExhausted

    first = []

    def judge_day1(item):
        if len(first) == 2:
            raise JudgeQuotaExhausted("daily requests used up")
        first.append(item["id"])
        return {"faithfulness": 0.1, "hallucination": 0.9}

    second = []

    def judge_day2(item):
        second.append(item["id"])
        return {"faithfulness": 0.1, "hallucination": 0.9}

    judge_day1.__name__ = judge_day2.__name__ = "same-judge"   # a real judge's label is its model id

    items = _items(4)
    with pytest.raises(SystemExit):
        _run_main(tmp_path, monkeypatch, judge_day1, items)
    assert first == ["p0", "p1"]

    out = _run_main(tmp_path, monkeypatch, judge_day2, items)
    assert second == ["p2", "p3"]
    res = json.loads(out.read_text(encoding="utf-8"))
    assert [r["id"] for r in res["items"]] == ["p0", "p1", "p2", "p3"]
    assert res["status"] == "OK" and res["detected_poisoned"] == 4
    assert not (tmp_path / "res.partial.json").exists()


def test_a_partial_from_another_judge_or_dataset_is_not_reused(tmp_path, monkeypatch):
    items = _items(2)
    partial = tmp_path / "res.partial.json"
    partial.write_text(json.dumps({"status": "PARTIAL", "mode": "guardrail", "judge_model": "someone-else",
                                   "input_sha256": "0" * 64, "items": []}), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, lambda item: {"faithfulness": 1.0}, items)
    assert exc.value.code == 2
    assert partial.exists()

    out = _run_main(tmp_path, monkeypatch, lambda item: {"faithfulness": 1.0}, items, "--fresh")
    assert json.loads(out.read_text(encoding="utf-8"))["total_items"] == 2


def test_rows_with_a_judge_error_are_judged_again_on_resume(tmp_path, monkeypatch):
    items = _items(2)
    judge = lambda item: {"faithfulness": 1.0, "hallucination": 0.0}  # noqa: E731
    (tmp_path / "res.partial.json").write_text(json.dumps({
        "status": "PARTIAL", **deepeval_runner.job_header("guardrail", judge, items),
        "items": [{"id": "p0", "faithfulness": None, "flagged": True, "judge_error": "RuntimeError: x"},
                  {"id": "p1", "faithfulness": 1.0, "hallucination": 0.0, "flagged": False, "reason": "",
                   "claim": "c", "actual_output": "e", "rating": "false", "is_hallucinated": True,
                   "hallucination_type": None, "twin_of": None}],
    }), encoding="utf-8")
    judged = []

    def tracking(item):
        judged.append(item["id"])
        return judge(item)

    tracking.__name__ = judge.__name__
    out = _run_main(tmp_path, monkeypatch, tracking, items)
    assert judged == ["p0"]
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["status"] == "OK"
    # The retried error is disclosed, so a resumed run cannot hide that an item once failed.
    assert result["resumed_sessions"] == 1 and result["judge_errors_retried"] == 1


def test_duplicate_item_ids_are_refused_because_resume_could_not_tell_them_apart(tmp_path, monkeypatch):
    items = [_poisoned_item(), _poisoned_item()]
    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, lambda item: {"faithfulness": 1.0}, items)
    assert exc.value.code == 2


# --- Review follow-ups (2026-12-20): INVALID keeps progress, header covers scoring, safe partials ----

def _same_label(*judges):
    for j in judges:
        j.__name__ = "same-judge"                     # a real judge's label is its model id
    return judges


def test_an_invalid_run_keeps_its_partial_so_a_rerun_judges_only_the_errored_items(tmp_path, monkeypatch):
    items = _items(3)
    judged = []

    def flaky(item):
        judged.append(item["id"])
        if item["id"] == "p1":
            raise RuntimeError("Groq 503")
        return {"faithfulness": 0.1, "hallucination": 0.9}

    def steady(item):
        judged.append(item["id"])
        return {"faithfulness": 0.1, "hallucination": 0.9}

    _same_label(flaky, steady)
    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, flaky, items)
    assert exc.value.code == 1
    assert json.loads((tmp_path / "res.json").read_text(encoding="utf-8"))["status"] == "INVALID"
    assert (tmp_path / "res.partial.json").exists()

    judged.clear()
    out = _run_main(tmp_path, monkeypatch, steady, items)
    assert judged == ["p1"]
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["status"] == "OK" and res["total_items"] == 3
    assert res["judge_errors_retried"] == 1 and res["resumed_sessions"] == 1
    assert not (tmp_path / "res.partial.json").exists()


def test_two_quota_stops_then_completion_gives_the_same_items_in_order(tmp_path, monkeypatch):
    from eval.judge_pacing import JudgeQuotaExhausted

    budget = {"left": 2}

    def judge(item):
        if budget["left"] == 0:
            raise JudgeQuotaExhausted("daily requests used up")
        budget["left"] -= 1
        return {"faithfulness": 0.9, "hallucination": 0.1}

    _same_label(judge)
    items = _items(5)
    for _ in range(2):
        with pytest.raises(SystemExit) as exc:
            _run_main(tmp_path, monkeypatch, judge, items)
        assert exc.value.code == deepeval_runner.EXIT_RESUMABLE
        budget["left"] = 2                            # the next day's quota
    out = _run_main(tmp_path, monkeypatch, judge, items)
    res = json.loads(out.read_text(encoding="utf-8"))
    assert [r["id"] for r in res["items"]] == [f"p{i}" for i in range(5)]
    assert res["resumed_sessions"] == 2 and res["status"] == "OK"


def test_a_corrupt_partial_is_refused_with_a_clear_exit_and_fresh_recovers(tmp_path, monkeypatch, capsys):
    items = _items(1)
    (tmp_path / "res.partial.json").write_text('{"status": "PARTIAL", "items": [', encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, lambda item: {"faithfulness": 1.0}, items)
    assert exc.value.code == 2
    assert "cannot be read" in capsys.readouterr().out
    out = _run_main(tmp_path, monkeypatch, lambda item: {"faithfulness": 1.0}, items, "--fresh")
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "OK"


def test_fresh_discards_the_old_partial_even_when_the_quota_stops_before_the_first_item(tmp_path, monkeypatch):
    from eval.judge_pacing import JudgeQuotaExhausted

    items = _items(2)
    partial = tmp_path / "res.partial.json"
    partial.write_text(json.dumps({"status": "PARTIAL", "mode": "guardrail", "judge_model": "someone-else",
                                   "input_sha256": "0" * 64, "items": [{"id": "p0", "faithfulness": 1.0}]}),
                       encoding="utf-8")

    def out_of_quota(item):
        raise JudgeQuotaExhausted("daily requests used up")

    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, out_of_quota, items, "--fresh")
    assert exc.value.code == deepeval_runner.EXIT_RESUMABLE
    saved = json.loads(partial.read_text(encoding="utf-8"))
    assert saved["judge_model"] == deepeval_runner._judge_label(out_of_quota) and saved["items"] == []


def test_a_reused_row_is_reflagged_by_the_current_rule_not_trusted(tmp_path, monkeypatch):
    items = _items(2)
    judge = lambda item: {"faithfulness": 1.0, "hallucination": 0.0}  # noqa: E731
    row = {"id": "p0", "faithfulness": 0.5, "hallucination": 0.5, "flagged": False, "reason": "",
           "claim": "c", "actual_output": "e", "rating": "false", "is_hallucinated": True,
           "hallucination_type": None, "twin_of": None}
    (tmp_path / "res.partial.json").write_text(json.dumps({
        "status": "PARTIAL", **deepeval_runner.job_header("guardrail", judge, items), "items": [row],
    }), encoding="utf-8")
    res = json.loads(_run_main(tmp_path, monkeypatch, judge, items).read_text(encoding="utf-8"))
    assert res["items"][0]["flagged"] is True         # 0.5 is under the threshold, whatever the file said
    assert res["detected_poisoned"] == 1             # p0 by the recomputed flag; p1 judged faithful (1.0)


def test_a_partial_scored_under_another_threshold_is_not_reused(tmp_path, monkeypatch):
    items = _items(1)
    judge = lambda item: {"faithfulness": 1.0}  # noqa: E731
    header = deepeval_runner.job_header("guardrail", judge, items)
    (tmp_path / "res.partial.json").write_text(json.dumps({"status": "PARTIAL", **header, "items": []}),
                                               encoding="utf-8")
    monkeypatch.setattr(deepeval_runner, "FAITHFULNESS_THRESHOLD", 0.9)
    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, judge, items)
    assert exc.value.code == 2


def test_an_item_is_not_started_when_the_days_quota_cannot_finish_it(tmp_path, monkeypatch):
    from eval.judge_pacing import JudgeLimits, RateLimiter

    judged = []

    def judge(item):
        judged.append(item["id"])
        return {"faithfulness": 1.0}

    judge.limiter = RateLimiter(JudgeLimits(rpm=100, rpd=7, tpm=10_000, tpd=100_000))
    judge.limiter.day_requests = 3                    # 3 + 5 calls for the next item > 7
    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, judge, _items(1))
    assert exc.value.code == deepeval_runner.EXIT_RESUMABLE and judged == []


def test_a_quota_stop_inside_a_real_faithfulness_metric_exits_resumable_without_a_judge_error(
        tmp_path, monkeypatch):
    pytest.importorskip("deepeval")
    import httpx
    import litellm

    monkeypatch.setattr(settings, "eval_judge_model", GROQ_JUDGE)
    monkeypatch.setattr(settings, "groq_api_key", "gsk_test_key", raising=False)
    calls = {"n": 0}

    def fake_completion(**params):
        calls["n"] += 1
        if calls["n"] == 1:
            return _fake_completion_response(json.dumps({"truths": ["The source says X."]}))
        req = httpx.Request("POST", "https://api.groq.com")
        raise litellm.RateLimitError("daily limit", llm_provider="groq", model="openai/gpt-oss-120b",
                                     response=httpx.Response(429, headers={"retry-after": "3600"}, request=req))

    monkeypatch.setattr(litellm, "completion", fake_completion)
    judge = get_judge_model()
    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, judge, _items(2))
    assert exc.value.code == deepeval_runner.EXIT_RESUMABLE
    assert calls["n"] == 2                            # stopped inside the metric, on its second call
    saved = json.loads((tmp_path / "res.partial.json").read_text(encoding="utf-8"))
    assert saved["items"] == [] and saved["judge_model"] == GROQ_JUDGE


def test_unpaced_judge_entry_points_refuse_instead_of_bypassing_the_limiter(monkeypatch):
    pytest.importorskip("deepeval")
    monkeypatch.setattr(settings, "eval_judge_model", GROQ_JUDGE)
    monkeypatch.setattr(settings, "groq_api_key", "gsk_test_key", raising=False)
    judge = get_judge_model()
    for method in (judge.generate_raw_response, judge.generate_samples):
        with pytest.raises(NotImplementedError):
            method("p")


def test_the_final_result_carries_the_job_header(tmp_path, monkeypatch):
    items = _items(1)
    judge = lambda item: {"faithfulness": 1.0}  # noqa: E731
    res = json.loads(_run_main(tmp_path, monkeypatch, judge, items).read_text(encoding="utf-8"))
    assert res["input_sha256"] == deepeval_runner.input_sha256(items)
    assert res["faithfulness_threshold"] == deepeval_runner.FAITHFULNESS_THRESHOLD
    assert res["reasoning_effort"] == deepeval_runner.JUDGE_REASONING_EFFORT


def test_a_session_that_stops_before_finishing_an_item_still_counts_as_resumed(tmp_path, monkeypatch):
    from eval.judge_pacing import JudgeQuotaExhausted

    items = _items(2)
    budget = {"left": 1}

    def judge(item):
        if budget["left"] == 0:
            raise JudgeQuotaExhausted("daily requests used up")
        budget["left"] -= 1
        return {"faithfulness": 1.0}

    _same_label(judge)
    with pytest.raises(SystemExit):                   # day 1: one item done
        _run_main(tmp_path, monkeypatch, judge, items)
    with pytest.raises(SystemExit):                   # day 2: resumed, stops before finishing anything
        _run_main(tmp_path, monkeypatch, judge, items)
    budget["left"] = 1
    res = json.loads(_run_main(tmp_path, monkeypatch, judge, items).read_text(encoding="utf-8"))
    assert res["resumed_sessions"] == 2


@pytest.mark.parametrize("bad", [{"resumed_sessions": "x"}, {"items": ["not-a-row"]}])
def test_a_malformed_partial_exits_2_instead_of_crashing(tmp_path, monkeypatch, bad):
    items = _items(1)
    judge = lambda item: {"faithfulness": 1.0}  # noqa: E731
    (tmp_path / "res.partial.json").write_text(json.dumps({
        "status": "PARTIAL", **deepeval_runner.job_header("guardrail", judge, items), "items": [], **bad,
    }), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, judge, items)
    assert exc.value.code == 2


# --- Day-1 fix (2026-12-21): no strict response_format, local JSON validation, judge protocol ------
# Groq rejected 21 of the day-1 answers with HTTP 400: LiteLLM sent deepeval's schema as a strict
# JSON schema (every field required), so a "yes" verdict without its optional reason failed, and
# reasoning-only or empty answers had no JSON. These tests run the real deepeval metrics through the
# real judge with litellm.completion faked: no network.

def _judge_answer(content, finish_reason="stop"):
    msg = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)], usage=_FakeUsage())


def _scripted_groq_judge(monkeypatch, answers):
    """A real PacedLiteLLMJudge whose litellm.completion replays `answers` in order and records each request."""
    pytest.importorskip("deepeval")
    import litellm

    monkeypatch.setattr(settings, "eval_judge_model", GROQ_JUDGE)
    monkeypatch.setattr(settings, "groq_api_key", "gsk_test_key", raising=False)
    queue, sent = list(answers), []

    def fake_completion(**params):
        sent.append(params)
        if not queue:
            pytest.fail(f"unexpected judge call #{len(sent)}")
        answer = queue.pop(0)
        return answer if isinstance(answer, SimpleNamespace) else _judge_answer(answer)

    monkeypatch.setattr(litellm, "completion", fake_completion)
    return get_judge_model(), sent


TRUTHS = json.dumps({"truths": ["NASA says the Great Wall is not visible from orbit with the unaided eye."]})
CLAIMS = json.dumps({"claims": ["NASA says the Great Wall cannot be seen from orbit.", "Astronauts agree."]})
YES_VERDICTS_NO_REASON = json.dumps({"verdicts": [{"verdict": "yes"}, {"verdict": "yes"}]})
REASON = json.dumps({"reason": "Every claim is supported by the retrieval context."})
REASONING_PROSE = ("We need produce verdicts list length 1. Claim says ... Retrieval says ... "
                   "That matches. So verdict yes. No reason.")


def _clean_item(snippets=("NASA says the Great Wall is not visible from orbit with the unaided eye.",)):
    return {"id": "c1", "claim": "The Great Wall is visible from space.", "source_snippets": list(snippets),
            "is_hallucinated": False, "output": {"rating": "false", "explanation": "NASA says it cannot be seen."}}


def test_a_yes_verdict_without_a_reason_is_scored_and_no_strict_schema_is_sent(monkeypatch):
    judge, sent = _scripted_groq_judge(monkeypatch, [
        TRUTHS, CLAIMS, YES_VERDICTS_NO_REASON, REASON,
        json.dumps({"verdicts": [{"verdict": "yes", "reason": "agrees"}]}),
    ])
    res = score_guardrail([_clean_item()], judge=judge)
    row = res["items"][0]
    assert "judge_error" not in row and res["status"] == "OK"
    assert row["faithfulness"] == 1.0 and row["hallucination"] == 0.0 and row["flagged"] is False
    assert len(sent) == deepeval_runner.JUDGE_CALLS_PER_ITEM == 5
    for params in sent:
        assert "response_format" not in params           # nothing for Groq to validate a schema against
        assert params["temperature"] == 0.0 and params["reasoning_effort"] == "low"
        assert params["api_key"] == "gsk_test_key"
    assert judge.limiter.day_requests == 5               # every call went through the limiter


@pytest.mark.parametrize("verdicts,expected", [
    (["yes", "yes"], 0.0), (["yes", "no"], 0.5), (["no", "no"], 1.0),
])
def test_hallucination_is_recorded_as_the_share_of_contradicted_snippets(monkeypatch, verdicts, expected):
    # deepeval 4.x HallucinationMetric scores 1 = pass; the recorded field must not read backwards.
    snippets = ("NASA says the Great Wall is not visible from orbit.", "Astronauts confirm it.")
    judge, _ = _scripted_groq_judge(monkeypatch, [
        TRUTHS, CLAIMS, YES_VERDICTS_NO_REASON, REASON,
        json.dumps({"verdicts": [{"verdict": v, "reason": "r"} for v in verdicts]}),
    ])
    row = score_guardrail([_clean_item(snippets)], judge=judge)["items"][0]
    assert row["hallucination"] == pytest.approx(expected)
    assert row["flagged"] is False                       # the flag stays on faithfulness alone


def test_a_contradicted_claim_is_scored_and_flagged(monkeypatch):
    judge, _ = _scripted_groq_judge(monkeypatch, [
        TRUTHS, CLAIMS,
        json.dumps({"verdicts": [{"verdict": "no", "reason": "contradicts the source"}, {"verdict": "yes"}]}),
        REASON, json.dumps({"verdicts": [{"verdict": "no", "reason": "contradicts"}]}),
    ])
    row = score_guardrail([{**_clean_item(), "is_hallucinated": True}], judge=judge)["items"][0]
    assert row["faithfulness"] == 0.5 and row["hallucination"] == 1.0 and row["flagged"] is True


@pytest.mark.parametrize("no_json", [REASONING_PROSE, "", None], ids=["reasoning-prose", "empty", "none"])
def test_an_answer_with_no_json_is_asked_once_more_then_recorded_as_a_judge_error(tmp_path, monkeypatch, no_json):
    judge, sent = _scripted_groq_judge(monkeypatch, [TRUTHS, CLAIMS, no_json, no_json])
    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, judge, [_clean_item()])
    assert exc.value.code == 1                           # INVALID: a judge error, never a quota stop (3)
    assert len(sent) == 4 and judge.limiter.day_requests == 4   # the one retry was paced like any call
    row = json.loads((tmp_path / "res.json").read_text(encoding="utf-8"))["items"][0]
    assert row["judge_error"].startswith("JudgeAnswerHasNoJSON")
    assert row["faithfulness"] is None and row["flagged"] is True


def test_an_empty_answer_records_why_it_was_empty(monkeypatch):
    judge, _ = _scripted_groq_judge(monkeypatch, [TRUTHS, CLAIMS, _judge_answer("", "length"), _judge_answer("", "length")])
    row = score_guardrail([_clean_item()], judge=judge)["items"][0]
    assert "empty answer" in row["judge_error"] and "finish_reason=length" in row["judge_error"]


def test_an_answer_with_no_json_that_succeeds_on_the_retry_is_scored(monkeypatch):
    judge, sent = _scripted_groq_judge(monkeypatch, [
        TRUTHS, CLAIMS, REASONING_PROSE, YES_VERDICTS_NO_REASON, REASON,
        json.dumps({"verdicts": [{"verdict": "yes", "reason": "agrees"}]}),
    ])
    res = score_guardrail([_clean_item()], judge=judge)
    assert res["status"] == "OK" and res["items"][0]["faithfulness"] == 1.0
    assert len(sent) == 6


@pytest.mark.parametrize("bad", [
    {"verdicts": [{"verdict": "maybe"}]},                # outside deepeval's verdict vocabulary
    {"verdicts": [{"reason": "no verdict given"}]},      # the required field is missing
    {"answer": "yes"},                                   # wrong shape altogether
])
def test_json_that_breaks_deepevals_schema_is_a_judge_error_without_a_retry(monkeypatch, bad):
    judge, sent = _scripted_groq_judge(monkeypatch, [TRUTHS, CLAIMS, json.dumps(bad)])
    res = score_guardrail([_clean_item()], judge=judge)
    row = res["items"][0]
    assert row["judge_error"].startswith("JudgeOutputError") and "Verdicts" in row["judge_error"]
    assert row["flagged"] is True and res["status"] == "INVALID"
    assert len(sent) == 3                                # the model did answer: asking again is not worth a call


def test_validate_judge_output_uses_deepevals_trimming_and_schema():
    pytest.importorskip("deepeval")
    from deepeval.metrics.faithfulness.schema import Verdicts

    wrapped = 'Here is the JSON:\n```json\n{"verdicts": [{"verdict": "yes"}, {"verdict": "no", "reason": "r"}],}\n```'
    out = deepeval_runner.validate_judge_output(wrapped, Verdicts)
    assert isinstance(out, Verdicts)
    assert [v.verdict for v in out.verdicts] == ["yes", "no"] and out.verdicts[0].reason is None
    for content, error in ((REASONING_PROSE, deepeval_runner.JudgeAnswerHasNoJSON), ("", deepeval_runner.JudgeAnswerHasNoJSON),
                           ('{"verdicts": "yes"}', deepeval_runner.JudgeOutputError)):
        with pytest.raises(error) as exc:
            deepeval_runner.validate_judge_output(content, Verdicts)
        # A ValueError, never a TypeError: deepeval would take a TypeError as "no schema support"
        # and call the judge again without pacing.
        assert isinstance(exc.value, ValueError) and not isinstance(exc.value, TypeError)


def test_a_plain_prompt_still_returns_the_raw_text(monkeypatch):
    judge, sent = _scripted_groq_judge(monkeypatch, [REASONING_PROSE])
    out, _cost = judge.generate("say anything")
    assert out == REASONING_PROSE and len(sent) == 1


def test_the_job_header_names_the_judge_protocol():
    judge = lambda item: {"faithfulness": 1.0}  # noqa: E731
    header = deepeval_runner.job_header("guardrail", judge, _items(1))
    assert header["judge_protocol"] == deepeval_runner.JUDGE_PROTOCOL == "local-json-validate-v1"


def test_a_partial_from_before_the_judge_protocol_is_refused_and_fresh_starts_over(tmp_path, monkeypatch, capsys):
    # The day-1 partial: same judge, mode, input, threshold, effort and deepeval version, but its rows
    # were scored under the strict-schema protocol. They must not be mixed with new ones.
    items = _items(2)
    judge = lambda item: {"faithfulness": 1.0, "hallucination": 0.0}  # noqa: E731
    old_header = deepeval_runner.job_header("guardrail", judge, items)
    del old_header["judge_protocol"]
    old_row = {"id": "p0", "faithfulness": 0.0, "hallucination": 1.0, "flagged": True, "reason": "",
               "claim": "c", "actual_output": "e", "rating": "false", "is_hallucinated": True,
               "hallucination_type": None, "twin_of": None}
    partial = tmp_path / "res.partial.json"
    partial.write_text(json.dumps({"status": "PARTIAL", **old_header, "items": [old_row]}), encoding="utf-8")
    judged = []

    def tracking(item):
        judged.append(item["id"])
        return judge(item)

    tracking.__name__ = judge.__name__
    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, tracking, items)
    assert exc.value.code == 2 and judged == []
    assert "judge protocol" in capsys.readouterr().out
    assert json.loads(partial.read_text(encoding="utf-8"))["items"] == [old_row]   # left untouched

    res = json.loads(_run_main(tmp_path, monkeypatch, tracking, items, "--fresh").read_text(encoding="utf-8"))
    assert judged == ["p0", "p1"] and res["judge_protocol"] == deepeval_runner.JUDGE_PROTOCOL
    assert res["items"][0]["faithfulness"] == 1.0         # re-judged, not the old 0.0


# --- Review follow-ups (2026-12-21): no fabricated pass from a short, empty or lenient answer -------
# deepeval scores only the verdicts it gets and scores none as 1.0, and its TypeError fallback sends
# raw text through a lenient parser that drops unknown verdicts. Each case must be a judge error.

@pytest.mark.parametrize("answers", [
    [TRUTHS, CLAIMS, json.dumps({"verdicts": [{"verdict": "yes"}]})],          # contradicted claim left out
    [TRUTHS, CLAIMS, json.dumps({"verdicts": []})],                            # no verdicts at all
    [TRUTHS, json.dumps({"claims": []})],                                      # no claims from a real explanation
], ids=["short-verdicts", "empty-verdicts", "no-claims"])
def test_a_judge_that_skips_claims_is_a_judge_error_not_a_pass(monkeypatch, answers):
    judge, sent = _scripted_groq_judge(monkeypatch, answers + [REASON])
    res = score_guardrail([{**_clean_item(), "is_hallucinated": True}], judge=judge)
    row = res["items"][0]
    assert row["judge_error"].startswith("JudgeOutputError")
    assert row["faithfulness"] is None and row["flagged"] is True and res["status"] == "INVALID"
    assert res["detected_poisoned"] == 1


def test_a_hallucination_answer_with_the_wrong_number_of_verdicts_is_a_judge_error(monkeypatch):
    judge, _ = _scripted_groq_judge(monkeypatch, [
        TRUTHS, CLAIMS, YES_VERDICTS_NO_REASON, REASON,
        json.dumps({"verdicts": [{"verdict": "yes", "reason": "r"}, {"verdict": "yes", "reason": "r"}]}),
    ])
    row = score_guardrail([_clean_item()], judge=judge)["items"][0]   # one snippet, two verdicts
    assert "2 verdict(s) for 1 source snippet(s)" in row["judge_error"]


def test_a_type_error_is_a_judge_error_and_never_falls_back_to_deepevals_lenient_parser(monkeypatch):
    # deepeval's generate_with_schema would catch the TypeError and ask again without a schema; the
    # "maybe" verdict would then be dropped and the item scored 1.0.
    lenient_bait = json.dumps({"verdicts": [{"verdict": "maybe"}, {"verdict": "yes"}]})
    broken = SimpleNamespace(choices=None, usage=_FakeUsage())                 # choices[0] -> TypeError
    judge, sent = _scripted_groq_judge(monkeypatch, [TRUTHS, CLAIMS, broken, lenient_bait, REASON])
    row = score_guardrail([_clean_item()], judge=judge)["items"][0]
    assert row["judge_error"].startswith("TypeError") and row["flagged"] is True
    assert len(sent) == 3                                # no schema-less second call


def test_a_capitalised_verdict_is_read_not_rejected():
    pytest.importorskip("deepeval")
    from deepeval.metrics.faithfulness.schema import Verdicts

    out = deepeval_runner.validate_judge_output('{"verdicts": [{"verdict": " Yes"}, {"verdict": "NO"}]}', Verdicts)
    assert [v.verdict for v in out.verdicts] == ["yes", "no"]


def test_a_429_on_the_retry_call_is_a_quota_stop_not_a_judge_error(tmp_path, monkeypatch):
    import httpx
    import litellm

    req = httpx.Request("POST", "https://api.groq.com")
    judge, sent = _scripted_groq_judge(monkeypatch, [TRUTHS, CLAIMS, REASONING_PROSE])
    scripted = litellm.completion

    def completion(**params):
        if len(sent) == 3:                               # the retry after the prose answer
            sent.append(params)
            raise litellm.RateLimitError("daily limit", llm_provider="groq", model="openai/gpt-oss-120b",
                                         response=httpx.Response(429, headers={"retry-after": "3600"}, request=req))
        return scripted(**params)

    monkeypatch.setattr(litellm, "completion", completion)
    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, judge, [_clean_item()])
    assert exc.value.code == deepeval_runner.EXIT_RESUMABLE
    assert json.loads((tmp_path / "res.partial.json").read_text(encoding="utf-8"))["items"] == []


@pytest.mark.parametrize("score,expected", [(1.0, 0.0), (0.25, 0.75), (0.0, 1.0), (None, None),
                                            (float("nan"), None), ("0.5", None)])
def test_contradiction_rate_reverses_deepevals_score_and_never_invents_one(score, expected):
    assert deepeval_runner._contradiction_rate(score) == expected


def test_an_item_is_not_started_without_room_for_one_no_json_retry(tmp_path, monkeypatch):
    from eval.judge_pacing import JudgeLimits, RateLimiter

    judged = []

    def judge(item):
        judged.append(item["id"])
        return {"faithfulness": 1.0}

    judge.limiter = RateLimiter(JudgeLimits(rpm=100, rpd=10, tpm=10_000, tpd=100_000))
    judge.limiter.day_requests = 5                    # room for the 5 calls, not for a retry as well
    with pytest.raises(SystemExit) as exc:
        _run_main(tmp_path, monkeypatch, judge, _items(1))
    assert exc.value.code == deepeval_runner.EXIT_RESUMABLE and judged == []
