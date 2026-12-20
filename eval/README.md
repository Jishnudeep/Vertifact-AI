# VeriFact AI — evaluation

Harness, metrics and guardrails that measure the pipeline. Design: [`../docs/superpowers/specs/2026-10-16-evals-design.md`](../docs/superpowers/specs/2026-10-16-evals-design.md). Plan and task status: [`../docs/superpowers/plans/2026-10-16-evals.md`](../docs/superpowers/plans/2026-10-16-evals.md).

**Status:** the tooling is built and unit-tested. No valid baseline run exists yet, so no accuracy, latency or cache figures are published. The record run waits on free-tier quota.

All commands run from the repo root.

## What is here

| Path | Purpose |
|---|---|
| `datasets/curated_claims_seed.json` | 64 curated claims (50 verifiable) with label provenance; labels frozen under git tag `plan9-labels-frozen`. Only the nine reworded 0.5 claims were reviewed one by one. |
| `run_eval.py` | Runs `verify_claim` over the dataset, computes MAE, bucketed accuracy, calibration, bias leakage and a run-validity verdict |
| `replay.py` | Records every search, fetch, fact-check and LLM call to disk, then replays them for free and reproducible runs |
| `metrics/` | MAE, bucketed accuracy, calibration, retrieval recall, bias leakage, segments |
| `trace_eval.py`, `adk_eval/` | Audit of `verify_claim` responses (all nodes ran, degradation flagged, bias labels from AllSides, no verdict on adversarial claims), exportable to `agents-cli eval grade` |
| `deepeval_runner.py` | DeepEval faithfulness guardrail on seeded faithful/poisoned explanations, plus groundedness of real leaf outputs |
| `latency_bench.py` | Live p50/p95 per agent, LLM turn and tool call. Refuses to run without `--live`. |
| `cache_bench.py` | Cache hit latency and counted external-call savings. Needs `--confirm-db`. |
| `publish_scorecard.py` | Writes the README scorecard from valid runs only; refuses an invalid one |
| `calibrate_nli.py` | Calibrates NLI thresholds on stance and equivalence pairs |

## Run statuses

`run_eval.py` ends every run with one of three statuses:

- `OK`: the numbers can be read.
- `INVALID_RUN`: the environment failed (empty replay cache, broken search, no sources). The numbers measure the environment, not the scorer. Never publish.
- `GUARDRAIL_FAIL`: the measurement worked and a zero-tolerance rule broke (for example bias leakage).

## Commands

```bash
# Offline test suite
uv run --project backend pytest eval/tests

# Reproducible run from recorded evidence (free)
uv run --project backend python -m eval.run_eval --replay replay

# SPENDS QUOTA (a cold claim costs about 8 Gemini requests; free tier is 15 RPM, about 500/day)
uv run --project backend python -m eval.run_eval --replay record --claim-delay 6
uv run --project backend python eval/latency_bench.py --live --n 4 --delay 6
```

Recorded evidence lives in `eval/results/evidence_cache/` and reports in `eval/results/*.json`. Both are gitignored: a published baseline is a deliberate, reviewed deliverable made with live keys.

Prompt changes change the replay key, so existing LLM recordings must be re-recorded after editing an agent instruction.

## The DeepEval judge

The faithfulness guardrail and leaf groundedness use an LLM judge: `groq/openai/gpt-oss-120b` on Groq's free tier, with `reasoning_effort=low`.

- **Why not Gemini.** The pipeline under test runs on Gemini's free tier, and each judged item makes about 5 judge calls (FaithfulnessMetric about 4, HallucinationMetric 1). A Gemini judge would spend the pipeline's quota and grade its own model's output. `get_judge_model()` refuses any Gemini model and any model outside the allowlist in `judge_pacing.py`.
- **Why this model.** It is a different model family from the pipeline, and LiteLLM supports a JSON response schema for it, which DeepEval's metrics need. Judge choice affects scores, so every result file records `judge_model`, `pipeline_model` and `self_judging`.
- **Limits.** Groq's published base limits for this model are 10 requests/min, 100 requests/day, 8K tokens/min and 200K tokens/day ([rate limits](https://console.groq.com/docs/rate-limits), read 2026-12-20). They change, and an organization can have different ones: check your [limits page](https://console.groq.com/settings/limits). At about 5 calls per item, 100 requests/day is about 20 items a day; the token limits can bind first.
- **Pacing.** Every judge call waits for room under the per-minute request and token limits. A 429 is retried after Groq's `retry-after` plus jitter, and the rejected call is not counted against the daily total. A long wait (a daily limit), running out of retries, or this run's own daily count stops the run with exit code 3. An item is not started unless this run's own count leaves room for all of its calls, so that count never stops an item half-way. A daily 429 from Groq (say, a second run on the same day) can still stop one mid-item, losing that item's calls so far.
- **Resume.** Results so far are kept in `<output>.partial.json` (written atomically), and running the same command again resumes from there. The partial records everything a score depends on: mode, judge, input hash, faithfulness threshold, reasoning effort and deepeval version. A partial that differs in any of them, or cannot be read, is refused with exit code 2; `--fresh` deletes it and starts over. Reused rows are re-flagged by the current rule rather than trusted. A run that finishes with judge errors (status `INVALID`, exit code 1) keeps its partial, so the next run judges only the items that errored. The final file reports `resumed_sessions` and `judge_errors_retried`, so a resumed run never hides an error it retried, and carries the same header fields, so the D6 check can tell a result from an edited dataset.
- **How long.** The 30-item guardrail set is about 150 calls, two or more days on the free tier. `--live` is refused without the flag, and the refusal prints the call and day estimate. Gate D6 is checked on the recorded `eval/results/deepeval_guardrail.json` with `pytest eval/tests/test_deepeval_guardrail.py --run-live-api`.

```bash
# needs EVAL_JUDGE_MODEL=groq/openai/gpt-oss-120b and GROQ_API_KEY in the env
uv run --project backend --group eval python eval/deepeval_runner.py --mode guardrail --live
uv run --project backend --group eval python eval/deepeval_runner.py --mode leaf --live
```
