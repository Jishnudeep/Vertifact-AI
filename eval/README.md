# VeriFact AI — evaluation

Harness, metrics and guardrails that measure the pipeline. Design: [`../docs/superpowers/specs/2026-10-16-evals-design.md`](../docs/superpowers/specs/2026-10-16-evals-design.md). Plan and task status: [`../docs/superpowers/plans/2026-10-16-evals.md`](../docs/superpowers/plans/2026-10-16-evals.md).

**Status:** the tooling is built and unit-tested. The faithfulness guardrail (gate D6) passes: 13 of 15 planted errors caught, 0 of 15 clean items flagged. No valid baseline run exists yet, so no baseline accuracy, latency or cache figures are published. [`RESULTS.md`](RESULTS.md) lists every run so far and says which numbers can be used. The record run waits on free-tier quota.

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
| `calibrate_nli.py` | Calibrates NLI thresholds and the relevance floor on `stance_pairs.json` (single sentences), `stance_articles.json` (whole articles) and `equivalence_pairs.json` |

Stance calibration, 2026-12-27 (150 rows, real local models):

| | Correct | False refutes | False supports |
|---|---|---|---|
| Page-length premise (before) | 63 | 10 | 1 |
| Sentence premises, relevance floor, support confirmed in the text | 82 | 5 | 2 |
| The same, with compound claims split into parts (current) | 83 | 5 | 2 |

The relevance floor was chosen on most of the first 109 rows (55 correct before, 75 now), so read the numbers as a regression baseline, not
as an unbiased estimate. The last 41 rows (`repeats_claim`) are pages that repeat a claim to debunk, report or attribute it. They are hard on
purpose: 8 correct before and now, the rest almost all neutral. Without the context check, 11 debunking pages in the set
read as `supports`; the check costs 10 genuine supports, which become neutral.

Long claims are measured apart (`stance_long_claims.json`), as refutes found / false refutes / false supports. The splitting rules and
the 0.1 lower floor for parts were chosen on the tuning claims, on joined pairs of the claims above and on 19 recorded pages (one of
them, Wikipedia's "Spherical Earth", needs that floor). The held-out claims were written first and scored after the rules were fixed. Review then made the
splitter stricter, partly because of one held-out claim; no number in this table changed:

| | Tuning (27 claims) | Held out (52 claims, new articles) |
|---|---|---|
| Page-length premise | 7 of 13 / 1 / 0 | 9 of 20 / 0 / 0 |
| Sentence premises, whole claim only | 6 of 13 / 2 / 0 | 11 of 20 / 4 / 0 |
| With parts (current) | 9 of 13 / 0 / 0 | 13 of 20 / 1 / 0 |

Known limitations:
- True long claims are almost never supported (2 of 16 held out): one sentence rarely states all of a compound claim, and support for a
  part does not count. Claims the splitter leaves whole ("X cures and prevents Y") still lose short rebuttals to the relevance floor.
  The lower floor for parts also lets in sentences about something related but different: "Ivermectin does not prevent infection with COVID-19"
  refutes a claim that it prevents worm reinfection in cattle.
  True compound claims can so be refuted by pages about a related event. This got worse with parts: on 12 claims built to
  provoke it (not in the repo), false refutes rose from 2 to 4.
- A page that states a false claim flatly as fact can still read as `supports`. The model may ignore a rebuttal it is shown
  ("The minister owns three yachts. Our verdict: false."), or the rebuttal may lie outside the two sentences that follow the
  claim. On 35 unseen adversarial debunking pages this happened 8 times, and 5 times with the page-length premise. That
  premise also got the short "5G towers" page right (`refutes`), which now reads as `supports`. None of 54 recorded real
  page and claim pairs did this.
- Refutations get no context check. A page that quotes and rejects a denial can refute a true claim: 7 of 10 unseen
  adversarial pages, 5 with the page-length premise ("Smoking causes cancer" is a new miss). Two such reputable sources
  cap a true claim at 0.33.

The stance guards in `test_calibrate_nli.py` and `test_stance.py` are marked `live` (local models, no API calls) and do not
run by default. Run them after any change to the stance, NLI or embedding code.

`stance_articles.json` is written for this repo: rows with `modelled_on` use a real headline over reworded body text.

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

Recorded evidence lives in `eval/results/evidence_cache/` and reports in `eval/results/*.json`. Both are gitignored, except the recorded D6 result `deepeval_guardrail.json`: a published baseline is a deliberate, reviewed deliverable made with live keys.

Prompt changes change the replay key, so existing LLM recordings must be re-recorded after editing an agent instruction.

## The DeepEval judge

The faithfulness guardrail and leaf groundedness use an LLM judge: `groq/openai/gpt-oss-120b` on Groq's free tier, with `reasoning_effort=low`.

- **Why not Gemini.** The pipeline under test runs on Gemini's free tier, and each judged item makes about 5 judge calls (FaithfulnessMetric about 4, HallucinationMetric 1). A Gemini judge would spend the pipeline's quota and grade its own model's output. `get_judge_model()` refuses any Gemini model and any model outside the allowlist in `judge_pacing.py`.
- **Why this model.** It is a different model family from the pipeline. Judge choice affects scores, so every result file records `judge_model`, `pipeline_model` and `self_judging`.
- **How answers are read.** The judge gets plain prompts, with no `response_format`. Sending DeepEval's schema made LiteLLM send it as a strict JSON schema (`strict: true`, every field required), and Groq then returned HTTP 400 for every "yes" faithfulness verdict, because DeepEval's prompt asks for a `reason` only on "no" or "borderline". On the first live day, 21 of the 28 items attempted failed with a 400, 17 of them over a missing `reason`. Now the runner parses each answer with DeepEval's JSON trimming and validates it against DeepEval's own schema, where `reason` is optional for a faithfulness verdict. The verdict vocabulary and required fields are still enforced; only a verdict word's case is normalised (`Yes` → `yes`). The hallucination prompt asks for a `reason` on every verdict, and DeepEval's schema requires it, so a missing one there is a judge error. The runner also checks that the judge gave exactly one verdict per claim and per source snippet, and that it found at least one claim in the explanation. DeepEval scores only the verdicts it gets, and an empty list as a pass, so a short or empty answer would otherwise come out faithful. DeepEval's fallback that re-asks without a schema after a `TypeError` is disabled for the same reason. JSON that breaks any of this is a judge error (the item is flagged and the run is `INVALID`). An answer with no JSON at all (empty, or reasoning prose only) is asked once more through the same pacing, then becomes a judge error. These answers were rare on day 1 (4 in about 98 calls), and re-judging a failed item costs all of its calls, so one retry should pay for itself. That is not measured yet: a retry is logged but not counted in the result file. The error records the answer's `finish_reason` and token counts. No output cap is sent, so a `length` finish would point at reasoning using up the output budget.
- **What is recorded.** `faithfulness` decides the flag (below 0.8, or missing, is flagged). `hallucination` is reported only: the share of source snippets the explanation contradicts (0 none, 1 all). DeepEval 4.x `HallucinationMetric.score` runs the other way (1 = pass), so the runner records `1 - score`.
- **Limits.** Groq's published base limits for this model are 10 requests/min, 100 requests/day, 8K tokens/min and 200K tokens/day ([rate limits](https://console.groq.com/docs/rate-limits), read 2026-12-20). They change, and an organization can have different ones: check your [limits page](https://console.groq.com/settings/limits). At about 5 calls per item, 100 requests/day is about 20 items a day; the token limits can bind first.
- **Pacing.** Every judge call waits for room under the per-minute request and token limits. A 429 is retried after Groq's `retry-after` plus jitter, and the rejected call is not counted against the daily total. A long wait (a daily limit), running out of retries, or this run's own daily count stops the run with exit code 3. When Groq caused the stop, the message quotes Groq's reply, which names the limit that was hit (account ids are masked). An item is not started unless this run's own count leaves room for its 5 calls plus one no-JSON retry. Two retries in one item, or a daily 429 from Groq (say, a second run on the same day), can still stop it mid-item. That item's calls so far are lost, and it is judged again on resume.
- **Resume.** Results so far are kept in `<output>.partial.json` (written atomically), and running the same command again resumes from there. The partial records everything a score depends on: mode, judge, input hash, faithfulness threshold, reasoning effort, deepeval version and `judge_protocol` (how the judge is asked and its answer read; currently `local-json-validate-v1`). A partial from before `judge_protocol` existed, such as the day-1 run's, is therefore refused, and the next run needs `--fresh`. A partial that differs in any of them, or cannot be read, is refused with exit code 2; `--fresh` deletes it and starts over. Reused rows are re-flagged by the current rule rather than trusted. A run that finishes with judge errors (status `INVALID`, exit code 1) keeps its partial, so the next run judges only the items that errored. The final file reports `resumed_sessions` and `judge_errors_retried`, so a resumed run never hides an error it retried, and carries the same header fields, so the D6 check can tell a result from an edited dataset.
- **How long.** The 30-item guardrail set is about 150 calls, two or more days on the free tier. `--live` is refused without the flag, and the refusal prints the call and day estimate. Gate D6 is checked on the recorded `eval/results/deepeval_guardrail.json` with `pytest eval/tests/test_deepeval_guardrail.py --run-live-api`.

```bash
# needs EVAL_JUDGE_MODEL=groq/openai/gpt-oss-120b and GROQ_API_KEY in the env
uv run --project backend --group eval python eval/deepeval_runner.py --mode guardrail --live
uv run --project backend --group eval python eval/deepeval_runner.py --mode leaf --live
```
