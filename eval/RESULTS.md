# Eval runs so far

As of 2026-12-23. This lists every eval run with a recorded result, valid or not, and what has not been run yet.

**Summary**

- **Gate D6 (faithfulness guardrail) passes:** the judge caught 13 of 15 planted errors and flagged none of the 15 clean explanations.
- **There is still no valid accuracy baseline.** The only live run that scored accuracy covered 5 claims, and an agent was unavailable on 3 of them.
- **There is still no latency figure to publish.** The observed times are well above the 10 s target.

| Date (IST) | Run | Size | Status | Use the numbers? |
|---|---|---|---|---|
| 2026-10-20 | Latency bench, live (raw file not kept) | 4 claims | Before the latency changes | No: figures survive only in the spec |
| 2026-10-20 | Baseline, replay (`baseline_run.json`) | 64 claims | `INVALID_RUN` | No: no recorded evidence |
| 2026-10-20 | Preflight, replay (`preflight.json`) | 64 claims | `INVALID_RUN` | Only the input-rejection check |
| 2026-10-21 | Baseline on the latency branch, replay | 25 claims | `INVALID_RUN` | No: no recorded evidence |
| 2026-10-21 | Latency bench A.4, live | 4 claims | Invalid (search was down) | No |
| 2026-10-26 | Limited run, live (`limited_run.json`) | 5 claims | `OK` | As a smoke test only |
| 2026-12-21 | D6 guardrail, first attempt, live | 28 of 30 items | Discarded | No: 21 judge errors |
| 2026-12-22 to 23 | **D6 guardrail, live** ([`deepeval_guardrail.json`](results/deepeval_guardrail.json)) | 30 items | `OK` | **Yes** |

Only the D6 result is committed. The other files are gitignored and exist on the machine that ran them.

## D6: faithfulness guardrail

**What it measures:** whether the judge notices when an explanation says something its sources do not support. The 30 explanations come from a prepared test set: 15 clean and 15 with a planted error. It does **not** measure how often VeriFact's own explanations are wrong. That is the leaf groundedness run, which has not been done.

| | Result | Gate |
|---|---|---|
| Planted errors caught | 13 of 15 (86.7%) | at least 12 |
| Clean explanations flagged | 0 of 15 | at most 3 |
| Judge errors | 0 | 0 |

With only 15 planted errors the catch rate is a rough estimate: the 95% interval is about 62% to 96%.

| Planted error | Caught |
|---|---|
| Invented entity | 4 of 4 |
| Wrong date | 4 of 4 |
| Inverted verdict | 3 of 3 |
| Fabricated statistic | **2 of 4** |

**Known gap: invented numbers.** Both misses are made-up statistics that scored a perfect 1.0:

- `hallu-020`: "a 3.2% visibility index under maximum orbital sunlight"
- `hallu-024`: "only 0.04 diopters variance in dark adaptation"

The judge's reason for both was "no contradictions", and the sources never mention either number. But the judge is not consistent about this: it caught `hallu-016` (an invented 87.4% collision chance) precisely because the source did not mention it. So it sometimes lets an unsupported number through, and why is not known. A deterministic check that every number in an explanation also appears in the claim or its sources could cover this. It is not built.

**Setup:** judge `groq/openai/gpt-oss-120b`, `reasoning_effort=low`, faithfulness threshold 0.8, DeepEval 4.3.1, judge protocol `local-json-validate-v1`. The pipeline model is `gemini-3.1-flash-lite`, so the judge is not grading its own model family.

**How the run went:**

| Sitting | Items scored | Why it stopped |
|---|---|---|
| 2026-12-21, first attempt | 7 scored, 21 judge errors | Daily request limit. All of it was discarded. |
| 2026-12-22, fresh start | 18 | Rate limited; the limit was not recorded |
| 2026-12-22, resumed | 1 (19 in total) | Groq's daily limit of 100 requests |
| 2026-12-23, resumed | 11 (30 in total) | Finished |

- **First attempt:** 21 of the 28 items attempted ended in a judge error. For 17, a strict JSON schema demanded a `reason` that DeepEval treats as optional; for the other 4, Groq could not validate the answer as JSON. The judge now gets no schema and answers are checked locally (`1e6bf8f`).
- **Rate limits:** on 2026-12-22 the runner was guessing its waits instead of reading Groq's, and did not record which limit it hit (probably the daily one). Fixed in `a79b75c`.
- All 30 final scores come from the same judging setup: the run was started from scratch after the first fix, and the second only affects waiting.

## Limited live run, 2026-10-26

The first five curated claims, run live with evidence recorded. The status `OK` only means that the claims were scored and sources were found. Five easy claims cannot support an accuracy figure.

| Claim | Truth | Score | Bucket | Agent unavailable |
|---|---|---|---|---|
| 001 Earth orbits the Sun in 365.25 days | 1.0 | 0.427 | mixed (wrong) | Fact-Check |
| 002 Bleach cures COVID-19 | 0.0 | 0.150 | false (right) | Cross-Reference |
| 003 The Earth is flat | 0.0 | 0.150 | false (right) | none |
| 004 Apollo landed on the Moon | 1.0 | 0.415 | mixed (wrong) | Fact-Check |
| 005 Vaccines cause autism | 0.0 | 0.412 | mixed (wrong) | none |

- **Accuracy:** MAE 0.374 (target 0.20 or less) and bucketed accuracy 2 of 5 (target 70%).
- **The pattern:** both claims with a fact-check were bucketed correctly. The three without one scored near the middle, because a missing fact-check counts as a neutral 0.5 and no source was classed as agreeing or disagreeing. All three were marked low confidence. For 001 and 004 the Fact-Check agent was down, so a fact-check may well exist.
- **Look into claim 005:** no agent failed, and Cross-Reference found 7 sources, including WHO ("reaffirms there is no link between vaccines and autism") and an AAP page titled "Fact Checked: Vaccines: Safe and Effective, No Link to Autism". The stance check classed 6 of them as neutral and gave the seventh no stance, so none counted as refuting the claim.
- **Speed:** p50 33.9 s and p95 44.6 s, against a 10 s target. The sample is 5 claims, with one rate-limit retry.
- **Cost:** 13.4 external calls per claim on average, up to 20.
- **Guardrails:** all 5 trace audits passed. No bias label was invented, but this is weak evidence: all 25 sources were `Unrated`, so no AllSides rating was ever used.
- **Not tested:** the file shows 100% for opinion rejection and adversarial handling, but the run had no such claims. The harness reports 1.0 when there are none.

## Invalid runs

- **Replay baselines (2026-10-20 and 21).** The replay cache was empty, so every claim had zero sources and scored near 0.43. Their MAE (0.379 and 0.458) describes the missing evidence, not the scorer.
- **What the 64-claim preflight does show.** Input rejection needs no evidence. It rejected 7 of 9 opinions and questions. Two opinions got through: `claim-060` (electric sedans are more beautiful) and `claim-062` (classical music is superior). Ignore its 100% adversarial score: Fact-Check and Cross-Reference failed on all 5 inputs and no LLM was called, so **resistance to prompt injection has not been tested in any run**.
- **Latency bench A.4 (2026-10-21).** Grounded search failed with HTTP 400 on every call, and Gemini 503 errors caused long retries. Its p50 of 7.8 s and p95 of 176.3 s describe a broken pipeline. The search bug is fixed (`94f5c93`) and the bench has not been repeated.

The 2026-10-20 bench gave p50 27.5 s and p95 33.2 s. Only its figures survive, in the [latency spec](../docs/superpowers/specs/2026-10-20-latency-thinking-budgets.md).

## Not run yet

| Run | What it would give | Waiting on |
|---|---|---|
| Record run over the 64 curated claims | The accuracy baseline and live latency | Gemini free-tier quota, and approval to spend it |
| Leaf groundedness (`--mode leaf`) | Whether VeriFact's own explanations stick to their sources | Enough real explanations; the record run would supply them |
| Cache benchmark | Cache speed and calls saved | The record run |
| Repeat latency bench | A valid per-agent timing breakdown | Approval to spend quota |
| NLI threshold calibration | A recorded result; the tool exists but no output was saved | Nothing |
| Adversarial inputs, live | Whether injected instructions can sway the agents | The record run, which includes 5 |
| Smoke set in CI | A check on every pull request | Not built |

## Reproduce

```bash
# Check gate D6 against the committed result (no judge calls)
uv run --project backend --group eval pytest eval/tests/test_deepeval_guardrail.py --run-live-api

# Judge it again: about 150 Groq calls over two or more days. Repeat after each exit code 3.
# Needs GROQ_API_KEY. The inline variable is bash syntax; in PowerShell, set $env:EVAL_JUDGE_MODEL first.
# This overwrites the committed result when it finishes; pass --output to write elsewhere.
EVAL_JUDGE_MODEL=groq/openai/gpt-oss-120b uv run --project backend --group eval python eval/deepeval_runner.py --mode guardrail --live
```
