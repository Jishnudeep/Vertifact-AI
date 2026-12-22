# Brief: headline lookup for blocked article links

**Branch:** `feat/url-headline-search`, cut from `feat/frontend-url-image-input`.
**Read first:** `CLAUDE.md`; TDD §4.6 (scraper), §8.2 (search grounding), §11 (security); `backend/app/services/grounded_search.py` (rule D4).

## Goal

Today, when a user submits an article link that the site blocks (AP, Reuters, …) or that can't be read, they get a 400 asking them to paste the headline.

The new behaviour:
1. Look the article up with **one** grounded search.
2. If a cited source is on the **same domain** as the link, offer the headline it found back to the user **for confirmation**.
3. Never verify that headline automatically. The user confirms it by pressing Verify, which sends it as an ordinary text claim.
4. If the lookup fails, the current 400 stays exactly as it is.

## Contract (exact names: independent acceptance tests import these)

### 1. Scraper failure kinds (`backend/app/agents/scraper_agent.py`)
`ScrapeResult` gains a field `failure_kind: Optional[str] = None`.

On failure it is one of these:

| Value | When |
|---|---|
| `"unsafe"` | `UnsafeURLError` |
| `"timeout"` | the fetch timed out |
| `"unreadable"` | any other fetch error, or a non-HTML / unusable page |
| `"blocked"` | a blocked status with no usable `og:title` |
| `"no_headline"` | readable, but no headline found |

On success it is `None`. The existing `error` messages do not change.

### 2. Lookup function (new file `backend/app/services/headline_search.py`)

```python
@dataclass(frozen=True)
class HeadlineLookup:
    headline: str
    domain: str

async def find_headline(url: str) -> Optional[HeadlineLookup]
```

- **Exactly one search.** It makes at most one grounded search through the existing grounded-search agent path. That charges the search budget once, and the LLM budget the usual way. It is a new `SearchKind` (for example `"headline"`) with its own instruction, which treats the URL as data.
- **Same-domain rule.** It returns a result only when a cited source's normalized domain (`extract_domain`) equals the normalized domain of `url`. `www.` is ignored, and nothing else is: `apnews.com` ≠ `news.apnews.com.evil.io`, and a subdomain ≠ its parent unless `extract_domain` already maps them to the same value.
- **The headline is the grounded answer text,** cleaned like this:
  1. `sanitize_text`, then `neutralize_for_prompt`;
  2. whitespace collapsed to single spaces;
  3. surrounding quotes stripped.

  Reject it (return `None`) if it then:
  - is empty;
  - has fewer than 3 words;
  - is longer than 300 characters;
  - is itself a URL;
  - equals the domain.
- **Never raises.** Any failure returns `None` and logs at INFO/WARNING without the URL's query string. That covers an exhausted budget, a missing key, an API error, no sources, a different domain, and a rejected headline.
- **The D4 exception stays inside this module.** `grounded_search()`'s public output must not change. The answer text is read only for this kind. Add a comment there that names this exception.

### 3. Route (`POST /api/verify`, `input_type: "url"`)

- **When the lookup runs.** Only when the scrape fails with `failure_kind` in `{"blocked", "unreadable", "timeout", "no_headline"}`.
  - `"unsafe"` never triggers a lookup: private or internal URLs must not be sent to a search engine.
  - A successful scrape behaves exactly as today.
- **Lookup found a headline:** respond **HTTP 409** with this body:

  ```json
  {"error": "Confirm headline", "code": "confirm_headline",
   "detail": "We found this headline for <domain> via search. Check it matches the article, then verify.",
   "suggested_claim": "<headline>", "source_domain": "<domain>"}
  ```

  No verification agent runs, nothing is written to the DB, and no score is returned.
- **Lookup returned `None`:** respond with the **same 400 and the same `detail`** as today.
- **Docs:** the OpenAPI responses for the route list the 409.
- **Rate limit:** unchanged (10/min). The lookup happens inside the same request.

### 4. Frontend
- **`ApiError`** also carries `suggestedClaim` and `sourceDomain`, read from the body fields of the same name.
- **On `code === "confirm_headline"`:**
  1. Put `suggestedClaim` in the input box. It is rendered as text, never as HTML.
  2. Show `detail` as a neutral notice, not as an error, and with no "Try again" button.
  3. **Do not submit automatically.**
  4. When the user presses Verify, the claim is sent as `input_type: "text"`, because it no longer looks like a URL.
- **All other errors** behave exactly as today.

## Rules: breaking any of these means not done

- **Existing tests:** do not delete, skip, `xfail`, weaken or loosen any existing test or assertion. The only allowed edits are where this contract changes behaviour (the `ScrapeResult` construction and the URL-failure route tests), and each one must be listed in your report with a reason.
- **No shortcuts:**
  - no `pragma: no cover`;
  - no `--deselect`;
  - no new pytest markers that hide tests;
  - no editing `conftest.py` to stop tests running.
- **Tests make no network or live API calls.** Mock at the boundary: `run_grounded_agent` or the Gemini client, and the HTTP transport. **Never mock `find_headline` inside its own tests,** and never mock the route's decision logic inside the route tests.
- **No new dependencies.** No changes to `pyproject.toml`, `uv.lock` or `package.json`.
- **Off limits:**
  - scoring, the agents' `finalize()`, the bias lookup;
  - the other `SearchKind`s' behaviour;
  - the SSRF guard in `url_safety.py` and `page_fetch.py`.
- **No hardcoded test data in production code.** No hardcoded domains, headlines or special cases for test inputs.
- **Commits:** do not commit, push or open a PR. Leave everything uncommitted for review.

## Tests you must add (yours, beside the independent ones)

1. **Same-domain match:** returns the headline.
2. **Domain mismatch:** returns `None`, including a look-alike domain.
3. **Each headline rejection rule** returns `None`.
4. **Budget exhausted:** returns `None` and charges nothing further.
5. **API error:** returns `None`.
6. **`unsafe` scrape:** the route makes no lookup call at all. Assert the search layer was never awaited.
7. **Blocked plus a found headline:** 409 with the exact body shape, no agent run and no DB write.
8. **Blocked plus no headline:** the same 400 and `detail` as before.
9. **Successful scrape:** no lookup at all.
10. **Frontend, `confirm_headline`:**
    - the input is prefilled and nothing is auto-submitted;
    - the notice is shown with no Try again button;
    - the next submit sends `input_type` `text`.

## Done means all of the following, each shown with evidence in your report

1. The contract above is implemented with the exact names given.
2. `cd backend && uv run pytest`: all pass, and the passed count is **at least 468 plus your new tests**. Paste the final summary line.
3. `uv run pytest eval/tests` from the repo root: all pass. Paste the summary line.
4. `cd frontend && npx vitest run && npm run lint && npm run build`: all pass. Paste the summary lines.
5. **Docs updated in the same change** (CLAUDE.md §1):
   - TDD §3.1 (the 409 response);
   - TDD §4.6 (the lookup fallback);
   - TDD §8.2 / `grounded_search.py` (the D4 exception, stated narrowly).
6. **Your report lists:**
   - every file changed;
   - every existing test you edited and why;
   - anything in this brief you could not do.
7. **Then Claude:**
   - runs the independent acceptance tests, which you have not seen;
   - runs the `code-reviewer` gate;
   - does one live check against a blocked site.

   The work is done only when all three pass. Passing your own tests is **not** the bar.
