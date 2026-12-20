# Fix list: headline-search tests reach live Gemini

Branch: whichever branch is checked out (do not switch branches). Same rules as `2026-11-17-url-headline-search.md`.

## The bug

`test_input_routes.py::test_url_blocked_with_headline_found_returns_409` fails (400 instead of 409) and makes a **real Gemini call**. Two causes:

1. **The route tests patch the wrong function.** A blocked/unreadable/timeout/no-headline URL goes `routes.verify` → `headline_search.find_headline` → `grounded_search.grounded_search_with_text` → `_execute_grounded_search(..., with_text=True)` → **`run_grounded_agent_with_text`**. The tests patch `app.services.grounded_search.run_grounded_agent`, which this path never calls. So:
   - the 409 test gets no mocked answer and calls the real agent;
   - the "no headline found → 400" test passes only because the real call fails (invalid key → `None`), and would spend quota with a valid key;
   - `search.assert_not_awaited()` in the unsafe-scrape and successful-scrape tests is vacuous: it watches a function that is never called.
2. **The conftest guard misses the new function.** `tests/conftest.py::_no_live_grounded_search` blocks `run_grounded_agent` in `adk_helpers` and `grounded_search`, but not `run_grounded_agent_with_text`, which the headline work added. That is how the live call got through.

## Required

1. **Guard:** extend `_no_live_grounded_search` in `backend/tests/conftest.py` so it also blocks `run_grounded_agent_with_text`, in both `app.utils.adk_helpers` and `app.services.grounded_search`, using the same `_blocked` stub (records the call, `pytest.fail`, fails at teardown). Update its docstring to name both functions. A test that patches either function itself still wins, as today.
2. **Route tests** in `backend/tests/test_input_routes.py`: every test on the URL path that patches `app.services.grounded_search.run_grounded_agent` must patch `app.services.grounded_search.run_grounded_agent_with_text` instead (keep the same return values: `(GroundingMetadata, text)` for a found headline, `None`-equivalent for none).
   - `run_grounded_agent_with_text` returns `tuple[Optional[GroundingMetadata], str]`, never a bare `None`. For "no headline found", return `(None, "")`.
   - The 409 test and the 400 "no headline found" test must also assert the search mock **was awaited once**, so they cannot pass without reaching it.
   - Keep the `assert_not_awaited()` checks in the unsafe-scrape and successful-scrape tests, now on the right function.
3. **Check for the same mistake elsewhere:** grep `backend/tests/` for patches of `run_grounded_agent` on a path that calls `run_grounded_agent_with_text` (the headline kind) and fix them the same way. Do not change tests for the factcheck/coverage kinds, which really do call `run_grounded_agent`.

## Hard rules

- Edit only `backend/tests/conftest.py` and `backend/tests/` test files. **No change to `backend/app/`**: the app code is correct; the bug is in the tests.
- Do not weaken, skip, delete or `xfail` any test, and do not loosen any assertion.
- No live API calls of any kind. Do not run anything with `--run-live-api`, `live_search` or a real key.
- No new dependencies. No commit, no push, no branch switch.
- Do not touch `eval/`, `frontend/` or `docs/`.

## Done

From `backend/`:

1. `uv run pytest tests/test_input_routes.py tests/test_headline_search.py tests/test_grounded_search.py -q` passes.
2. `uv run pytest -q` passes in full (paste the summary line).
3. Report: the files you changed, one line per change, and both summary lines pasted verbatim.
