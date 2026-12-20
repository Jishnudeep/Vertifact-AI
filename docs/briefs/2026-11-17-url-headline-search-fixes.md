# Fix list: headline lookup (review round 1)

Same branch and the same rules as `2026-11-17-url-headline-search.md`: no weakened or skipped tests, no live calls, no new dependencies, no commit. Fix every item below, then report again with the pasted summary lines from all three suites.

## Blocking

1. **`find_headline` raises when the grounded answer text is empty.**
   - **Bug:** `gs.answer_text` is an undeclared attribute that is only set when the text is non-empty, so otherwise you get an `AttributeError`. This breaks the never-raises rule, and through the route it turns into a 500.
   - **Required:** sources plus empty answer text returns `None`.
   - **Test:** add one with `text=""` (not whitespace).
2. **Remove the guessing in `grounded_search` and its monkey-patched attribute.**
   - **Remove:**
     - the guessing about what `run_grounded_agent` returns (`isinstance` tuple / `hasattr` / else);
     - `object.__setattr__` on the frozen `GroundedSearch`.
   - **Replace with typed code:** for example, a separate typed helper (such as `run_grounded_agent_with_text(...) -> tuple[Optional[GroundingMetadata], str]`) used only for the headline kind, or an explicit typed return.
   - **Keep `grounded_search()`'s public output and the factcheck/coverage paths unchanged.**
   - **Update the stale docstring:** the `run_grounded_agent` docstring and return type say the answer text never leaves the function, so fix them and add a note on the D4 exception.
   - **Skip non-answer text parts:** when collecting text, ignore `part.thought` parts and `event.partial` events.
3. **Remove the fallback to the source title.** The headline is the grounded answer text only (brief §2). If there is no answer text, return `None`.
4. **The frontend prefill is done twice.**
   - Remove the `useEffect` in `ClaimInput.jsx`.
   - HomePage owns `claimText`. Set it where the error arrives (for example, in the submit handler or the hook callback) rather than in a set-state-in-effect.
   - `npm run lint` must show no new warnings compared with `main`.

## Also fix

5. **Use the user's link for the lookup.** Call `find_headline(clean_url)` with the link the user submitted, not `scraped.final_url`. The domain shown must match the link they pasted.
6. **Add a timeout.**
   - Wrap the lookup in `asyncio.wait_for(..., settings.agent_timeout_s)`.
   - A timeout returns `None` and then gives the normal 400.
   - Add a test.
7. **Test the rejection rules separately.**
   - "Is a URL" and "equals the domain" are currently only tested with single-word inputs, so the 3-word rule rejects them first.
   - Use inputs that pass the other rules, so each rule is the only reason for the rejection.
   - Remove any branch that can't be reached.
8. **Route tests:**
   - assert that the 409 path writes nothing to the DB and runs no agent;
   - add trigger tests for `unreadable`, `timeout` and `no_headline`, each with a found headline (409) and with `None` (the old 400).
9. **Log level:** an exhausted budget on the headline path is logged at INFO/WARNING, not ERROR. Don't change the logging for the other kinds.
