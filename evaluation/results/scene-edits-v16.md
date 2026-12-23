# Gemini scene suggestions · v16

**Ready for a supervised local demonstration.** Use the original scene alongside the proposal. The writer reviews the consequences and saves a revision. The model does not approve its own work.

## What changed

The [hosted editor](../../src/engine/reporting.py) now asks for three different responses to the same decision. One person can take control by setting a condition. Another can admit what the choice costs and give up an advantage. The third ending presents two incompatible choices and leaves the answer for the next scene.

For a complete plot excerpt of up to 2,400 characters, NarrativeIQ requests only the added lines and joins them to the original text on this computer. The app shows the proposed addition separately. This preserves the written decisions, including denials. A continuation can still contradict an earlier fact, introduce a new prop or change a character's motive. Wording edits, fragments and longer excerpts use the full replacement path. The input limit remains 3,000 characters per excerpt.

The [review](../../src/core/editorial_review.py) uses the same continuity checks for a foreground comparison and a saved finding. It compares the added lines for repetition, checks the revised scene against earlier and later evidence and identifies some unsupported roles and objects. A risky suggestion remains available for inspection, with the original text in the editor. A local repair of a full replacement retains Gemini's original wording for comparison.

## Four live requests

The pilot used `gemini-3.5-flash-lite`, prompt `scene-16` and [the same synthetic story in four languages](../../src/scripts/studies/rewrite_cases.py). One character gives another a pass. The recipient hides it to protect the giver. The comparison story involves tearing up a ticket. No library or user manuscript was sent. The owner identified the project as free tier. [Google lists a free tier for the model](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.5-flash-lite). These receipts cannot verify billing.

Each request asked for three options. An option passes the automatic screen when it arrives, needs no revision under the local rules and does not duplicate another direction. The delivery target was **9 of 12** across all requests. Unavailable options stay in the denominator.

| Language | Returned | Initial passes | Local replay passes | Outcome |
| --- | ---: | ---: | ---: | --- |
| English | 3 | 1 | 1 | All three kept the original |
| Hindi | 0 | 0 | 0 | HTTP 503, service unavailable |
| Marathi | 0 | 0 | 0 | HTTP 503, service unavailable |
| Hinglish | 3 | 2 | 2 | All three kept the original |
| **Total** | **6/12** | **3/12** | **3/12** | **Target missed** |

All six delivered options kept both actions. Both scene comparisons provided literal evidence from the excerpts. The two successful requests reported 1,148 input and 768 output tokens combined. The unsuccessful requests provided no counts. No automatic retries were made.

The [previous pilot](accuracy-v15.md#scene-edits) delivered three options, lost a protected choice in all three and passed zero before repair. This pilot passed **3/6 delivered** and **3/12 requested**. No local text repair was needed to preserve the original, so the post-repair count stayed at 3/12. A single story and two successful requests cannot establish creative quality or reliability across languages.

## What the replay caught

The original screen treated two English responses as duplicates because it compared the shared setup. It also interpreted a Roman Hindi expression as a new name. After inspecting those results, we updated the checks and replayed the same six outputs offline. That replay changed which options passed. It is a development check on seen examples.

- Two options introduced a table absent from the excerpts. Another option introduced guards in a follow-up question. All three now require review.
- Both third options presented an unresolved choice. A question mark alone cannot establish that the dilemma makes sense or that viewers will want another episode.
- Twelve separately written control continuations across the four languages retained the supplied draft. They exercise parsing, composition and review without a network connection. They contribute zero live successes.

## Reproduce the checks

Run these commands from the repository root in an activated environment. The [Gemini tests](../../src/tests/editorial/test_gemini_scenes.py) and [rewrite tests](../../src/tests/editorial/test_rewrites.py) use simulated provider responses.

```bash
python -B -m unittest discover -s src/tests -p "test_gemini_scenes.py" -v
python -B -m unittest discover -s src/tests -p "test_rewrites.py" -v
```

For a separate live experiment, [configure Gemini](../../docs/guides/getting-started.md#automatic-scene-edits) and use a new private results directory outside the checkout. The command below makes up to four external requests and may incur charges. It uses the current checks. Availability and generated language can vary.

```bash
python -B -m src.scripts.studies.gemini_pilot ../private-gemini-study --study v16 --live-synthetic-requests 4
```

The [pilot](../../src/scripts/studies/gemini_pilot.py) records each attempt before sending. It skips recorded attempts and stops on an incomplete receipt, access, quota, configuration, connection or unknown failures. A service error can leave a language unverified while the next language is tested. The dashboard records safe error categories and tries local Ollama or writing prompts when Gemini is unavailable. Repeating a request manually can consume additional quota.

## Verification

The [portable and model-enabled test runs](../../docs/release/release-review.md#portability-checks) include the offline editor checks. The four recorded live requests above are the evidence for provider delivery in this pilot.
