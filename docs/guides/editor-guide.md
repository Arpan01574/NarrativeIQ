# Editor guide

[Documentation home](../README.md) · [Input formats](data-formats.md) · [Recorded example](walkthrough.md) · [Saved report fields](data-formats.md#catalogue-report-json)

For a first review, run `python app.py --local-only` from the checkout. Open **New story → Try an example → Run example comparison** to inspect three sample references without importing your own files.

Start with **New story**. Paste or upload your manuscript, check the title and leave the format, language and model on automatic unless the preview is wrong. **Full library search** shows the number of eligible references. Select **Analyse story** to check them all. If the library is empty, import your stories in **Library** or use **Add your first reference** for a single comparison.

In **Results**, select a match to read the two scenes side by side. **Recommendations** offers edits when there is supporting evidence. **Originality** highlights wording reuse and **Timeline** traces tension and open questions. A saved report keeps its original reference list. On a legacy report, **Search the current library** creates another report using the library as it stands today. Use a revision rescan to compare edits against the original reference list.

Use **More tools → Compare** to locate a passage even before a story has event annotations. Use **Plot events** when the editorial question is whether two stories share a sequence of decisions. The latter workflow requires reviewed events on both sides.

## Automatic suggestions

Foreground comparisons, examples and rescans use [automatic scene editing](getting-started.md#automatic-scene-edits) for one eligible editorial priority. A single reference with a supported consecutive event pair can also qualify. With Gemini enabled, Google receives the two excerpts and limited action hints. Use `python -B app.py --local-only` in the activated environment to disable Gemini. [Background comparisons](../operations/operations.md#background-comparisons) save the report and let you request edits separately.

For a complete plot scene up to 2,400 characters, Gemini proposes an addition. The editor shows it separately so you can judge what changed. Compare **Shift control**, **Reveal the cost** and **Leave a choice open**. Check whether the new response fits the cast, whether the tradeoff is visible and whether a later scene can answer the question. The original passage and the addition appear together in the editable field when the option clears the checks. If a warning flags new people or objects, check the manuscript and write your own version from the original text. Wording edits and incomplete passages still use replacements.

When a warning mentions a missing detail, expand **Check Gemini’s explanation for details missing from the scene**. Compare the explanation with the quoted source. If the app repaired an option, **See Gemini’s wording before the local continuity repair** shows the earlier text. A status message explains when only writing prompts are available. You can still edit the original passage yourself.

In **Recommendations**, read the priority list, open a reference and compare all three alternatives. Use **Check proposed edit** to test your own wording without saving. The preview checks the earlier and later event and character facts extracted from the pinned manuscript. Review the linked scenes, especially when a role disappears or a later choice loses its motivation. Wording distance compares only the selected excerpts. For another reference, choose **Write three edits for this match** before making a decision. **Retry scene edits** is available after a failed generation. A saved decision prevents regeneration for that reference.

**Write a combined plan with local Ollama** uses selected earlier and later excerpts, the paired scenes and available proposed edits for up to three priorities. It saves a four-part plan with the report. The model can invent details. Check each suggestion against the original text. Generating fresh alternatives invalidates the saved plan.

After acceptance, **Rescan accepted revision** checks the updated text against the same catalogue versions. The first two rows in **Revision comparison** depend on the selected title. Next-event frequency averages the catalogue frequencies of observed transitions where available. Distinctive wording measures unseen five-word sequences. Open questions count the share of parts ending with an unanswered question. These are text cues. Only the final row counts possible continuity issues.

### When a proposed scene needs more work

Suppose the lead burns the only letter in episode two but opens it in episode five. A proposed edit can create this problem even if both scenes read well on their own. The preview shows which earlier and later scenes to revisit. Check whether a copy was made or whether the later action also needs to change.

The checker looks for new names, roles, numbers and a limited set of objects. It also compares action cues, repeated wording and conflicts before and after the change. When an option needs revision, the editable field starts with the original passage. Review the explanation and write a replacement that fits the story. Save a revision and rescan to measure its effect on the complete comparison. A clean preview can still miss implicit facts, especially across languages.

## From draft to cited finding

For manuscript submission and the first comparison on an empty Vault, follow [Getting started](getting-started.md#get-to-a-result-on-an-empty-vault). The workflow below covers deeper editorial review.

1. Use **Library** for references. Import each title as a work and each episode as a part. Inspect the manifest before bulk import. Use **New story** for drafts and retain the same draft and part names for revised versions. Check the speaker, scene and text in **Inspect source revision**.
2. **More tools → Compare.** Select draft and target works, parts or passages. Empty target selectors scan the current Vault. Create the comparison, then run it. The full scan freezes its selection and can resume incomplete pairs. Quick passage search is a separate ranked lookup.
3. **Plot events → Review events.** Enter an action and a unique, exact quote from the passage. Record actor, affected character, knowledge, polarity and outcome where supported. Save the cards. An empty saved table means the editor reviewed the passage and found zero events. For longer scripts, **Prepare event batch** caches local suggestions that you can open and review later.
4. **Compare events** aligns two revisions or two ordered works. **Rank archive** ranks multiple selected candidates for one draft. Check the selected part order and review counts. Inspect paired excerpts, character mappings, differences and gaps. Save the decision and rationale.
5. **Revise and rescan.** Open the saved comparison, choose a matched passage and specify what the edit should preserve. Enter a replacement or request local alternatives. Inspect the diff, earlier setup and downstream continuity. Accepting creates a new revision. Review every passage in the revised part before rescanning. The saved report identifies archive events removed, retained or added against pinned targets.

A changed ranking can come from a change in how many events were annotated. Read the before/after denominators alongside the excerpts. Older archive reports without review-version pins require a new baseline for a rescan.

## Record a walkthrough and save the raw output

For the submission walkthrough, keep the recording within three minutes and narrate in your own voice. A single paired quotation gives viewers a concrete result they can check.

1. **Show the input.** In **New story**, choose the format and upload method. For a multi-episode manuscript, choose **Folder** and upload the episode files together under one draft title. Show the retrieval model. To search your populated reference catalogue, leave the reference selection empty.
2. Click **Analyse story**. In **Results**, choose **Inspect a reference** and read the paired decisions or **Closest passages by section**. Explain the shared action and how the outcomes differ.
3. Click **Download analysis JSON** before making editorial changes if you want the initial result. Save the downloaded `narrativeiq-run-<id>.json` in a private folder outside the checkout. Keep files from different Vaults in separate subfolders if their run IDs coincide.

Use the export from the run shown in the recording. An earlier demo report can have the same story title but different revisions, references or model settings. [Report fields](data-formats.md#catalogue-report-json) · [Evaluation and submission outputs](../../evaluation/README.md#collect-raw-outputs-for-a-submission)

## Reading the results

**Related** means a title made the shortlist. Compare the evidence before deciding why it appears there. **Shared opening** means the early episodes align and a later stretch changes direction. Open **Where the stories start to differ** to inspect the two episode boundaries. These are navigation points. The decisive line may occur later in the episode. If the character changes their aim, check the cited purpose on both sides.

Repair replaces only the selected option after it passes the checks. A failed request keeps the previous version. Inspect the subject, recipient and any negation even when the automatic screen passes. Confirm the effect on later scenes, then approve the text yourself.

| Display | How to interpret it |
|---|---|
| Passage cosine | Proximity under the selected encoder. Inspect the passages for meaning, agency and negation. |
| Word coverage | Share of eligible words covered by flagged spans. Draft and target have separate denominators. |
| Structural rank | Number of draft events in a supported ordered alignment. Ties share rank. Compare event-only and role-aware results to see whether character assignments affect the finding. |
| Reviewed passages | Annotation coverage. A candidate with zero reviewed events has insufficient input for structural ranking. |
| Trope frequency | Number of families marked present among families explicitly assessed for that trope. |
| Tension or sentiment | A cited editorial reading of a character or scene. Audience responses come from participants and appear separately. |

## Choose an editorial workspace

| Workspace | Use it for |
|---|---|
| Timeline → Engagement review | [Inspect nine text indicators](../intelligence/engagement.md), explore editorial priorities, revise an ending and compare it with the original. |
| More tools → Audience → Synthetic demo | Explore a complete A/B example and historical estimates with fictional data in memory. |
| Editorial analysis | Examine openings, endings, speakers, repeated information and paced reveals. Save cited assessments, a launch brief or a local scene reading. Select revisions in reading order to view the tension curve. |
| Continuity | Identify who witnessed a revelation and cite a later passage that depends on that knowledge. |
| TransLint | Inspect translated passages or subtitle cues, including splits, merges, numeric changes, speaker changes and glossary terms. Save the bilingual reviewer’s judgment. |
| Script Doctor | Edit a selected passage under constraints, inspect the diff and explicitly accept a revision. |
| Narrative Lab | Present variants in blind order for an editor vote and reveal identities after voting. |
| More tools → Reviews | Reopen a reviewed passage finding with its original source evidence. |
| Plot events → Saved comparisons | Reopen a saved structural comparison and inspect the reviewed event evidence. |

## Run a blind audience study

In **More tools → Audience → Studies**, choose variant revisions and the first passage of the reveal in each one. Set the shared family, recruitment cohort, language, prediction prompt and grading rule. Open the participant link in a separate local browser session.

The reader uses a private participation code, reads up to the boundary, predicts the next event, rates curiosity, optionally rates suspense and chooses whether to continue. Continuing reveals the ending and enables a payoff rating. The editor grades the prediction against the saved rule. Report assigned, responding, graded and payoff counts separately. A panel can both predict a reveal accurately and enjoy its payoff.

Under **More tools → Audience**, use **Scene retention** for passage continuation counts. Use **Release outcomes** to import release-level counts and inspect the historical baseline for a chosen cohort, metric and observation window. [Audience CSV formats](data-formats.md#observed-audience-data)
