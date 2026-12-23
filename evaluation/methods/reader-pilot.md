# Reader studies

For a scene experiment, [compare two versions](#compare-an-original-scene-with-an-edit) or [import observed outcomes](#import-observed-episode-outcomes). For an anonymous reading kit, follow the [blind comparison instructions](#blind-story-comparison).

For a local demonstration, run `python app.py --local-only` from the repository root. Choose **More tools → Audience → Synthetic demo**. The [audience workspace](../../src/interface/audience_page.py) displays [fictional responses](../../src/core/audience_demo.py) in memory. The demonstration requires no imported files or outside participants.

The example shows four of eight readers continuing after version A and six of eight after B. The 25 percentage point difference comes from the simulated inputs. The steps below describe a separate study with volunteers.

## Compare an original scene with an edit

1. Save the original and the revision. In **More tools → Audience → Studies**, enable **Include earlier revisions** and select the original first, then the edit. Pin the reveal at the same narrative point and keep the prompt and grading rule identical.
2. Choose one primary measure before recruiting, such as the proportion who choose to continue. Set a recruitment target and a closing date. Use a separate code for each consenting reader, and give each person only one version of a story family.
3. Each new assignment randomly selects among the least populated versions. Returning readers keep their version. Use a fresh study for this procedure because older assignments used a deterministic order.
4. Collect curiosity and optional suspense ratings on separate 1–5 scales before the reveal. Grade predictions without seeing the assigned version. Review the pending counts and the number who submitted a choice, received a grade and rated the payoff. Unanswered choices and omitted suspense ratings stay missing.
5. For two versions, the dashboard reports the second rate minus the first in percentage points. The 95% intervals combine Wilson bounds using [Newcombe’s method](https://pubmed.ncbi.nlm.nih.gov/9595617/). When the interval includes zero, the observations remain compatible with no difference. Selective responses, repeat participants or repeated interim checks can distort inference.

These are choices in a reading session. Check subsequent listening or viewing in an independent release cohort before making a retention claim. The [controlled experimentation guide](https://www.microsoft.com/en-us/research/articles/patterns-of-trustworthy-experimentation-pre-experiment-stage/) explains how to plan the comparison.

## Import observed episode outcomes

For an optional study with consent, first agree on how the data can be used. For example, a small pilot might use two episodes each from two serials. Record the revision IDs from Library and agree on one observation window. Assign a random private code to each consenting reader. Keep the consent roster outside the Vault.

For each reader who starts an episode, export one row of episode totals from the reader or player log. Use the header from **More tools → Audience → Reader pilot → Download reader CSV template**. Count active reading or listening seconds, and count starts after the first as replays. Use blank when a measure was unavailable and zero for a measured zero. Mark completed as 0 or 1. Include a reason for stopping, a 1–5 overall rating, a review or a character the reader felt attached to only when voluntarily reported. Supply the same cohort and window labels across both stories. Importing the same participant, revision and window updates the observation.

The dashboard groups observed readers by pinned episode, cohort and window. Completion and drop-off use readers who started as the denominator. Duration, replay and rating summaries each display their observed count. Compare the enrolled roster privately with the returned sessions before interpreting missing episodes. An absent row is unobserved. Longer-term forecasts require separately observed comparable releases. The project includes no actual participant records.

## Blind story comparison

This guide is for a reviewer with a separately prepared, anonymous reading kit. The files named below are relative to that kit. Keep the original files intact and work on your own copy of the labels.

Open `reading-list.csv` in the extracted kit. Each row identifies an anchor and two candidates, together with the language groups and scripts listed for the three stories. Choose a row you can read in full. A story can appear in several rows, so you can reuse your own reading notes.

1. Read the originals in the three `stories/STORY_…/` folders. The numbered UTF-8 text files are in reading order. Use `reader-passages.csv` to find a passage ID or locate a passage in the original file. Its `source_file` column gives the path inside this kit.
2. Compare which decisions drive the story, who affects whom, what changes at the reveal and how the conflict resolves. A shared setting or character name alone gives little evidence of a repeated plot.
3. Open your own copy of `reader-labels.csv`. Keep the anchor and candidates in their supplied order. Enter your reviewer code and **a**, **b**, **tie**, or **insufficient**. Use **tie** for comparable resemblance and **insufficient** when the available evidence or your reading fluency prevents a judgment. Leave unattempted rows blank.
4. Give a short rationale in your own words. Enter the anchor passage IDs, then prefix candidate passage IDs with A or B. If you recognize a translation or adaptation, enter the relevant work IDs and the reason under `family_correction`.
5. Save your copy of the worksheet as UTF-8 CSV and return it to the coordinator. Work independently and submit your judgments before looking at model rankings or discussing choices with other readers.

### Before returning your worksheet

| Field | What to enter |
| --- | --- |
| `reviewer_code` | Use your assigned code consistently. Submit one judgment per anchor. |
| `rationale` | Give a reason for every completed judgment, including `insufficient`. |
| `anchor_passage_ids` | For `a`, `b` or `tie`, enter passage IDs from the anchor, separated by commas. |
| `candidate_passage_ids` | Give the candidate letter with each cited ID. For example, `A:123, B:456` shows the syntax. Replace those numbers with IDs from your packet. |

An `insufficient` judgment can leave citation fields empty. For a row you did not attempt, leave the vote blank. Keep the anchor and candidate identifiers as supplied so the coordinator can match your answers to the frozen packet. [Coordinator instructions](../README.md#choose-a-runner)
