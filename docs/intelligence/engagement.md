# Reviewing engagement in a draft

An editor can use NarrativeIQ to find an unresolved question, check how long it waits for an answer and try a different ending. That entire workflow works locally, even with no audience records.

## Try a revision

1. Analyze a draft from **New story**. For a series, import the parts in reading order. Use a fresh analysis for reports saved before the engagement review was added.
2. Open **Timeline → Engagement review**. Select a part in **Review an episode**. Inspect the quoted evidence under each suggestion, then read the surrounding scene in **Scene and passage evidence**.
3. Open **Knowledge gaps, character motives and payoffs**. For example, if an early scene asks “Who changed the ledger?” and a later scene says “The ledger held a clue”, inspect the link. A clue keeps the question active. The question remains open until a possible answer appears.
4. Open **Try a different ending**. Edit the closing passage yourself or choose **Suggest an ending with Ollama**. For a continuing episode the model proposes a question to append. For the last part it can rewrite the closing passage. Review names, new facts, tone and whether a quiet ending works better.
5. Choose **Save ending as revision**, then **Rescan this ending**. Open **Results → Original vs revised engagement cues**. Compare the edited part and the whole manuscript. The original stays available in the Vault.

The ending tool uses local Ollama with the closing passage, nearby setup and an open question when available. It withholds the next passage and checks for shared five-word sequences with that passage. This catches some copied wording. It cannot exclude a paraphrased spoiler. The separate automatic scene editing workflow can use Gemini when configured. Set `NARRATIVEIQ_LOCAL_ONLY=1` before launching for a local-only session. [Model setup](../guides/getting-started.md#automatic-scene-edits)

## Read the nine measures

These are editorial rules on a 0–100 scale. A dash means insufficient evidence. Zero means the rule ran and found no qualifying contribution. A higher value can be undesirable, especially for repetition. Each manuscript mean uses available episodes with equal weight. A revision comparison uses the same eligible parts on both sides for each measure and requires the same catalogue, review cutoff and scoring version.

| Measure | How the episode score is calculated |
| --- | --- |
| Next-event familiarity | Average catalogue frequency, in percent, of the action that actually follows each supported setup. Attribute the score to the part containing that later action. |
| Curiosity cues | Add 35 for each of the first two active questions, 10 if any stale question remains, 15 for a new question, 15 for a linked clue and 20 for an unresolved character knowledge gap. |
| Suspense cues | Require pressure, stakes or a deadline. Add 30 for pressure or an open conflict, 25 for stakes, 20 for a deadline, 15 for a question or knowledge gap and up to 10 for uncertainty about the next event. |
| Emotional intensity | Count recognized emotion words after local negation checks. Each contributes 25, doubled after a recognized intensifier. Review the positive and negative cues together. |
| Character attachment cues | Add 25 for each distinct category present among goals, motivations, vulnerabilities and stakes. Add 25 if an action accompanies those cues and 25 for a linked response across parts. |
| Distinctive wording | Percentage of draft five-word sequences absent from the selected references. Count unique sequences within each scene and pool the counts. Both sides need usable sequences. |
| Repetition and exposition | Add 60% of the percentage of phrases repeated from earlier passages, 40% of the percentage of flagged exposition passages and 20 for a recurring named conflict. Require ten phrase units, three scene groups or a repeated conflict. |
| Potential stopping points | Add 60% of the repetition score, 20% of familiarity when available, 10 for no detected ending hook and 10 for neither actions nor open questions. Requires a repetition score. |
| Ending hook | In the final 15% of the text, count 20 per question mark and 30 per tension cue. If either occurs, add 10 per cliffhanger cue in the final 20%, up to 50 extra points. |

All sums are capped at 100. Consecutive passages with a shared scene heading form one group. Each unlabelled passage forms its own group. Camera directions are excluded. Short passages, limited vocabulary coverage, sarcasm, pronouns and paraphrased answers can all affect results.

**Familiarity example.** Suppose three out of four catalogue transitions after a betrayal end in reconciliation. A reconciliation in the draft contributes 75 if the context occurs in at least two titles. The system tries the two preceding action types with a shared actor or responding recipient, then the action pair alone, then the last action. Suspense uses the mean normalized Shannon entropy of supported next-action distributions. A single observed outcome has zero uncertainty. Neither calculation measures what a particular reader predicted.

**Open questions and emotional arcs.** A question goes stale after two parts without a linked clue or answer. A clue needs a shared word longer than three characters. A narrated knowledge gap closes when the same named character learns the same normalized fact. Dialogue is shown separately because a speaker can be mistaken. The arc classifier needs at least three usable emotion values. Nearly constant values yield a flat arc.

**Explore hypothetical preferences** lets you change weights for Mystery, Character drama and Fast serial. Each profile averages the available indicators using the selected weights. Fast serial rewards lower repetition. Missing indicators are listed and excluded. These weights reflect editorial priorities and have no training data from readers.

## Demonstrate audience analysis offline

Open **More tools → Audience → Synthetic demo**. Both invented openings share a reveal. Four of eight simulated readers continue after A and six of eight after B. The resulting difference is 25 percentage points by design. The separate scene funnel uses 80 fictional starts per version. Six invented releases supply four historical test cases. Download the JSON for a classroom demonstration. The app uses a separate in-memory database so the example cannot affect the catalogue or real studies.

With observations, **Studies** compares opening cues against predictions, curiosity, optional suspense ratings and continuation. **Reader pilot** measures episode drop-off as one minus completion among recorded starters. **Scene retention** reports how many people advanced from a passage. An absent observation remains unknown.

In **Release outcomes → Estimate a draft from earlier releases**, choose a metric, cohort, observation window and cutoff date. The estimator requires completed observations strictly before that date from at least two other story families. It excludes the target title and family. It compares the pooled rate against a rate from up to three nearby families, using manuscript length, dialogue share and question share. Historical tests repeat the same rules at each release date. Lower mean absolute error indicates smaller release-level rate errors. The Brier score weights squared prediction error by the number of starts. [Observation formats](../guides/data-formats.md#observed-audience-data) · [Study protocol](../../evaluation/methods/reader-pilot.md)

## Reproduce the checks

Run these commands from the repository root in the activated environment. The [validator](../../src/scripts/verification/validate_engagement.py) checks fixed examples. The [editor tests](../../src/tests/editorial/test_engagement_review.py) cover the review workflow.

```bash
python -B -m src.scripts.verification.validate_engagement --serial
python -B -m unittest discover -s src/tests -p test_engagement_review.py
```

The [fixtures](../../evaluation/fixtures/heuristic-validation/engagement.json) cover English, Hindi, Marathi and Hinglish across nine source layouts. All **252 cue checks passed** across 36 combinations. They verify ordering, emotion cues, negation, delayed answers and source offsets. Audience response requires [observations from readers](../../evaluation/methods/reader-pilot.md).

All **84 checks passed** across 14 serial scenarios. An unanswered question must survive intervening episodes, a later answer must point back to the question, and a neutral description such as rain falling must not consume an expected character response. When there is too little evidence, the predictability field stays blank.

**How reliable is the next-action estimate?** The estimate ranks action types by their frequency in other stories and their recurrence in the draft so far. A similar episode context breaks ties. The forecast excludes titles with a matching first episode and needs at least two eligible titles with usable outcomes. The figures beside actions count supporting titles.

The selected rule uses the first observed action. It predicted 89 of 253 scorable archive boundaries correctly. The frequency baseline predicted 39. On the hand-labelled short scripts the rule scored 3 of 120, below the baseline’s 7 of 120. The supporting titles illustrate the predicted action. Treat this as exploratory evidence about story structure. No reader reactions were measured. [Study design and limitations](../../evaluation/README.md#forecast-and-engagement)

## Research and implementation

[Loewenstein’s information-gap account](https://www.cmu.edu/dietrich/sds/docs/loewenstein/PsychofCuriosity.pdf) motivates tracking questions and clues. [Wilmot and Keller](https://aclanthology.org/2020.acl-main.161/) distinguish surprise at observed events from uncertainty about future events. [Reagan and colleagues](https://arxiv.org/abs/1606.07772) studied emotional trajectories across stories. The weights and thresholds above are project-specific choices. These studies do not validate them.

[Episode scoring](../../src/core/engagement_review.py) · [Event context and emotion cues](../../src/core/story_signals.py) · [Hook detection](../../src/core/engagement.py) · [Historical estimates](../../src/core/forecast.py) · [Synthetic demo](../../src/core/audience_demo.py)
