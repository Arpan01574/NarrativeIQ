# Multilingual story validation

The [exercise library](../../src/core/story_cases.json) contains 36 authored plot families. [New story](../../src/interface/input_page.py) offers **Explore 180 short comparison exercises** across five manuscript formats. The family-level measurements below use the study’s own evaluation protocol. See the [v15 study](../results/accuracy-v15.md) for the separate comparison of retellings and unrelated plots.

This collection tests whether an editor can find a familiar decision when the setting changes, and whether a story about the same subject can lead somewhere different. The examples are short, authored three-beat stories. Independent human preferences come from a separate English benchmark.

## Results on 18 held-out families

The calibration split selected **BGE-M3**. It placed the intended retelling in the first three results 33 times out of 36, including 16 of 18 cross-language cases. The family bootstrap interval for top-three retrieval was approximately 83% to 100%. The same search also surfaced all 36 deliberately similar alternative plots in the first three.

| Model | Retellings at 1 / 3 / 5 of 36 | Cross-language at 3 of 18 | Same-topic alternatives at 3 of 36 | Current flags on positives / negatives | Calibrated flags on positives / negatives |
| --- | --- | ---: | ---: | --- | --- |
| Wording | 14 / 20 / 21 | 2 | 20 | 0 / 0 | 0 / 0 |
| Multilingual MiniLM | 23 / 33 / 34 | 15 | 35 | 23 / 10 | 20 / 6 |
| BGE-M3 | 28 / 33 / 35 | 16 | 36 | 28 / 11 | 23 / 6 |
| Multilingual E5-large | 23 / 32 / 34 | 14 | 31 | 31 / 9 | 19 / 6 |

For BGE-M3, requiring a final-section advantage of 0.07 reduced false flags from 11 to 6 at the cost of five true flags. This left 23 true positives, 13 misses, 6 false positives and 30 true negatives. Precision was 79.3% and recall was 63.9%. The calibrated false-positive rate of 16.7% applies to the 36 designated negatives. Those stories still appeared in search. The experiment leaves the dashboard's ranking and review rules unchanged.

| Draft language | Top-three hits | Calibrated true flags | Calibrated false flags |
| --- | ---: | ---: | ---: |
| English | 8/10 | 6/10 | 1/10 |
| Hindi | 7/8 | 6/8 | 1/8 |
| Marathi | 10/10 | 7/10 | 2/10 |
| Hinglish | 8/8 | 4/8 | 2/8 |

The MiniLM workflow in this study agreed with **242 of 400** human preferences on the separate English SemEval test. An interval resampling whole anchors spans 55.6% to 65.4%. The [earlier checkpoint](../fixtures/README.md#published-human-preferences-on-english-summaries) recorded 234 of 400. The difference alone does not establish a reliable improvement.

In the local automatic exercise, Hermes 3 8B chose the intended retelling in 17 of 36 pairs. That result gives little reason to use it as the final judge of plot similarity. There were zero independent editor votes for these new cases at the time of the run. [Full score breakdown and run fingerprints](../datasets/multilingual/phase4.json)

## Read the manuscripts

In **New story → Explore 180 short comparison exercises**, choose a language, format and story. Compare the two texts before revealing the intended relationship. **Search the 18 sample references** uses the same local ranking workflow as a new submission. The browser uses readable titles. The measured benchmark uses opaque IDs to keep names and labels out of the search. Only an explicit sample search saves example works, which stay outside the regular catalogue.

The [benchmark cases](../../src/core/story_cases.json), [nine original rendering templates](../../src/core/story_cases.py) and [title list](../../src/scripts/catalogue/archive_titles.json) remain available for reproducibility. The dashboard groups the templates under the same five choices as the personal library. Keep benchmark drafts out of their own reference sets.

| Original benchmark layout | Cases | Text parts | Presentation |
| --- | ---: | ---: | --- |
| Vertical Screenplay | 20 | 20 | Three scene headings and action passages |
| Timed Vertical Screenplay | 20 | 20 | Numbered timed subtitle cues |
| Audio Fiction | 20 | 20 | Numbered scenes and narrator cues |
| Serialized Prose | 20 | 60 | Three episodes |
| Complete Short Story | 20 | 20 | One file with three paragraphs |
| Dialogue Drama | 20 | 20 | Alternating witness and reporter lines |
| Multi-Part Mini-Series | 20 | 60 | Three numbered parts |
| Code-Mixed Serial | 20 | 60 | Three episodes using the serial parser |
| Hybrid Serial | 20 | 60 | Narration and action in three episodes |

Each row contains five English, five Hindi, five Marathi and five Hinglish examples. Language and format are separate dimensions. The Code-Mixed Serial parser is exercised with all four languages. The Hinglish examples use Roman-script code mixing. The English, Hindi and Marathi examples also test single-language input. The short texts keep the central choice visible and make the exercise reproducible on a laptop. Transfer to long series remains an open question.

## Test design

Each of the 36 families has an original, a same-language retelling, a same-language alternative plot and another pair in a different language. For example, in *The bell rope* a forbidden alarm saves a crowd and those who escape cover the fine. A passenger who stops a train to save wedding guests follows this pattern. A ferryman who sounds the same bell to steal from the market changes the motive and consequence.

- The 18 calibration families and 18 test families have disjoint titles, texts, translations and catalogue scopes. The model sees 18 originals and searches for 72 drafts per split. Four drafts per family yield 36 positive and 36 negative pairs. Positive and negative drafts for a given language and family have matching formats.
- The authored label applies only to the designated source. Other candidates are ungraded. Top-three retrieval counts the designated source even when a plot-review flag is absent. A missing source is always a miss for a retelling. It stays in the denominator for the negative control rate.
- The calibration stage tries section similarity, average alignment advantage, final-section advantage and the smaller of the two advantages. Advantage measures how much more similar corresponding sections are than mismatched positions within the same reference. The wording baseline has only section similarity.
- The scorer searches a fixed grid from 0 to 2.01 in 0.01 steps. It maximizes true positives while allowing at most 20% of designated negatives to trigger a flag. Ties favor fewer false positives and a higher threshold. A threshold above the possible score indicates that the model abstains.
- The primary model is chosen by calibration top-three retrieval, then flag F1 and fewer false positives. The scorer writes the choice and thresholds to `selection.json` before reading held-out predictions. The report also shows the unmodified application's review flags. Calibrated thresholds are experimental and apply only to the displayed top five.
- Confidence intervals resample the 18 test families together with their related queries 2,000 times. A single query can change a language or format subgroup considerably. The test families are now public, so future tuning needs a fresh holdout for an independent estimate.

## Run the comparison

Use a fresh output directory outside the checkout. The benchmark uses disposable Vaults, local encoders and no cloud calls. Install the [model weights](../../models/README.md) first, or use `--models wording` on both commands without any model downloads.

```bash
python -B -m src.scripts.catalogue.validate_catalogue collect ../story-check --models wording minilm bge_m3 e5_large
python -B -m src.scripts.catalogue.validate_catalogue score ../story-check --models wording minilm bge_m3 e5_large
```

Each split runs in a fresh process to release memory between checkpoints. Resume an interrupted collection with a single model and `--split calibration` or `--split test`. The [metrics](../../src/scripts/catalogue/catalogue_metrics.py) verify model, source fingerprint, split, scope, complete query coverage and candidate uniqueness. Inspect `summary.json` for aggregate rates and language and format breakdowns. The per-model review files list each query's intended source, rank, evidence scores and flags.

## Blind assessments

The independent [SemEval comparison](../fixtures/README.md#published-human-preferences-on-english-summaries) uses published human votes. These judgments concern English relative similarity. They do not supply absolute plot-reuse labels for the multilingual collection.

```bash
python -B -m src.scripts.studies.story_assessment prepare ../plot-review
python -B -m src.scripts.studies.story_assessment score ../plot-review ../plot-review/editor-A.csv ../plot-review/editor-B.csv
```

The first command produces a blind reading packet and a blank CSV for the 72 designated test pairs. Keep editor codes and filled worksheets private. Each editor works on a separate copy, assigns 0 for unrelated decisions, 1 for partial similarity, 2 for the same plot or `insufficient` when uncertain, and explains the grade. A consensus needs at least two usable votes and a strict majority. The scorer reports abstentions, agreement, unresolved pairs and disagreements with the design labels. Empty worksheets yield zero votes and undefined agreement.

A separate optional local exercise presents the model with the original and two candidates in balanced positions. It withholds titles, labels and ranks. Each trial has one intended retelling. The saved file contains automatic choices only.

```bash
python -B -m src.scripts.studies.story_assessment machine hermes3:8b ../automatic-choices.json
```
