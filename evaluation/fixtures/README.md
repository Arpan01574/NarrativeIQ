# Evaluation protocols

Run commands from the repository root in an activated environment. The [benchmark runners](../../src/scripts/benchmarks/) read the files below. The two `blind/readings.md` packets and blank worksheets are fixed study inputs. Give each reviewer a separate copy and save ratings and generated reports outside the checkout.

- [Catalogue comparison](#catalogue-comparison)
- [Romance retrieval](#romance-retrieval)
- [Hinglish retrieval](#hinglish-retrieval)
- [Characters and relationships](#characters-and-relationships)
- [Recommendation quality](#recommendation-quality)

[Study results and datasets](../README.md) · [Reader studies](../methods/reader-pilot.md)

## Catalogue comparison

Protocol dated 23 November 2026.

Two assistant-filled worksheets exercised the scorer. Their agreement provides no independent evidence of editorial quality. The [blank template](editorial-v1/blind/worksheet.csv) remains available for human review.

### Plot reuse in English and Hindi

Eight new short plots were written for this evaluation. Six have a retelling among six references. Two have only unrelated references. Every draft has same-genre distractors. Each of the six retelling queries crosses languages. The stories and their intended family relationships are authored controls. Keep them out of model selection or rule development if using them to compare later versions. [Stories and family identities](editorial-v1/definition.json)

The **New story** catalogue workflow ran against all six references with display depth three, explicit prose parsing, no event reviews and the default multilingual MiniLM. The run used an isolated Vault. It pins the source text digest and revision ID for each work, the scope per query, the ordering and scores, the ranking code fingerprints, the encoder files and the package versions. Production ranking code came from NarrativeIQ commit `e2cfdba67be81014e6e20d740f6dc67619406472`. [Frozen rankings](editorial-v1/baseline.json) · [Integrity manifest](editorial-v1/freeze.json)

| Draft language and genre | Queries | Intended retellings found at 1 | Found at 3 | Unrelated references returned at 1 / eligible | At 3 / eligible |
| --- | ---: | ---: | ---: | ---: | ---: |
| English mystery | 2 | 1/1 | 1/1 | 1/11 | 5/11 |
| English romance | 2 | 0/2 | 0/2 | 2/10 | 6/10 |
| Hindi mystery | 2 | 1/2 | 2/2 | 1/10 | 4/10 |
| Hindi romance | 2 | 0/1 | 1/1 | 2/11 | 5/11 |
| All | 8 | 2/6 | 4/6 | 6/42 | 20/42 |

Under the authored family key, recall@3 was **0.667** with a family-bootstrap 95% interval of **0.333–1.000**. nDCG@3 was **0.544** with interval **0.210–0.877**. Both English romance retellings fell outside the three results. Q72, which has no intended retelling, ranked a harbour mystery first. A false positive here means an unrelated reference appeared in the top K. The application displays K candidates even for a no-match draft. The two no-match queries contribute to false positives and have undefined recall. These small groups support inspection of individual failures.

#### Independent editor scoring

Give each editor the [blind readings](editorial-v1/blind/readings.md) and a separate copy of the [blank worksheet](editorial-v1/blind/worksheet.csv). The packet contains the full stories and grading instructions. Keep the family key and predictions with the coordinator. Editors can skip a pair or explicitly record insufficient evidence. The worksheet’s `packet` field identifies the exact reading text. Preserve both originals and store completed copies privately.

The evaluator counts exact agreement between pairs of numeric grades and reports its denominator. For a consensus grade it requires at least two numeric votes and a strict majority for one grade. A disagreement between two editors can be resolved by a third independent grade. Ranking metrics include only queries with consensus on every eligible reference. Grades 1 and 2 count as relevant for recall. nDCG uses gains of 0, 1 and 3. Unjudged pairs never become negatives. Results include the number of scored queries, families, eligible negatives and returned negatives in each language–genre group.

Run from the repository root in the activated environment. The first command checks the empty template and supplies no human ratings. Use the second only with completed private copies for this packet. Replace the example paths with the locations of those copies.

```powershell
python -B -m src.scripts.benchmarks.editorial_benchmark score evaluation/fixtures/editorial-v1 evaluation/fixtures/editorial-v1/blind/worksheet.csv
python -B -m src.scripts.benchmarks.editorial_benchmark score evaluation/fixtures/editorial-v1 ../editor-A.csv ../editor-B.csv --output ../reviewed-results.json
```

To reproduce the rankings independently, use a fresh destination. Bootstrap intervals use 2,000 resamples and seed 20261123. Local retrieval metrics average eligible families. With six positive families, endpoint estimates are sensitive to a single query.

```powershell
python -m src.scripts.benchmarks.editorial_benchmark freeze evaluation/fixtures/editorial-v1/definition.json ../editorial-repeat
```

### Published human preferences on English summaries

The same workflow ranked both candidates for **all 400 SemEval 2026 Track A test triples**, using 848 distinct English texts and 394 distinct anchor IDs. Each triple asks which of two stories is closer to the anchor. The organizers collected two or three votes from experienced annotators per triple. Their gold label is a relative preference. A pair can earn that preference without sharing a plot. This benchmark therefore measures ranking quality and supplies no absolute reuse labels. [Dataset](https://github.com/narrative-similarity-task/narrative-similarity-dataset/tree/ef7375dd08172c804ffa6706aa94d003e59f5015) · [Study and annotation procedure](https://aclanthology.org/2026.semeval-1.429/)

| Measure | Frozen result |
| --- | ---: |
| Preferred story ranked first / recall@1 | 234/400 (58.5%) |
| 95% interval, resampling whole anchors | 53.7%–63.3% |
| Mean reciprocal rank, two candidates | 0.793 |
| Agreement between annotator pairs in the released test set | 400/548 (73.0%) |
| Less-preferred story displayed first | 166/400 |

The official test set includes cases retained after agreement or a third vote. Annotations on one triple can contribute three pairs. The interval allows repeated anchors and treats different anchors as independent, although some candidates recur. Forty-eight triples had identical fused ranking scores. The reported metric uses the final order an editor would see, including the workflow's semantic tie-break. Counts by the published Wikidata genre IDs use all genres of the anchor, so genre totals overlap. [Results by genre and test line](editorial-v1/semeval-results.json) · [Blind predictions, scopes and revisions](editorial-v1/semeval-predictions.json)

To reproduce, check out dataset commit `ef7375dd08172c804ffa6706aa94d003e59f5015` and supply its root folder. The runner verifies both source-file digests and joins the labels by exact triple text after saving predictions. The result files reference line numbers and content hashes. The original summaries, attribution and licenses are available from the dataset authors. [Source and licenses](https://github.com/narrative-similarity-task/narrative-similarity-dataset/blob/ef7375dd08172c804ffa6706aa94d003e59f5015/README.md)

```powershell
python -B -m src.scripts.catalogue.semeval_catalogue PATH_TO_DATASET ../semeval-repeat
```

## Romance retrieval

The 24 designated pairs comprise six English and six Hindi retellings plus twelve genre-matched hard negatives. Each draft competes against all 24 references. Independent grades are pending. After freezing predictions, give two editors separate copies of the [readings](editorial-v2/blind/readings.md) and [worksheet](editorial-v2/blind/worksheet.csv). Each editor grades only the 24 designated pairs. The worksheet uses opaque IDs and a 0–2 scale. Keep the definitions, prior worksheets, predictions and coordinator materials private.

### Coordinator commands

Run from the repository root in an activated environment. The freeze uses the saved genre on both sides of each comparison. Choose a fresh private destination. The worksheet’s `packet` value must match the reading text. Run the score command only after the completed sheets are available.

```powershell
python -B -m src.scripts.benchmarks.editorial_benchmark freeze evaluation/fixtures/editorial-v2/definition_freeze.json ../romance-v2
python -B -m src.scripts.benchmarks.editorial_benchmark score ../romance-v2 ../editor-A.csv ../editor-B.csv --output ../romance-v2/reviewed-results.json
```

Use the `romance_gate` result. The twelve designated retellings and twelve designated hard negatives have separate denominators. Editor consensus must support the designation (grade 1 or 2 for a retelling, 0 for a hard negative). A disputed designation or missing consensus leaves the decision open. Passing also requires recall@3 ≥ 0.50, hard-negative top-three rate ≤ 0.20 and numerical inter-editor agreement ≥ 0.90. A third independent worksheet can resolve a dispute.

Earlier rankings omitted genre and exposed pair types in their IDs. Use the [coordinator definition](editorial-v2/definition_freeze.json) for this packet. To prepare a separate study from a changed definition, use `python -B -m src.scripts.catalogue.convert_v2_definition evaluation/fixtures/editorial-v2/definition.json ../romance-definition.json` and freeze that output in a new directory. Preserve the existing readings, worksheet and definition together.

## Hinglish retrieval

The pinned HinGE CSV supplies Hindi, English and two different human-written Roman-script versions per item. The first 32 qualifying rows with Devanagari-only Hindi and the first 32 with mixed-script Hindi form two pools. Each direction searches all 32 candidates in its pool. Every source quotation was checked against the stored Unicode offsets. Each query has a known translation. The unit is one passage. Independent whole serials remain outstanding. [Dataset](https://huggingface.co/datasets/LingoIITGN/HinGE/tree/e25a10382d9adb77f3a4f03b721fbd0a43c0de4c) · [Selection and evaluator](../../src/scripts/benchmarks/hinglish_retrieval.py)

| Encoder | Mean recall@1 across 24 directions | Roman A to Devanagari | Devanagari to Roman A | Roman A to mixed script | Mixed script to Roman A |
| --- | ---: | ---: | ---: | ---: | ---: |
| wording | 57.7% | 15.6% | 18.8% | 46.9% | 50.0% |
| english | 57.8% | 18.8% | 15.6% | 53.1% | 31.2% |
| minilm | 84.6% | 50.0% | 62.5% | 90.6% | 78.1% |
| bge_m3 | 95.1% | 90.6% | 87.5% | 93.8% | 96.9% |
| e5_large | 92.1% | 96.9% | 81.2% | 96.9% | 81.2% |

In the Roman A to Devanagari search, CSV data row 2 changed from rank 2 with MiniLM to rank 1 with BGE-M3. BGE-M3 still placed the translation of row 9 at rank 2 and returned row 24 first. The evaluator records every expected rank and first result in the requested output file. These cases informed encoder selection. Independent confirmation on new works remains open.

This optional benchmark requires the pinned HinGE CSV separately. With BGE-M3 installed, run `python -B -m src.scripts.benchmarks.hinglish_retrieval ../HinGE.csv bge_m3 ../bge-results.json` from the project root. Substitute the actual CSV location and choose a fresh output path.

### Full-work confirmation

Copy `full-work-template.json` beside the independently supplied episode directories. Each family's two variants must tell the same story. Families must be independent. Provide at least five numbered UTF-8 TXT episodes per variant. Supply three Hinglish/Hinglish families plus two Marathi/Hinglish families. Record publication or permission provenance with the private corpus. This checkout includes the manifest template only.

Once the private corpus is available, run `python -B -m src.scripts.benchmarks.full_work_retrieval path/to/manifest.json ../full-work.json` from the project root. Each query searches all opposite-side works with the production BGE-M3 catalogue scorer. The noisy condition changes a seeded 10% of word tokens in every Hinglish variant using repeated final letters. Each condition must reach recall@1 of 0.90 across both directions. The JSON preserves per-query predictions, candidate counts, episode hashes and actual changed-token counts. This perturbation measures one spelling variation.

Optional Hindi/Hinglish or English/Hinglish families may extend the five-family core. Use `hi` or `en` on the left and `hx` on the right. The report includes clean and noisy recall by direction.

## Characters and relationships

Protocol dated 29 November 2026.

**Independent annotation is pending.** The current implementation handles explicit alias declarations, directed relationship histories and simple coreference in controlled test sentences. This document defines the annotation requirements for the first independent evaluation on multi-episode stories.

Run `python -B -m unittest src.tests.intelligence.test_multilingual_roles` from the source root for the [controlled language checks](../../src/tests/intelligence/test_multilingual_roles.py). The [v15 study](../results/accuracy-v15.md) counts story matches. It does not measure character identification accuracy.

### What is implemented and verified

| Capability | Evidence | Scope |
| --- | --- | --- |
| Alias detection | `also known as` / `aka` declarations across episodes | Explicit English declarations only |
| Directed relationship history | Protection then betrayal by same participant across episodes | Named explicit actions |
| Simple coreference | Pronoun-only sentence stays unresolved when names are ambiguous | Standalone helper only |
| Character role comparison | Initiator, affected-participant role overlap survives name/gender swap | Two-event explicit examples |

### What needs independent evaluation

The following are open and require a labeled dataset:

1. **Implicit aliases** — a character referred to by title in one episode and by name in another, without an explicit "also known as" declaration
2. **Indirect references** — a character referred to by role ("the doctor") without being named
3. **Subplot identity** — a secondary character pair whose interactions constitute a separate sub-narrative
4. **Moved scenes** — an event in episode 3 that narratively belongs to the same arc as a parallel event in episode 7
5. **Paraphrased event splits** — one reviewed-card action described as two adjacent actions in a comparison work

### Annotation schema for a future dataset

Each story in the evaluation set should provide:

```
{
  "story_id": "string",
  "episodes": [{"part": "string", "text": "string"}],
  "characters": [
    {
      "canonical_name": "string",
      "aliases": ["string"],        // all surface forms including role-only references
      "first_appearance": "part",
      "arc": "string"               // e.g. "protector who becomes betrayer"
    }
  ],
  "relationships": [
    {
      "actor": "canonical_name",
      "affected": "canonical_name",
      "type": "string",             // e.g. "protection", "betrayal", "romantic"
      "episode": "part",
      "implicit": true|false        // true when inferred rather than stated
    }
  ],
  "subplots": [
    {
      "characters": ["canonical_name"],
      "episodes": ["part"],
      "summary": "string"
    }
  ]
}
```

### Minimum dataset requirements

- At least 10 multi-episode stories (minimum 3 episodes each)
- At least 3 stories with implicit aliases
- At least 3 stories with subplot arcs distinct from the main arc
- At least 2 stories with moved scenes (an event in episode N whose counterpart is in episode M where M > N+2)
- Stories in at least two languages (English and Hindi minimum)
- Two independent annotators per story; inter-annotator agreement reported for each field

### Run the independent comparison

Each annotator returns one UTF-8 JSON object with an anonymous `annotator` string and a `stories` array following the schema above. Include `language` on every story. Use a normalized arc label (`growth`, `fall`, `redemption`, `static` or `unknown`) for scoring. Keep a free-text interpretation in an optional `arc_note`. Record implicit aliases in both the complete `aliases` list and an `implicit_aliases` subset.

For movement comparisons, list eligible counterpart story IDs under `compare_with` in both returns. Include negative comparisons. A gold `moved_scenes` entry contains `reference`, `event`, `draft_part` and `reference_part`. Use the canonical event label and exact episode IDs. Each counterpart must be present as a story in both files.

Run `python -B -m src.scripts.benchmarks.character_benchmark ../editor-A.json ../editor-B.json ../character-results.json`. The scorer extracts from the episode texts in an isolated Vault. It reports exact set agreement (Jaccard) by field, plus precision, recall, misses and extra predictions against agreed annotations. Disputed annotations are listed separately. The coverage block checks the minimum counts above for each annotator. For numbered episodes it checks the supplied episode number. For other IDs it uses their order in the submitted episode array. Check the qualitative labels against the source records before interpreting performance. A smaller collection can produce descriptive scores while the coverage requirement stays open. No independent annotations are bundled.

## Recommendation quality

Protocol dated 29 November 2026.

### Three-editor acceptance study

This optional protocol requires three independent editors. No such ratings are bundled. The [v16 editing results](../results/scene-edits-v16.md) report automatic checks on synthetic scenes.

The [romance freeze](#romance-retrieval) saves full reports under `../romance-v2/reports`. Prepare a packet from those reports first. If fewer than 20 distinct sets qualify, add `--supplement-from-vault PATH_TO_VAULT` to the preparation command with an existing, populated SQLite Vault. The runner compares eligible titles against the other references using a temporary copy. Each set must use the same algorithm and retrieval model. The coordinator file records report hashes, works, revisions and model details.

```powershell
python -B -m src.scripts.studies.recommendation_ratings prepare ../recommendation-review ../romance-v2/reports
python -B -m src.scripts.studies.recommendation_ratings score ../recommendation-review ../editor-A.csv ../editor-B.csv ../editor-C.csv --output ../recommendation-review/results.json
```

Give each editor only the generated `blind/` directory. One rating unit is all alternatives for one draft/reference comparison. The three dimensions use 1–5 ratings. Report a mean and ordinal Krippendorff alpha for each dimension. The acceptance decision uses relevance (mean ≥ 3.5, alpha ≥ 0.60), with complete ratings from all three editors for every set. An undefined alpha leaves the decision pending. [Ordinal distance reference](https://github.com/pln-fing-udelar/fast-krippendorff/blob/main/krippendorff/krippendorff.py)

### Historical three-example exercise

The examples and 0–2 instructions below document the original worksheet.

#### Evidence in the original exercise

These three cases illustrate two kinds of overlap and one case with insufficient evidence. For the current workflow, see the [scene editor guide](../../docs/guides/editor-guide.md).

| Type | Trigger condition | What the editor sees |
| --- | --- | --- |
| `wording` | An exact or near-exact multi-word sequence appears in both draft and reference | The shared phrase, its draft location, the matching reference title and its passage |
| `sequence` | A consecutive pair of distinct named event types appears in both works in the same order | The shared cue labels, the two source passages in reading order, and a consequence-change template |
| `insufficient` | No wording overlap and no consecutive event-type pair qualifies | An explicit message that evidence is below threshold. No alternative is offered |

The editor can edit the alternative text, rescan the draft against pinned references, and export the resulting revision.

#### Rating criteria

Give each example a grade and a short rationale citing specific text from the draft and recommendation.

| Grade | Meaning |
| --- | --- |
| 2 | The recommendation is clearly relevant to the detected overlap and the suggested change is feasible without breaking the story |
| 1 | The recommendation is relevant but the suggested change is vague, unlikely to be adopted as written, or only partially addresses the overlap |
| 0 | The recommendation does not address the detected overlap or is not useful to an editor |
| `insufficient` | Cannot judge; explain why |

Leave a grade blank if you have not attempted the example. Each graded example must include a rationale citing a specific passage detail.

#### Independent assessor instructions

1. Read [examples.json](recommendations-v1/examples.json). Each entry has a `draft_excerpt`, `reference_excerpt`, `evidence_type`, `suggestion_text`, and an empty `grade` and `rationale`.
2. Work independently before discussing with other assessors.
3. For each example, copy it to your own grading file, fill in `grade` and `rationale`, and add your anonymous assessor code as `assessor`.
4. Return your completed file to the coordinator.

#### Scoring

The coordinator counts the fraction of examples where two or more assessors agree on grade 0, 1 or 2. Consensus requires a strict majority. A disagreement between two assessors can be resolved by a third independent grade. Unjudged examples are excluded from the denominator. The report will state: number of examples, number of graded examples, number with consensus, fraction agreed, and the per-type breakdown.

#### Reproduction

Run the wording regression from the project root.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s src/tests -p test_editorial_evidence.py -k test_rewrite_evidence -v
```

The test verifies that an exact-wording match produces a `wording` suggestion with the matched phrase, and that an isolated trope and an unrelated work produce no suggestions. [Test source](../../src/tests/editorial/test_editorial_evidence.py)
