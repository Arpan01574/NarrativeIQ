# Research methods in NarrativeIQ

For the current implementation, follow the [search and review stages](../../docs/architecture/architecture.md). The [v15 study](../results/accuracy-v15.md) separates retrieval from review flags. The [v16 pilot](../results/scene-edits-v16.md) separates returned edits from those passing automatic checks. The research links below explain the methods behind individual features.

| Workflow | Application and source |
|---|---|
| Find a reformulated story | In Compare → Quick passage search, enter names from both stories. A third retrieval signal embeds passages with those names replaced by the same placeholder. Original passages remain available for checking who did what. This is a passage-level adaptation using the installed encoder. [Story Embeddings](https://aclanthology.org/2024.emnlp-main.339/) |
| Judge narrative resemblance | Each saved finding can carry independent editor labels for theme, course of action and outcome. The unit here is a cited passage pair. The shared task compared story triples. [SemEval Task 4](https://arxiv.org/abs/2604.21782) |
| Verify event meaning | Inspect negation and opposing-word prompts, then judge whether the query supports or contradicts the target, or leaves insufficient evidence. This directional judgment is made by the editor. [SemAntoNeg](https://aclanthology.org/2022.blackboxnlp-1.20/) |
| Probe role sensitivity | The regression suite holds words fixed while exchanging participants, and includes unchanged controls. These small authored cases exercise the review prompts. [NEG-1500-SIMP and ROLE-1500](https://arxiv.org/abs/2303.16445) |
| Fuse search signals | At display depth K, each enabled signal returns up to K candidates. Quick search sums reciprocal ranks with a constant of 60 and displays the top K. The passage evaluator uses the same candidate pools and computes each single-signal metric before final truncation. Full comparison uses its separate threshold-based scan. [Reciprocal Rank Fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) |
| Choose an encoder | The local English and multilingual MiniLM checkpoints use sentence representations compared by cosine. The papers explain the approach, and the model cards identify the installed variants. [Sentence-BERT](https://arxiv.org/abs/1908.10084) · [Multilingual distillation](https://arxiv.org/abs/2004.09813) · [English checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Multilingual checkpoint](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) |
| Review continuity | Select the earlier evidence, inspect a later passage, identify the witness and save an interpretation such as deliberate deception or potential conflict. This workflow keeps the editor responsible for deciding what the characters knew. [Finding Flawed Fictions](https://openreview.net/pdf/8e9100661069abe51439f185fa13b0680bdf9b03.pdf) |
| Evaluate Hindi | Paired Devanagari and Romanized queries share the same target and distractors. Each has a separate result. The paper studies code-mixing and motivates testing representation differences locally. [Mazumder et al.](https://arxiv.org/abs/2603.19771) |
| Align translations | Enable multilingual scoring in TransLint. Untimed passages use monotone dynamic programming over bilingual embeddings with 1-to-1, split, merged and unmatched steps. The local implementation uses a quadratic grid capped at 250,000 passage pairs and heuristic penalties. Timed cues use overlap, and larger untimed pairs use positional alignment. [Vecalign](https://aclanthology.org/D19-1136/) |
| Measure retrieval | Evaluate binary passage nDCG, reciprocal rank, title and passage recall at a stated depth. Inspect results by format, language and individual retrieval signal. Generalization requires independent editor labels on held-out stories and multiple queries per group. [BEIR](https://arxiv.org/abs/2104.08663) · [MTEB](https://arxiv.org/abs/2210.07316) |

## Try a passage evaluation

Save this example as `cases.json` in a temporary directory. From the repository root, pass its path to the [passage evaluator](../../src/core/evaluate.py). Each expected quote must occur inside one parsed passage of the named work and part. An optional `targets` list restricts the search to specific work and part pairs.

```json
{
  "documents": [
    {"work": "Station", "part": "1", "text": "Mira found the brass key."},
    {"work": "Market", "part": "1", "text": "Jo bought a basket of pears."}
  ],
  "cases": [
    {"query": "brass key", "expected": [{"work": "Station", "part": "1", "quote": "brass key"}]}
  ]
}
```

Run `python -m src.core.evaluate ../cases.json --method wording --depth 1` if you saved the file one directory above the checkout. Adjust the path for a different location. The evaluator imports both documents into a temporary Vault. The expected passage ranks first, so `passage_recall` and `reciprocal_rank_at_depth` both equal 1. For a quality study, use independently labelled cases and report the query count and search depth.

## Whole-story baseline and reader agreement

**Choose the ranking you want to evaluate.** **More tools → Compare → Search by whole story** uses the section baseline described below. The **New story** catalogue report also considers available event evidence when ranking candidates. Record the workflow, model and reference revisions alongside each ranking. [Catalogue implementation](../../src/core/intelligence.py)

The local baseline orders current parts numerically, removes camera passages, and splits both works into the same number of consecutive passage groups, up to four. Each group contributes one cosine between its mean passage vectors. The mean of the group cosines ranks candidate works. Each group also cites its strongest passage pair. These passages help an editor inspect a result. A shared writing style can raise the score and a reveal moved across group boundaries can lower it. The score has no calibrated interpretation as a percentage of copying. [Implementation](../../src/core/story_search.py) · [Measured development case](../README.md#archive-and-parser)

The reader evaluator tallies independent A/B, tie and insufficient judgments. Pairwise reader agreement excludes insufficient answers and includes explicit ties. Model agreement averages the share of A/B judgments supporting its choice within each case, with equal weight per case and half credit for a model tie. Human ties and insufficient answers are counted separately. An empty worksheet produces a null accuracy and a zero denominator. Revision IDs and candidate order are pinned before scoring. [Reader evaluator](../../src/core/reader_eval.py)

## Structural evaluation

The role-aware comparison adapts directed character relationships from the [movie remake retrieval study](https://aclanthology.org/N18-2106/). Evaluate renamed retellings against surface-similar negatives following [ARN](https://aclanthology.org/2024.tacl-1.59/). Keep work ranking and passage localization separate as motivated by [AIStorySimilarity](https://aclanthology.org/2024.conll-1.13/). Inspect generated events against their sources because aspect extraction can overemphasize shared themes. [Explainable narrativity embeddings](https://aclanthology.org/2026.semeval-1.299/)

The local reader panel adapts the unfolding-information design to scene boundaries. Its observations concern the recruited participants. [Curiosity evolves as information unfolds](https://pmc.ncbi.nlm.nih.gov/articles/PMC10614840/)

Run `python -X utf8 -m src.core.structural_eval PATH_TO_VAULT_SQLITE LABELS_JSON` with the project interpreter. This opens the database read-only. Prepare independent labels before revealing the system ranking. The root object contains `development_families` and `cases`. Each case references one saved archive comparison by integer `report` ID and supplies:

- `family`, `language`, `format_pair`, and `relevant_works` (the complete list of relevant candidate work names).
- `expected_passage_pairs` as a list of [draft passage ID, archive passage ID] pairs for the **one inspected target**. Use an empty list for a genuinely labeled negative.
- Optional `preferred` and `distractor` work names for a triple, `episodes_reviewed`, `manual_review_seconds` and `assisted_review_seconds`.

The evaluator reports passage-link precision/recall on inspected pairs, false flags on negatives, P@1 and title recall for the role-aware and event-only rankings. It shares credit across cutoff ties and gives half credit for a triple tie. Cases without relevant titles have undefined retrieval recall. Family counts and language/format breakdowns accompany the results. A single held-out drama provides one case study.
