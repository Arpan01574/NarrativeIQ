# Evaluation

Start with the v15 comparison results and the v16 scene editing pilot below. Their version numbers identify different experiments on NarrativeIQ 0.2.0. A [software test](../src/tests/README.md) checks expected behavior. Retrieval studies measure performance against specified labels. Simulated reader responses exercise the reporting workflow. Claims about actual audiences require observations from people.

| Start here | What it contains |
| --- | --- |
| [Story comparison](results/accuracy-v15.md) | Eight held-out families and a separate regression check on 25 earlier families. [528 paired rows](results/accuracy-v15.csv) · [Detailed counts](results/checks-v15.json) |
| [Scene editing](results/scene-edits-v16.md) | Four recorded Gemini requests on synthetic stories, local replay and offline controls |
| [Local performance](#local-performance-and-workflow) | Time a first search, repeat it and [simulate two editors](#concurrent-reviews) with generated stories |
| [Software verification](../docs/release/release-review.md#portability-checks) | Compare the portable and model-enabled test runs |
| [Earlier comparisons](#earlier-comparisons) | Previous search, parser, timing and forecast results |
| [Methods](methods/methods.md) | How section similarity, passage retrieval, event alignment and independent judgments are measured |
| [180 multilingual exercises](methods/story-cases.md) | 36 plot families across five manuscript formats, with held-out assessment instructions |
| [Frozen catalogue benchmark](fixtures/README.md#catalogue-comparison) | English human preference results, bilingual retelling controls and a blind worksheet for independent editorial review |
| [Romance controls](fixtures/README.md#romance-retrieval) | Designated retellings and same-genre distractors. [Compare encoders](../src/scripts/README.md) using the same scope. |
| [Hinglish retrieval](fixtures/README.md#hinglish-retrieval) | Passage-level evidence and a template for independent full works |
| [Character analysis](fixtures/README.md#characters-and-relationships) | Annotation requirements and relationship scoring |
| [Recommendation quality](fixtures/README.md#recommendation-quality) | Three-editor protocol and earlier exercise |
| [Reader pilot](methods/reader-pilot.md) | Episode measurements with cohort and window definitions |
| [Archive and parser](#archive-and-parser) | Parser checks and historical measurements |
| [Reader guide](methods/reader-pilot.md#blind-story-comparison) | Instructions for a reader completing a blind comparison worksheet |
| [Private evidence](#private-evidence) | What to preserve locally when reproducing a study |

Use `datasets/` for study inputs, `fixtures/` for controlled examples and frozen review packets, `methods/` for protocols and `results/` for reported measurements. Preserve each `blind/readings.md` with its worksheet. The scoring tools check the packet’s identity.

## Choose a runner

Run these commands from the project root with the project environment active. On Windows you can substitute `.\.venv\Scripts\python.exe` for `python`. The [passage example](methods/methods.md#try-a-passage-evaluation) and [authored catalogue benchmark](methods/story-cases.md) work without a private Vault. Other runners can require saved comparisons or a private reader packet.

| Task | Command | Required input |
| --- | --- | --- |
| Passage retrieval | `python -m src.core.evaluate cases.json --method wording --depth 5` | Documents, queries and expected source excerpts |
| Structural comparison | `python -m src.core.structural_eval data/vault.sqlite labels.json` | Saved archive comparisons and independent title or passage-pair labels |
| Blind reader agreement | `python -m src.core.reader_eval reader-labels.csv --folder ../private-study` | Worksheet plus matching frozen packet, candidate order, predictions and passage map |
| Speed and rankings | `python -m src.core.benchmark --query-work "My draft" --models wording` | Imported Vault, named query and reference stories. Optional relevance grades enable quality metrics. |

## Record a reproducible result

1. Group translations and related editions by family before splitting development and evaluation material.
2. Freeze the input revision IDs, candidate set, encoder revision, ranking depth and label definitions before examining rankings.
3. Report successful, skipped and insufficient cases with denominators. Separate machine-generated checks from independent editor decisions.
4. Keep any final submission separate from model selection and development. Historical reader agreement was undefined when the worksheets were blank. [Methods](methods/methods.md) · [Test suite](../src/tests/README.md)

## Collect raw outputs for a submission

Run the required inputs through **New story**. For each saved analysis, open **Results → Download analysis JSON** and keep the original `narrativeiq-run-<id>.json` in your submission folder. A multi-episode manuscript uploaded as one work produces one report. If runs from different Vaults use the same filename, put them in separate subfolders. The export contains quoted source passages. [Editor guide](../docs/guides/editor-guide.md)

## Earlier comparisons

Use the [paired retrieval tables](results/accuracy-v15.md) to compare model performance on the same queries. The recorded archive and forecasting runs below use different inputs. Their counts do not describe the contents of a fresh installation.

### Archive and parser

The November 2026 evaluation started with 50 references, 406 source revisions and 7,723 passages across nine source layouts. Replaying 38 parts from three works with the updated parser yielded 1,216 passages compared with 884 before. The new spans matched the source. The parser separated speaker turns, directions and scene labels. Passage counts describe segmentation.

### Staged retrieval

An earlier comparison used a shortlist of 20 titles, detailed review of ten and five displayed results. On 12 romance retellings, hybrid retrieval found 11 of 12 in the top three in 24.7 seconds. The neural reranker found nine in 285.1 seconds. Both retrieved all eight positives on the multilingual controls. This informed the default choice of hybrid search. These small samples included difficult negatives.

### Forecast and engagement

With 39 reference histories, the selected rule correctly predicted 89 of 253 scorable archive boundaries. A frequency baseline got 39 right. On 120 boundaries in 20 new compact stories, the same rule got three right against seven for frequency. Treat the forecast as experimental. [Engagement interpretation](../docs/intelligence/engagement.md)

## Local performance and workflow

Run the [scale benchmark](../src/scripts/benchmarks/benchmark_scale.py) without a personal library or downloaded models.

```bash
python -B -m src.scripts.benchmarks.benchmark_scale --refs 5 10 --no-trace
```

The command creates temporary Vaults with five and ten synthetic references. For each size, it measures the first search and a repeat search, then checks that both return the same ranking. Times exclude ingestion and model startup. Omit `--no-trace` to collect peak Python allocations during the first search.

## Concurrent reviews

```bash
python -B -m src.scripts.benchmarks.benchmark_pilot --model wording --references 3 --episodes 4 --paragraphs 4 --editors 2
```

The [pilot](../src/scripts/benchmarks/benchmark_pilot.py) simulates two editors using three reference stories. Report the reference count, episode count and concurrent wall time together. For a shared dashboard, see the [local pilot guide](../docs/operations/local-pilot.md).

## Private evidence

Store study inputs and outputs outside the checkout. Keep inventories, revision IDs, split definitions, model settings, labelled decisions, timing logs and backups together. Separate blind worksheets from the coordinator's predictions. A review export may contain source text or participant data. Use a fresh directory for every run and [restore into a separate Vault](../docs/operations/operations.md#back-up-and-restore).
