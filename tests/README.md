# Regression tests

Run these offline checks from the source root with an activated environment.

```bash
python -B -m unittest discover -s tests -v
python -B -m unittest tests.integration.test_workflow -v
```

| Folder | Checks |
| --- | --- |
| [unit](unit/) | Individual scoring, segmentation and alignment functions |
| [integration](integration/) | App, CLI, data import, background reviews and installed workflows |
| [intelligence](intelligence/) | Retrieval, multilingual characters, story order and evidence |
| [editorial](editorial/) | Continuity, recommendations, acceptance and [Gemini request controls](editorial/test_gemini_scenes.py) |
| [evaluation](evaluation/) | Fixed cases, scoring denominators, forecasting and blind assessments |
| [regression](regression/) | Previous defects, engine components and long-form narrative analysis |

The portable suite uses synthetic inputs. Model-dependent checks require local weights.

## Choose a suite

The [v15 checks](intelligence/test_arc_evidence.py) cover repeated bookends, inserted episodes, ambiguous openings and the independent family split. [Scene controls](editorial/test_scene_constraints.py) verify local recovery of protected actions without live provider traffic.

Additional checks include [multilingual participants and intent](intelligence/test_multilingual_roles.py), [episode alignment](unit/test_episode_alignment.py), [rewrite safeguards](editorial/test_scene_constraints.py), [forecast isolation](evaluation/test_action_study.py) and [scoring denominators](evaluation/test_final_study.py). Set `NARRATIVEIQ_TEST_MODEL=0` for the offline run or `1` for locally installed encoders. Set `NARRATIVEIQ_LOCAL_ONLY=1` before testing so the application skips credential loading.

| File | Main coverage |
| --- | --- |
| [test_serial_review.py](evaluation/test_serial_review.py) | Delayed motives, reversed causality, premise controls, consequences of edits, multilingual series, competing microdramas and index invalidation |
| [test_local_reviews.py](integration/test_local_reviews.py) | Local launcher, named editor queue, cancellation, retries, atomic saves, backup restoration, usage accounting, dashboard sign-out and upload limits |
| [test_editorial_quality.py](editorial/test_editorial_quality.py) | Causal direction, conflicting endings, language cues, revisions, cache reuse, rewrite checks and reader comparisons |
| [test_decision_chain.py](intelligence/test_decision_chain.py) | Nine example formats, score ordering, inserted actions, negations, languages, citation offsets, audience scope and example isolation |
| [test_engagement_review.py](editorial/test_engagement_review.py) | Question and clue timing, knowledge gaps, plot familiarity, emotions, repeated conflict, profile weights, study isolation, historical forecasts, ending edits and Streamlit rescans |
| [test_story_cases.py](evaluation/test_story_cases.py) | Balanced examples, archive integrity, sample isolation, family separation, blind voting and threshold selection |
| [test_rewrites.py](editorial/test_rewrites.py) | Gemini request scope, Ollama fallback, rejection of invalid edits, saved decisions and dashboard behavior using simulated model responses |
| [test_workflow.py](integration/test_workflow.py) | Parsing, source spans, revision identity, pair scans and reading saved reports |
| [test_editorial.py](editorial/test_editorial.py) | File and manifest imports, editorial decisions, translation, revision recovery and backups |
| [test_semantic.py](unit/test_semantic.py) | Query normalization, wording and semantic scope, fusion and optional English model retrieval |
| [test_story_search.py](intelligence/test_story_search.py) | Ordered whole-story sections, current revisions, short inputs and cited passages |
| [test_plot.py](integration/test_plot.py) | Exact event citations, proposal caching, role mapping, archive ranking and Streamlit plot workflows |
| [test_release.py](integration/test_release.py) | Collector reconciliation, revision rescans, pinned evidence, UI reviews and vector caching |
| [test_catalogue_integration.py](integration/test_catalogue_integration.py) | Import, search and catalogue growth with temporary references |
| [test_engine_components.py](regression/test_engine_components.py) | Engine functions, comparisons, evaluation helpers and optional multilingual end-to-end check |
| [test_extraction_quality.py](intelligence/test_extraction_quality.py) | Language-specific character, event and sentence-boundary regressions |

## Include offline model tests

Install both MiniLM encoders using the [model downloader](../models/README.md). In PowerShell, enable local model checks and keep hosted requests disabled.

```powershell
$env:NARRATIVEIQ_LOCAL_ONLY = "1"
$env:NARRATIVEIQ_TEST_MODEL = "1"
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
```

Report the number run and skipped. Keep private submission manuscripts outside Git and routine tests. For a submission run, save the JSON exported for each required input. [Evaluation and raw outputs](../evaluation/README.md#collect-raw-outputs-for-a-submission)

## Verify a release

Start with an empty data directory and no local weights. Run the default suite and `python -B -m scripts.verification.check_story_review`. The example must rank the airport story first, point to the original passages, preserve the reference set through editing and show fewer shared actions after the example rewrite.

Repeat the suite with both MiniLM checkpoints and the flag above. Run `python -B -m scripts.verification.check_story_review --model minilm --catalogue data/vault.sqlite` to exercise the same case on a temporary copy of an existing Vault. Record the number of references, model, algorithm version, paired actions before and after, and any skipped tests alongside each run. Keep local run logs outside the repository.
