# Model and benchmark commands

Run the modules below from the directory containing `app.py` and `pyproject.toml`, with the virtual environment activated. The [evaluation directory](../../evaluation/README.md) contains fixtures, protocols and reported measurements.

| Folder | Use it for | Example |
| --- | --- | --- |
| [setup](setup/) | Install local model weights | `python -B -m src.scripts.setup.download_models multilingual` |
| [catalogue](catalogue/) | Prepare reference sets | `python -B -m src.core.collector --help` |
| [verification](verification/) | Exercise the review workflow and check release files | `python -B -m src.scripts.verification.check_story_review` |
| [benchmarks](benchmarks/) | Measure retrieval, resource usage and rankings | `python -B -m src.scripts.benchmarks.benchmark_models --help` |
| [studies](studies/) | Evaluate story families, forecasts and edits | `python -B -m src.scripts.studies.transfer_study --help` |

Follow the [v15 reproduction guide](../../evaluation/results/accuracy-v15.md#reproduce-from-a-source-checkout) with two local encoders. The `independent` split uses eight new families and 25 reference distractors. The `final` split reuses the earlier v14 cases for regression testing.

[Current scene editing](../../evaluation/results/scene-edits-v16.md) separates the live Gemini pilot from offline controls. Live requests are opt-in. [Earlier studies](../../evaluation/README.md#earlier-comparisons) explain the historical measurements.

## Evaluation commands

| Script | Inputs | Output |
| --- | --- | --- |
| [serial_benchmark.py](benchmarks/serial_benchmark.py) | Separately supplied `evaluation/datasets/serial-cases.json` and matching archive manuscripts | Isolated searches with ranks and review flags for the requested split |
| [rewrite_probe.py](studies/rewrite_probe.py) | Four synthetic scenes and recorded outputs or a local Ollama model | Script, action, diversity and continuity checks for proposed edits |
| [download_models.py](setup/download_models.py) | One target from the [model guide](../../models/README.md); default is `all` | Downloads the selected assets under `models/` or the project named by `NARRATIVEIQ_HOME`. |
| [benchmark_models.py](benchmarks/benchmark_models.py) | An existing Vault, an imported query work and one or more retrieval methods | Copies the database to temporary storage per method. Reports load time, cold and warm analysis time, peak Python allocations, rankings and candidate scope. |
| [check_story_review.py](verification/check_story_review.py) | Built-in scripts and an optional SQLite catalogue | Tests ranking, original offsets, editing, rescan and JSON export in a temporary Vault. |
| [benchmark_pilot.py](benchmarks/benchmark_pilot.py) | Generated series or a local manifest archive, a draft ID and editor count | [Measures cold and repeat preparation and concurrent comparisons](../../evaluation/README.md#concurrent-reviews). Checks self-exclusion, agreement, citations, saved reports, editor attribution and SQLite integrity. |
| [benchmark_reranking.py](benchmarks/benchmark_reranking.py) | Frozen romance and four-language controls | Compares hybrid and neural selection, counts top-three and top-five hits, separates review flags and records timings. [Reproduce the experiment](../../evaluation/README.md#staged-retrieval) |
| [validate_heuristics.py](verification/validate_heuristics.py) | Bundled stage, subplot and arc fixtures | Reports rule-level checks. |
| [validate_catalogue.py](catalogue/validate_catalogue.py) | 36 plot families and local models | Collects blinded predictions. [Scoring](catalogue/catalogue_metrics.py) freezes selection on calibration data before opening the test results. |
| [story_assessment.py](studies/story_assessment.py) | Held-out pairs and independent worksheets or a local Ollama model | [Review protocol](../../evaluation/methods/story-cases.md) with separate human and machine results. |
| [validate_engagement.py](verification/validate_engagement.py) | Four language examples across nine legacy layouts | Checks text signals and source offsets. Use `--output PATH` for JSON including the synthetic audience experiment. |
| [validate_audience.py](verification/validate_audience.py) | An existing Vault with optional reader records | Audits observed choices, ratings and historical forecasts in read-only mode. |
| [benchmark_scale.py](benchmarks/benchmark_scale.py) | Reference counts, episodes per reference and model | Times first and repeat searches, checks the candidate count and compares rankings. Use `--no-trace` for comparable timings. [Measurements](../../evaluation/README.md#staged-retrieval) |
| [__init__.py](__init__.py) | Package marker | Makes these tools callable as Python modules. |

```powershell
.\.venv\Scripts\python.exe -m src.scripts.setup.download_models english
.\.venv\Scripts\python.exe -m src.scripts.benchmarks.benchmark_models --help
.\.venv\Scripts\python.exe -m src.scripts.benchmarks.benchmark_models --vault data --query-work "My draft" --models wording --top-k 5
```

Replace **My draft** with a title already in your Vault. Use `--labels` for independent relevance grades, `--output` for a private JSON destination and `--frozen-query PATH` in place of a title for a historical ranking file.

To compare models on the same authored romance cases, use the following command. Only list installed models or choose `wording` alone. Compare how often a designated retelling ranks in the top three and how often the designated same-genre distractor also reaches the top three. This check uses authored designations. It cannot replace independent editorial review.

```powershell
.\.venv\Scripts\python.exe -B -m src.scripts.benchmarks.benchmark_models --controls evaluation/fixtures/editorial-v2/definition_freeze.json --models wording minilm bge_m3 e5_large --top-k 3
```

[Evaluation methods](../../evaluation/README.md)

For a self-contained check, run `python -B -m src.scripts.benchmarks.benchmark_scale --refs 5 10 --no-trace`. See [timing and concurrent reviews](../../evaluation/README.md#local-performance-and-workflow) for expected output. The [v15 comparison study](../../evaluation/results/accuracy-v15.md) requires locally installed encoders.
