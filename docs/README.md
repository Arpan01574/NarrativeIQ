# NarrativeIQ documentation

Start with [installation](guides/getting-started.md) and [your first comparison](../README.md#try-a-comparison). Run `python app.py --local-only` from the checkout and open [127.0.0.1:8504](http://127.0.0.1:8504).

| If you want to… | Read |
| --- | --- |
| Explain the evidence and limits | [Presentation notes](academic/presentation.md) · [Similarity results](../evaluation/results/accuracy-v15.md) · [Gemini pilot](../evaluation/results/scene-edits-v16.md) · [Limitations](academic/limitations.md) |
| Follow a complete review | [Recorded walkthrough](guides/walkthrough.md) · [Live editor controls](guides/editor-guide.md) |
| Install NarrativeIQ and compare one draft against the whole library | [Getting started](guides/getting-started.md) |
| Find a match, edit a revision or run a reader study | [Editor guide](guides/editor-guide.md) |
| Review engagement, try a different ending or demonstrate a simulated A/B test | [Engagement guide](intelligence/engagement.md) |
| Record a walkthrough and save the raw output from that run | [Walkthrough and export](guides/editor-guide.md#record-a-walkthrough-and-save-the-raw-output) |
| Identify the input, model and cited matches in an exported JSON report | [Catalogue report fields](guides/data-formats.md#catalogue-report-json) |
| Prepare manuscript files, collector metadata or outcome CSVs | [Data formats](guides/data-formats.md) |
| Trace text from upload to a source-backed finding | [Architecture](architecture/architecture.md) |
| Run locally, manage editor keys, recover comparisons, monitor costs or restore a Vault | [Operations](operations/operations.md) |
| Reproduce an evaluation with suitable data | [Evaluation](../evaluation/README.md) |
| Move to another computer or review a handoff | [What to take](../README.md#project-structure) · [Portability checks](release/release-review.md#portability-checks) |
| Run regressions and prepare changes for GitHub | [Contributor guide](../CONTRIBUTING.md) · [Test guide](../src/tests/README.md) · [Release review](release/release-review.md) |

The [project structure](../README.md#project-structure) shows where to find each service and how a submission moves through the code. Evaluation figures belong with their dated checkpoint and dataset. The application release is `0.2.0`. The [v15 comparison study](../evaluation/results/accuracy-v15.md) and [v16 editing pilot](../evaluation/results/scene-edits-v16.md) cover different parts of that application.
