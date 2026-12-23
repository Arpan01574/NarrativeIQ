# Architecture

[Documentation home](../README.md) · [Operations](../operations/operations.md)

NarrativeIQ runs as a single-editor Streamlit application. SQLite stores the source revisions and editorial decisions. Local encoders and Qdrant support passage retrieval. The CLI uses the same Vault and catalogue services locally. New dashboard analyses automatically request Gemini rewrites for the top supported finding when a key is configured. Ollama on loopback and local editing prompts provide fallbacks. [Data sent and setup](../guides/getting-started.md#automatic-scene-edits)

```mermaid
flowchart LR
    UI[Local editor] --> Import[Parser and importer]
    Import --> DB[(SQLite Vault)]
    DB --> Wording[Local wording vectors]
    DB --> Encoder[Local semantic encoder]
    Encoder <--> Index[(Local Qdrant)]
    Wording --> Sections[Ordered whole-story sections]
    Encoder --> Sections
    Sections --> Candidates[Up to 20 candidates]
    Candidates --> Rank[Recurring roles or local cross-encoder]
    Rank --> Deep[Up to 10 detailed comparisons]
    Deep -->|Five closest titles and evidence| UI
    DB --> Events[Event review]
    Model[Local Ollama] -->|Proposals| Events
    Events -->|Reviewed cards| DB
    DB --> Align[Sequence alignment]
    Align -->|Cited finding| DB
    DB --> Edit[Editor review and rescan]
    Sections -->|Top cited excerpts and action hints| Gemini[Gemini]
    Gemini -->|Proposed edits| Edit
    Model -->|Local fallback| Edit
    Edit -->|Accepted revision| DB
    Reader[Blind reader session] -->|Observed response| DB
```

## What happens during comparison

**New story** compares up to four successive sections with hashed word counts or a local encoder. The default scope combines supplied collector revisions with Library references and the exact parts of each completed submission. The report and its searchable revision IDs are committed together in SQLite. A retry or failed job leaves the previous set intact. Search excludes the submitted title even if its capitalisation changes, along with withdrawn titles, examples and unfinished drafts. Legacy Vaults without collector data can also search unclassified titles that lack a saved submission. Explicit selection and revision rescans use pinned IDs. [Catalogue analysis](../../src/core/intelligence.py)

### Ranking and revision evidence

1. Score text across all eligible works. Compute adjacent event frequencies, five-word overlap and a compact sequence of supported actions in the same pass. Precomputed reference patterns include the extractor version, revision IDs, language tags, review version and optional English pipeline version.
2. [Candidate selection](../../src/core/reranking.py) fuses text rank with adjacent events, chains, recurring decision contexts and exact five-word overlap. For a request of K results, keep up to max(20, 4K) distinct titles. Hybrid reranking checks whether recurring roles maintain the same one-to-one mapping along aligned decisions. The alternative neural path scores sampled pairs locally. Pass up to max(10, 2K) titles to deep comparison. With K set to five, the usual limits are 20 shortlisted titles, 10 detailed comparisons and five displayed results. A rescan also checks earlier displayed titles outside that set for revision metrics. They cannot displace a newly selected result.
3. [Chain alignment](../../src/core/decision_chain.py) considers affirmed action cues and observed reviewed cards. It excludes movement, arrival, unconstrained spaCy verbs and exact reversals of named participants. Each step earns five points and each intervening action costs one, with up to two skipped on either side per step. A chain needs three distinct action types in separate clauses. Its score multiplies symmetric action coverage by density within the matched spans.
4. [Final ranking](../../src/core/intelligence.py) combines reciprocal text and adjacent-event ranks with a smoothing constant of 60. Missing event ranks fall back to the text rank. When neural ranks are available, their reciprocal contribution has double weight. Sustained episode alignment, distinctive decision paths and linked causes can raise a title’s score. Common chains receive less weight, while reversed causes or conflicting endings reduce the score. Reviewed alignments can reorder reviewed titles within their existing positions. The app sorts the finalists by overall overlap, keeps retrieval order for ties and puts unavailable scores last. Review priority is a separate editorial decision. These scores cannot establish the probability of copying.
5. Keep the section matches, action chain, stage comparison, alternatives and source citations in the report. The timeline uses draft episode order. Each episode's text distance uses the closest episode in the detailed comparison set. A new analysis after editing keeps the reference revisions and review cutoff. Audience counts are refreshed for those exact draft revisions when reopening or exporting.

### When does a candidate get a review flag?

The [episode comparison](../../src/core/episode_alignment.py) caches episode means by model and ordered revisions. [Arc evidence](../../src/core/arc_evidence.py) can trim repeated bookends in short, passage-rich series, then measure the alignment of each episode against displaced episodes in both directions. The review considers support after the premise and across the payoff. A possible split needs multiple decisions before it and evidence that the following episodes diverge. The alignment tolerates one insertion and cites the episodes immediately before and after the break. Editors can verify the comparison in both source texts.

The [comparison service](../../src/core/intelligence.py) combines that evidence with the other retrieval routes. In the default search a maximum of 20 titles reach reranking, 10 get detailed comparisons and five are displayed. The [scene evidence](../../src/core/scene_evidence.py) distinguishes conflicts, support and missing evidence. The [reserved trial](../../evaluation/results/accuracy-v15.md#fresh-results) measures ranking and flagging separately.

When a writer edits several passages, [edit locations](../../src/core/edit_locations.py) validate the source revisions and reject overlapping changes. [Continuity checks](../../src/core/continuity.py) and [option reviews](../../src/core/option_review.py) link warnings to the changed passages. The rescan reuses pinned references and can include extra previous results specifically for comparison.

[Semantic ranking](../../src/core/catalogue_ranking.py) also compares the direction of change between adjacent sections. A shared background such as two stories set in a hospital can raise cosine similarity throughout. Subtracting each preceding section reduces that constant component. The correlation of the changes contributes up to 0.12 in either direction. Repeated sections with no change give no support. Very close text matches still take precedence.

A short pitch can match a long script even when dividing both into quarters hides the correspondence. For three to eight pitch passages and at least four times as many reference passages, each beat independently picks its closest scene. The scenes must progress in order, span the opening and final 40% of the script, and each score at least 0.32 with a margin of at least 0.12 above its row median. The report retains both passages for inspection.

For a review based only on section order, the final section must beat the alternative positions by at least half the average positional advantage. A shared action chain that is commonplace across the library has less influence. Reversed causes and contradictory outcomes can lower rank. Cautions can suppress a review flag while leaving the candidate visible. [Measured trade-offs](../../evaluation/README.md#earlier-comparisons)

### Reading the scores

The optional neural path samples the opening, a central passage favoring a decision and the ending. Each side receives at most 112 tokens, retaining the beginning, middle and end of long excerpts. The classifier scores up to four pairs per batch. It caches at most 1,024 pair hashes and scores in memory. Neural rank contributes 1/(5 + rank) to candidate selection and 2/(60 + rank) to the final ranking. No pair score by itself triggers a plot warning.

The dashboard sorts finalists by overall score, with the retrieval order breaking ties. The overall score combines meaning (35%), ordered events (35%), directed character relationships (15%) and ending (15%). Missing terms drop out and the remaining weights are normalized. Fewer than two dimensions leaves the overall value blank. Wording mode reports word counts separately.

### How a shared opening affects the results

The [episode comparison](../../src/core/episode_alignment.py) applies to multilingual semantic searches when both stories have at least six parts and the shorter has at least 80% as many parts as the longer. Each episode is compared to the corresponding position and up to 16 other positions. Consistent gains across the story support a whole-plot review. A strong beginning followed by a drop in support can instead earn a **partial match**. The suggested split is approximate. Open the scenes around it to check what changed. Two stories that only share a setting can still trigger this label.

For comparable serials, meaning blends section cosine (40%) with sustained episode support (60%). The latter combines the weaker episodes, variation across the story and, where applicable, evidence at the points where a near-copy diverges. The ending score averages final-section cosine and support in the closing episodes. Otherwise, meaning uses section cosine and ending uses final-section cosine or the fraction of shared event types in the two tails. The [scoring code](../../src/core/editorial_review.py) clips similarities to the 0–1 range.

The hybrid shortlist can reserve space for supported whole arcs and one possible partial match. A partial label never by itself triggers a full-plot warning. [Current evaluation and limitations](../../evaluation/results/accuracy-v15.md)

The [editorial summary](../../src/core/editorial_review.py) groups shared transitions by both draft locations. It ranks supported findings by chain, cause or linked decision evidence, availability of an edit, affected later episodes and retrieval score. Preview checks the replacement against extracted actions and facts across the pinned draft. It can miss unstated motivations and ambiguous identities. Rescan recomputes the full report from the saved text.

### Evidence and interpretation

The [SemEval narrative similarity task](https://narrative-similarity-task.github.io/) separates themes, action progression and outcomes. NarrativeIQ shows these views separately because matching themes alone can hide a different ending. Event rules can miss indirect actions or misread who acted. Confirm the sequence by reading both excerpts.

[Kang and colleagues](https://mcclurelab.org/pdf/Kang2009.pdf) examined curiosity and memory in a trivia task. [Bezdek and colleagues](https://pubmed.ncbi.nlm.nih.gov/26143014/) studied attention during suspenseful film excerpts. Those experiments motivate questions an editor can ask about missing information and tension. They do not validate a numerical text-to-curiosity conversion. The dashboard counts explicit questions, conflict and deadlines, and labels emotion-word balance as a lexical signal. It cannot infer dopamine release or individual reflexes.

To test impact, use a [consented reader pilot](../../evaluation/methods/reader-pilot.md). Compare predictions before a reveal, ratings after the payoff and observed continuation separately. Randomly assign comparable readers to original and edited variants before attributing a change to the edit. Keep related story families together in evaluation splits.

**More tools → Compare.** Quick passage search offers wording only, meaning only, or a combination of the two. Semantic searches can also mask specified character names. Full scans visit the frozen set of eligible revision pairs and track completion in SQLite. The parser's character offsets connect each finding to its original passage. [Retrieval implementation](../../src/core/compare.py)

**Plot comparison.** The editor verifies proposed events against exact quotations. For a work pair, the aligner compares actions, proposes consistent character mappings from directed interactions, and finds an ordered local sequence with gaps. Tied character mappings remain unresolved. The current implementation bounds a comparison at 100,000 event pairs. Multi-target ranking reports candidates that exceed the bound. [Event review](../../src/core/events.py) · [Alignment and ranking](../../src/core/plot_alignment.py)

**Revision comparison.** A saved structural report identifies the selected revisions, reviewed events and matching configuration. A rewrite starts from a cited finding. After acceptance and review, the rescan uses pinned target evidence, so a later change to another editor annotation does not silently change the original comparison. [Revision loop](../../src/core/revision_loop.py)

## Code map

The [root launcher](../../app.py) opens the dashboard through [src/interface/launch.py](../../src/interface/launch.py). The installed `narrativeiq` command enters [src/cli.py](../../src/cli.py), and `python -m narrativeiq` uses the [packaged entry point](../../src/commands/__main__.py). Both interfaces share the analysis services under [src/core/](../../src/core/).

| Responsibility | Entry points |
|---|---|
| Application routing and editor workspaces | [Streamlit app](../../app.py), [editor pages](../../src/interface/editor_pages.py), [plot workflows](../../src/interface/plot_page.py) |
| Draft-to-catalogue analysis | [Submission and report views](../../src/interface/input_page.py), [catalogue orchestration](../../src/core/intelligence.py), [CLI](../../src/cli.py) |
| Text ingestion and source fidelity | [Importer](../../src/core/imports.py), [parser](../../src/core/parser.py), [collector](../../src/core/collector.py) |
| Schema, revisions and evidence | [Vault](../../src/core/vault.py) |
| Local critiques, revisions and ballots | [Editorial services](../../src/core/editorial.py) |
| Engagement timeline and ending revisions | [Episode signals](../../src/core/story_signals.py), [scoring and comparisons](../../src/core/engagement_review.py), [Timeline](../../src/interface/engagement_panel.py) |
| Audience observations and outcome forecasting | [Study logic](../../src/core/audience.py), [audience UI](../../src/interface/audience_page.py), [forecasting](../../src/core/forecast.py), [isolated demo](../../src/core/audience_demo.py) |
| Quality, capacity and recovery | [Passage evaluation](../../src/core/evaluate.py), [structural evaluation](../../src/core/structural_eval.py), [benchmark](../../src/core/benchmark.py), [backup](../../src/core/backup.py) |
| Research and verification | [Benchmark runners](../../src/scripts/benchmarks/), [study scripts](../../src/scripts/studies/), [verification tools](../../src/scripts/verification/) and [test suites](../../src/tests/) |

### Core services

| Area | Files and responsibility |
| --- | --- |
| Ingestion | [collector.py](../../src/core/collector.py) reconciles the archive manifest. [manuscript_upload.py](../../src/core/manuscript_upload.py) prepares draft parts and [intelligence.py](../../src/core/intelligence.py) imports them into the Vault. |
| Retrieval | [compare.py](../../src/core/compare.py) manages local encoders, passage indexes, wording search and resumable pair scans. [story_search.py](../../src/core/story_search.py) ranks whole works in reading order. |
| Staged comparison | [reranking.py](../../src/core/reranking.py) selects candidates and runs optional BGE scoring. [editorial_review.py](../../src/core/editorial_review.py) groups recurring decisions, checks proposed replacements and compares revisions. |
| Plot evidence | [events.py](../../src/core/events.py) validates exact quotations and versions event reviews. [plot_alignment.py](../../src/core/plot_alignment.py) aligns reviewed events and maps roles. [plot_page.py](../../src/interface/plot_page.py) renders the review and ranking flows. |
| Editorial work | [editorial.py](../../src/core/editorial.py) handles source lookups, critiques, revisions, local generation and ballots. [editor_pages.py](../../src/interface/editor_pages.py) hosts editorial tools. [revision_loop.py](../../src/core/revision_loop.py) rescans an accepted change against pinned evidence. |
| Jobs and recommendations | [review_jobs.py](../../src/core/review_jobs.py) queues local comparisons and tracks progress. [option_review.py](../../src/core/option_review.py) checks proposed alternatives. [engagement.py](../../src/core/engagement.py) calculates episode-level textual signals. |
| Engagement review | [story_signals.py](../../src/core/story_signals.py) tracks emotions, episode events and reference transitions. [engagement_review.py](../../src/core/engagement_review.py) scores text cues, prepares ending prompts and compares revisions. |
| Sample stories | [story_cases.py](../../src/core/story_cases.py) renders [36 multilingual families](../../src/core/story_cases.json) as 180 manuscripts, checks the parser output and keeps the evaluation splits separate. |
| Audience | [audience.py](../../src/core/audience.py) records study responses and imports measured counts. [audience_page.py](../../src/interface/audience_page.py) handles editor and participant screens. [forecast.py](../../src/core/forecast.py) evaluates earlier releases and estimates outcomes for a draft. [audience_demo.py](../../src/core/audience_demo.py) builds an isolated synthetic example. |
| Evaluation | [evaluate.py](../../src/core/evaluate.py) checks labeled passage retrieval. [structural_eval.py](../../src/core/structural_eval.py) evaluates saved structural rankings. [reader_eval.py](../../src/core/reader_eval.py) scores blind reader worksheets. [benchmark.py](../../src/core/benchmark.py) invokes the model benchmark. |
| Recovery | [backup.py](../../src/core/backup.py) takes a consistent SQLite snapshot and restores it to an empty directory. |

### Browser interface

| File | Responsibility |
| --- | --- |
| [mark.svg](../../src/interface/mark.svg) | Shared logo for the GitHub README, Streamlit sidebar and browser tab. The installed package includes this file. |
| [launch.py](../../src/interface/launch.py) | Creates the Streamlit process using the local environment when present. Detects an existing Streamlit session so reruns render the page. |
| [workspace.py](../../src/interface/workspace.py) | Sidebar navigation, the quick guide, page shortcuts and recently saved reports. |
| [operations.py](../../src/interface/operations.py) | Tracks background comparisons and lets editors open, cancel or retry jobs. |
| [review_panel.py](../../src/interface/review_panel.py) | Explains match scores, shows how the shortlist was selected and compares revisions. |
| [input_page.py](../../src/interface/input_page.py) | Active **New story** submission flow. Renders saved **Results**, **Recommendations**, **Originality** and **Timeline** views, JSON export and revision rescans. |
| [engagement_panel.py](../../src/interface/engagement_panel.py) | Shows episode and scene cues, adjustable preferences, the ending editor and paired revision scores. [Walkthrough](../intelligence/engagement.md) |
| [case_browser.py](../../src/interface/case_browser.py) | Browses the [multilingual collection](../../evaluation/methods/story-cases.md), reveals authored labels and runs a local comparison against 18 sample references. |
| [overview_page.py](../../src/interface/overview_page.py) | Active **Overview** workspace for the catalogue. |

### Analysis engine

These modules operate on passages, vectors, character graphs and event sequences. Use them for pairwise analysis and experiments. The live catalogue workflow also has its own revision-aware analysis and persistence in [core](architecture.md#code-map).

| Module | Input → output |
| --- | --- |
| [preprocessing.py](../../src/engine/preprocessing.py) | Story text → normalized sentences, format and script signals, passages and episode chunks |
| [semantic_analysis.py](../../src/engine/semantic_analysis.py) | Chunks or episodes → embeddings, cosine similarity matrices and closest pairs |
| [character_analysis.py](../../src/engine/character_analysis.py) | Text and speaker cues → candidate names, roles, relationships and directed graphs |
| [event_analysis.py](../../src/engine/event_analysis.py) | Passages → event candidates with source references and ordered sequence matches |
| [plot_analysis.py](../../src/engine/plot_analysis.py) | Story evidence → plot stages, themes and structural comparison signals |
| [bio_scores.py](../../src/engine/bio_scores.py) | Similarity and narrative cues → text-derived novelty, curiosity or arc heuristics. Some public function names retain historical biological terminology. |
| [comparison.py](../../src/engine/comparison.py) | Component signals → combined dimensions and comparison summaries |
| [reporting.py](../../src/engine/reporting.py) | Report explanations, structured Gemini requests and validation of Gemini and Ollama edits. See [automatic scene edits](../guides/getting-started.md#automatic-scene-edits). |
| [evaluation.py](../../src/engine/evaluation.py) | Comparison results → negative-case checks and ablations that remove individual signals |
| [__init__.py](../../src/engine/__init__.py) | Package exports and convenience names for the modules above |

**Interpretation.** A shared name, trope or setting can raise a similarity measure. Trace a proposed match to the quotation, speaker, event order and outcome. Physiological responses and audience retention require separate observations.

### Scene suggestions

The [provider adapter](../../src/engine/reporting.py) requests only the proposed next action for complete plot excerpts of up to 2,400 characters. The app joins the continuation to the unchanged original. Wording edits, longer excerpts and fragments use full replacements. [Continuity checks](../../src/core/editorial_review.py) and [option review](../../src/core/option_review.py) run for automatic and saved reviews. They can flag a new character or a repeated response. They cannot guarantee a sound plot. Only the writer can accept a revision.

## Storage boundaries

| Location | Contents and lifecycle |
|---|---|
| `data/vault.sqlite` | Original text, source offsets, reviewed events, comparison state, rewrite history, audience records and reports. Use a consistent SQLite backup. |
| Per-encoder folders under `data/`, including `qdrant/` and `qdrant_multilingual/` | Derived passage indexes rebuilt from the matching Vault and pinned encoders. |
| Local encoder folders under `models/` and the optional English model cache | Downloaded weights. Provision models separately when moving the application to another machine. |
| Streamlit session state | Current selections and transient UI results. Save a review or report to retain the editorial decision. |

Set `NARRATIVEIQ_DATA` before starting the application to select another Vault directory. Test cases use temporary directories. [Backup and restore procedure](../operations/operations.md)
