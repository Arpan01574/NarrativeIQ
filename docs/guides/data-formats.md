# Data formats

[Documentation home](../README.md) · [Editor guide](editor-guide.md)

## Choose the right importer

| Material | Entry point | Unit |
|---|---|---|
| Pasted text, UTF-8 `.txt`, Word `.docx`, a folder or a ZIP of episode files | **New story** | One draft with one or more parts. The upload reader accepts up to 200 MiB of combined text in a manuscript upload. |
| Individual text files, pasted text or a script directory | **Library → Import text** | One work with one or more parts |
| JSON or CSV containing the story text itself | **Library → Import text** | One record per part |
| Released collector archive with files referenced by a manifest | `src.core.collector` | One manifest entry per work |
| Scene continuation counts | **More tools → Audience → Scene retention** | One passage, cohort and observation window |
| [Reader observations](../../evaluation/methods/reader-pilot.md) | **More tools → Audience → Reader pilot** | One reader, revision, cohort and observation window |
| Historical release outcomes | **More tools → Audience → Release outcomes** | One revision, cohort and metric |

### Manuscripts and scripts

The five [story formats](../../README.md#6-story-formats-and-languages) describe how to read a manuscript. **Auto** detects the structure of each file. Choose **Screenplay**, **Audio Script**, **Prose**, **Dialogue or Transcript** or **Mixed Script** to override it. Language and episode boundaries are separate. Existing format labels in saved revisions and import manifests remain readable.

The Library accepts UTF-8 prose, structured scripts, dialogue, Fountain, Final Draft XML, SRT/VTT and narrative metadata. Use **Supplementary text** for a synopsis, outline, recap, logline or character profile. Final Draft citations point into the extracted screenplay text, and the original submitted file remains available for download.

For CSV, supply the header below. JSON uses an array of objects with the same field names. `format` and `language` are optional. Supply a work title in the record or the Library form. The uploader reports each record independently.

```csv
work,part,text,format,language
```

### Numbered scenes and screenplay cues

**Auto** recognizes numbered headings such as `SCENE 01: Lobby` and `[दृश्य २: अंगण]` when followed by a speaker cue. Choose **Dialogue or Transcript** for speaker-led scenes, or **Mixed Script** if narration and dialogue alternate. The first heading starts the scene body. Cast lists and titles before it remain available in the original source. Speaker-prefixed lines and their adjacent continuations receive a speaker label. Leading parentheticals and standalone bracketed directions receive action spans. A blank line ends a speaker's turn.

In Fountain scripts, the parser recognizes an unmarked Devanagari name when it directly precedes a parenthetical cue. Explicit `@Name` cues also work. An `ACTION:` prefix identifies an action. An episode-end marker clears the speaker before the following passage.

Open **Library → Inspect source revision → Preview current parser** to see how an existing source would parse today. The preview displays exact character offsets and the IDs of any overlapping stored passages. A heading promoted into the scene label can have no corresponding body passage. Automatic repeat imports reuse the historical revision. To run comparisons on a fresh segmentation of the reference archive, use a separate Vault while the blind evaluation is open. [Measured parser audit](../../evaluation/README.md#archive-and-parser)

### Collector archive

For bulk imports, point the collector at your own directory with a compatible dataset manifest. See the [collector](../../src/core/collector.py).

The metadata identifies the story title, ID and full-text storage permission. An optional `family_id` groups related editions. The collector checks matching IDs, permissions, missing or duplicate parts, empty text and declared part counts when supplied. Reconciliation reports skipped entries and unlisted folders. Import commits each eligible work as a unit. [Collector implementation](../../src/core/collector.py)

Use a private archive containing `dataset_manifest.json`. The path below is an example outside the checkout. Replace it with your own directory and review the first command’s output before importing.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.core.collector "..\private-archive\Database"
.\.venv\Scripts\python.exe -X utf8 -m src.core.collector "..\private-archive\Database" --import-into "..\practice-vault"
```

The first command inspects the archive. The second writes eligible works to the chosen Vault. Keep the final test work separate from reference candidates and development labels.

## Observed audience data

Both importers require a UTF-8 CSV with the exact header order shown below. Choose **Import observed counts** to save it. A duplicate observation within one file rejects that import. Uploading the same observation in a later file replaces its saved counts.

**Scene retention** uses a passage ID from the specified revision. To track scene openings, use the first passage of each scene consistently. `advanced` must be between zero and `reached`. When nobody reached the passage, the continuation rate is undefined.

```csv
revision,passage,cohort,window,reached,advanced
```

**Release outcomes** use ISO calendar dates. The observation date must fall on or after release and no later than today. Counts must satisfy `0 ≤ completers ≤ starters`. Use the revision available before launch. For the historical baseline, select the cohort, metric and observation window in days. A later release needs completed earlier observations from at least two other families in that same group.

```csv
revision,family,cohort,metric,release,observed_through,starters,completers
```

For independently labeled passage and structural comparisons, use the evaluation contracts. [Research and evaluation methods](../../evaluation/methods/methods.md)

## Catalogue report JSON

**Results → Download analysis JSON** exports one saved comparison. Current reports use `version` 4, `algorithm` `staged-narrative-v15` and `display_order` `overall_desc`. Saved reports from earlier runs may omit fields. Check the run ID and reference scope before comparing results.

| Question | JSON fields |
| --- | --- |
| Which run and draft? | `saved_report` is the run ID in this Vault. `created_utc`, `query` and `query_revisions` identify the analysis time, draft title and selected part revisions. |
| Which method and references? | `model_key` and `model` identify the retrieval method and collection. `reference_scope` lists the reference works and revisions. `candidates_searched` and `skipped` describe coverage. |
| Where are the matches? | `ranked` lists the returned references. Each entry's `evidence` contains paired draft and archive citations with their quotations. |
| How did a title get selected? | `retrieval.candidates` records `hybrid_rank`, optional `neural_score`, `shortlist_rank` and `selected` for detailed comparison. `stage` and `display_rank` show the outcome. `retrieval.outside_pool` lists titles outside the shortlist. `ranked[].dimensions` holds comparison measures. Missing evidence stays null. |
| What should change first? | `editorial_summary` contains the prioritized roadmap, recurring transitions and distinctive beats. `editorial_brief` stores the local Ollama plan when requested. |
| Which findings need caution? | `ranked[].plot_evidence` holds the label, explicit cause and effect, possible role changes, opposing final actions and cautions. |
| What did the writing model see? | An optional `ranked[].scene_assessment` contains the two verified quote strings, the model's interpretation of those excerpts and its reason. It does not change ranking. |
| Which writing method ran? | When present, `ranked[].rewrite_prompt_version` starts at `editor-14` and changes to `scene-16` for successful Gemini generation. Check `rewrite_status` and any `gemini_failure` for fallback details. |
| What should the editor check? | Under `ranked[].suggestions[]`, `direction` and `continuation` describe an added beat where available. Review `review_notes` and `requires_revision`. When a local repair changes Gemini’s wording, `provider_replacement` retains the earlier proposal. |
| Which decisions recur? | `ranked[].decision_chain.matches` contains paired action excerpts. A null chain means insufficient support. Each source has a revision, passage, part and half-open Unicode range `[start, end)`. |
| How do episodes compare? | `originality.novelty_curve.nearest_episodes` maps draft episodes in reading order to their closest reference episodes in the detailed comparisons. |
| Where are the engagement indicators? | `engagement.scores` stores the nine manuscript means and `coverage` counts parts with evidence. `engagement.episodes[]` includes scene summaries, open questions, payoffs, suggestions and any saved ending proposal. A null score means insufficient evidence. [Scoring guide](../intelligence/engagement.md) |
| Did an edit affect the same parts? | When the scoring version and catalogue scope agree, `engagement.comparison.overall` lists original, revised and signed change values with the number of paired parts per measure. `engagement.comparison.episodes` lists matched parts. Older reports can omit the engagement section. |
| What changed on rescan? | `comparison_to_baseline` includes event overlap and chain counts. Matched pairs also include six `changes` with original, revised and signed differences. Ratios use 0–1 units and continuity is a count. A missing rank can mean that a work left the displayed results. |
| What did readers do? | `audience.observed` records whether the exported revisions have observations. If available, `episodes` and `scenes` hold current aggregates by cohort and window. Individual review text stays in the Vault. |
| What had the editor decided? | `editorial_decisions` includes decisions saved for this run by the time of download. A new analysis can have an empty list. |

The export includes manuscript excerpts. Keep the downloaded file intact when submitting raw outputs. [Export workflow](editor-guide.md#record-a-walkthrough-and-save-the-raw-output)
