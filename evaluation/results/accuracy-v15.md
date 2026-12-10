# NarrativeIQ v15 evaluation

[Per-query results](accuracy-v15.csv) · [Metrics and intervals](checks-v15.json) · [Previous study](../README.md#earlier-comparisons) · [Release review](../../docs/release/release-review.md)

**How often can an editor find a retelling without also seeing warnings about an unrelated plot?** The evaluation measures three different outcomes. A search may retrieve the right source, flag it for a full review, or identify only an opening arc before the two stories diverge.

## Design

We compared the previous engine and the revised engine using the same local embeddings, candidate pools and source passages within each experiment. Every query searched the entire pool. Hybrid reranking kept 20 candidates, compared 10 in detail and displayed five. The report writer checked citation offsets against the original passages. Labels were joined by opaque query ID after the predictions were saved.

- **Fresh check.** Eight new story families were written and sealed before changing the comparison code. Each supplied one reference plus a paraphrase, translation, same-topic negative and changed continuation. Each draft searched 33 references, including 25 earlier titles as distractors. None of the 32 queries appeared in the earlier set.
- **Regression check.** The 25 earlier families supplied 100 queries against 25 references. The previous results were known during development. This set measures changes on familiar cases.
- **Limits.** All labels are author-assigned. The fresh scripts contain seven short episodes. Eight negative searches give only 12.5 percentage points of resolution per case. Several fresh retellings preserve specific objects and actions, making them easier to retrieve. These results do not measure real audience behaviour or accuracy on full commercial dramas.

Each table includes English, Hindi, Marathi and Hinglish across five formats. The two models together produced 528 evaluation rows over 132 distinct queries. The two tables use different pools and are never averaged.

## How to read the tables

A full review requires the intended title to be visible with a full warning. An unrelated search counts once if **any** visible title carries a full or partial warning. A partial hit requires the right title with a partial label only. Precision counts every incorrect full flag, including extra flags issued alongside a correct match. F1 balances precision and recall. The JSON also gives separate counts by language, format and story length, plus family-level bootstrap intervals.

Targets were ≥90% top-three retrieval, ≥85% translated retrieval, ≥90% full review recall, ≤15% unrelated searches warned and ≥80% partial recall.

## Fresh results

| Model | Version | Top three | Translated top three | Full reviews | Unrelated searches warned | Correct partials | Full review precision | Full review F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniLM | v14 | 14/16 | 7/8 | 13/16 | 3/8 | 5/8 | 76.5% | 78.8% |
| MiniLM | v15 | 12/16 | 6/8 | 13/16 | 1/8 | 4/8 | 76.5% | 78.8% |
| BGE-M3 | v14 | 16/16 | 8/8 | 16/16 | 1/8 | 8/8 | 88.9% | 94.1% |
| BGE-M3 | v15 | 16/16 | 8/8 | 15/16 | 3/8 | 8/8 | 88.2% | 90.9% |

BGE-M3 ranked all 16 fresh retellings first and correctly labelled all eight partials. Unrelated searches with warnings rose from one to three. Full review recall fell by one case. MiniLM warned on fewer unrelated searches, but lost two top-three results and one partial match. This small experiment does **not** establish a general improvement in warning accuracy.

## Regression results

| Model | Version | Top three | Translated top three | Full reviews | Unrelated searches warned | Correct partials | Full review precision | Full review F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniLM | v14 | 37/50 | 17/25 | 28/50 | 12/25 | 9/25 | 30.1% | 39.2% |
| MiniLM | v15 | 41/50 | 19/25 | 35/50 | 9/25 | 12/25 | 59.3% | 64.2% |
| BGE-M3 | v14 | 46/50 | 21/25 | 38/50 | 17/25 | 15/25 | 35.5% | 48.4% |
| BGE-M3 | v15 | 48/50 | 23/25 | 40/50 | 4/25 | 18/25 | 78.4% | 79.2% |

On the original BGE-M3 negatives, 13 warnings disappeared and no new negative searches received one. The four remaining warnings give 16%, one case above the allowed maximum of three. Full reviews gained five true positives and lost three. Partial matches gained five and lost two. Translated top-three retrieval improved from 21 to 23 out of 25. On the five longer families, warnings on unrelated searches fell from 5/5 to 0/5, while full review hits fell from 5/10 to 3/10. Use a person to review the evidence when the script uses a repeating programme structure.

**Extra partial labels matter.** Across *all* queries, count an incorrect partial when the marked title is wrong or the intended source was labelled partial on a non-partial query. On the older set this count fell from 28 to 25 with BGE-M3 and rose from 32 to 51 with MiniLM. On the fresh set it rose from one to eight with BGE-M3 and five to 11 with MiniLM. The smaller unrelated-query rate alone would hide this problem.

## Comparison method

The [episode comparison](../../core/episode_alignment.py) checks the order of events. The [new checks](../../core/arc_evidence.py) compare aligned beats with other positions in both directions. A shared opening carries less weight when later choices diverge. A full review needs continuing support through the resolution. A partial review looks for a sustained opening followed by a drop across multiple episodes and anchors it to the two source texts. Repeated opening and closing passages can be excluded for short, passage-rich series of up to 64 episodes and 512 passages. The general ordering route remains available outside these bounds.

## Scene edits

The owner authorized four synthetic Gemini requests. Each used Gemini 3.5 Flash-Lite with the `scene-15` instructions, a single attempt and three requested options. Only the fixed draft and reference excerpts and task settings were sent. The account was identified as free-tier by the owner. The [provider pricing page](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.5-flash-lite) lists a free tier. The logs cannot establish billing.

| Language | Requested | Returned | Passed before repair | Result |
| --- | ---: | ---: | ---: | --- |
| English | 3 | 3 | 0 | The comparison cited both excerpts correctly. All three edits lost the protective action. |
| Hindi | 3 | 0 | 0 | Provider unavailable |
| Marathi | 3 | 0 | 0 | Provider unavailable |
| Hinglish | 3 | 0 | 0 | Provider unavailable |

**0/12 requested options passed** against a target of 9/12. Nine outputs were unavailable. This measures end-to-end delivery and cannot establish multilingual creative quality. On the same four scenes, the saved Ollama control passed 3/12. The two providers used different instructions at different times.

The local repair checks for a copied opening followed by a replacement that drops a protected action. It tests the new response after the intact scene, preserves the provider's text and reruns continuity and diversity checks. In a separate replay, the repair restored the missing action in all three returned edits. One passed the complete screen. Two still repeated a direction. No automatic approval or revision was made. These results are separate from the raw provider score.

## Verification

These counts belong to the v15 experiment. The [latest software checks](../../docs/release/release-review.md#portability-checks) include the editor changes and reorganized test suite. See the [v16 scene pilot](scene-edits-v16.md) for the later Gemini results.

- Windows with local models passed all 402 tests. Linux Docker with networking disabled passed 393 and skipped nine checks. Two need cached encoders, four need the tokenizer and three need the English spaCy pipeline. The runtime remained locked without credentials.
- Linux used existing Docker images with the current source supplied to the tests. A fresh Docker image build, hosted CI and macOS were outside this local run. [Forecasting measurements](../README.md#forecast-and-engagement) remain historical. The forecast was unchanged.

## Reproduce from a source checkout

Use the source checkout with the environment activated and both multilingual MiniLM and BGE-M3 installed. The commands create one private output folder under your home directory. Each split and encoder combination writes a separate JSON file.

```powershell
$out = Join-Path $HOME ("narrativeiq-study-" + [guid]::NewGuid())
$env:NARRATIVEIQ_LOCAL_ONLY = "1"
$env:HF_HUB_OFFLINE = "1"
$env:NARRATIVEIQ_TEST_MODEL = "1"

python -B -m scripts.studies.transfer_study "$out" --split independent --model bge_m3
python -B -m scripts.studies.transfer_study "$out" --split independent --model minilm
python -B -m scripts.studies.transfer_study "$out" --split final --model bge_m3
python -B -m scripts.studies.transfer_study "$out" --split final --model minilm
python -B -m unittest discover -s tests
```

The CLI calls the two pools `independent` and `final`. The second name refers to its original role in v14. The [fixture](../datasets/serials/independent-v15.json) is stored outside the reading library. The CSV permits recounting both engines without private data. The checkout contains the current engine. The earlier v14 columns are recorded observations for comparison. Use the supplied CSV to recount them. Live Gemini calls are excluded from these commands.
