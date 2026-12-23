# Limitations and score interpretation

Use the results to choose scenes for an editor to inspect. A match cannot establish copying, intent or likely viewer behavior. The [software checks](../release/release-review.md#portability-checks) measure whether the implementation works. The studies below measure specific tasks on named datasets.

| Output | Read it as | Evidence to inspect |
| --- | --- | --- |
| Passage or section similarity | Closeness under the selected wording or embedding method | Both source passages, encoder and selected revision IDs |
| Originality | Distinct wording or event signals relative to the chosen reference set | Catalogue scope and five-word sequence coverage |
| Character or event match | A proposed correspondence between roles, actions or outcomes | Speaker, agency, negation, sequence and reviewed quotations |
| Curiosity, tension and novelty indicators | Editorial signals calculated from text | The passage and the specific cue used |
| Audience measures | Counts or ratings from a defined participant group or release cohort | Recruitment, time window, denominator and missing responses |

## Guidance for changes

- Keep unavailable measurements distinguishable from measured zero. Describe component weights when introducing a composite.
- Record the revisions, model and candidate scope needed to reopen a finding. Label rule-based and generated suggestions with their method.
- Explain automatic Gemini editing before a dashboard comparison or rescan. Limit the request to the cited excerpts and action hints. Preserve the original text and require editor acceptance before saving a replacement.

## What the evaluations establish

The [comparison study](../../evaluation/results/accuracy-v15.md) counts searches and review flags. Translations of the same story share a plot, so the number of searches can exceed the number of independent story families. The [scene editing pilot](../../evaluation/results/scene-edits-v16.md) counts requested alternatives, including missing responses. Passing an automatic check still leaves creative quality for an editor to judge.

| Check | Result and limitation |
| --- | --- |
| Similarity on 25 regression families | BGE-M3 raised warnings on 4/25 unrelated searches. It flagged 40/50 full retellings and labelled 18/25 partials. MiniLM scored 9/25, 35/50 and 12/25 respectively. The study targets were at most 15% unrelated warnings, at least 90% full review recall and at least 80% partial recall. |
| Eight new families | BGE-M3 flagged 15/16 full retellings and 8/8 partials, with warnings on 3/8 unrelated queries. MiniLM flagged 13/16 and 4/8 with warnings on 1/8. The samples are small and author-labelled. Keep the two studies separate. |
| Gemini editing | The pilot requested three options in each of four languages. English and Hinglish returned six options that retained the original passage. Three passed the checks against a target of nine. Hindi and Marathi returned HTTP 503. Offline controls in all four languages establish application behavior only. |
| Forecasts and engagement | On 120 fresh short-story boundaries the forecast got three correct and the frequency baseline got seven. Curiosity and suspense indicators describe the text. Audience outcomes require reader observations. |

Independent editorial ratings, larger unseen families and measured reader behavior remain open research questions. A writer should check the cited material and the next episode before accepting a suggestion.

[Similarity study](../../evaluation/results/accuracy-v15.md) · [Scene editing study](../../evaluation/results/scene-edits-v16.md) · [Research methods](../../evaluation/methods/methods.md)

## Sharing the project

The [MIT licence](../../LICENSE) applies to original software within the [scope notice](../../NOTICE). Keep private Vaults, user drafts, model weights and credentials outside shared files.
