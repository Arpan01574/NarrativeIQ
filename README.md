<div align="center">
  <img src="src/interface/mark.svg" width="64" height="64" alt="">

# NarrativeIQ

  <p><strong>AI-assisted story comparison for short dramas, audio fiction and episodic series.</strong><br>
  Search the whole catalogue, see which decisions repeat and test a scene edit against the same stories.</p>
  <p>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-0.2.0-176755" alt="Version 0.2.0"></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.11 or newer"></a>
    <a href="app.py"><img src="https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B?logo=streamlit&amp;logoColor=white" alt="Streamlit 1.67.0"></a>
    <a href="#6-story-formats-and-languages"><img src="https://img.shields.io/badge/story%20formats-5-664399" alt="Five story formats"></a><br>
    <a href="src/core/compare.py"><img src="https://img.shields.io/badge/Sentence%20Transformers-6.3.0-3955A3" alt="Sentence Transformers 6.3.0"></a>
    <a href="src/core/compare.py"><img src="https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch on CPU"></a>
    <a href="#choose-an-encoder"><img src="https://img.shields.io/badge/Hugging%20Face-models-FFD21E?logo=huggingface&amp;logoColor=FFD21E" alt="Hugging Face models"></a>
    <a href="src/core/compare.py"><img src="https://img.shields.io/badge/Qdrant%20Client-1.20.0-B42352" alt="Qdrant Client 1.20.0"></a>
    <a href="src/core/vault.py"><img src="https://img.shields.io/badge/SQLite-FTS5-003B57?logo=sqlite&amp;logoColor=white" alt="SQLite with FTS5"></a><br>
    <a href="src/core/story_search.py"><img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&amp;logoColor=white" alt="NumPy"></a>
    <a href="src/core/plot_alignment.py"><img src="https://img.shields.io/badge/SciPy-154577?logo=scipy&amp;logoColor=white" alt="SciPy"></a>
    <a href="src/interface/plot_page.py"><img src="https://img.shields.io/badge/pandas-150458?logo=pandas&amp;logoColor=white" alt="pandas"></a>
    <a href="src/core/intelligence.py"><img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&amp;logoColor=white" alt="scikit-learn"></a><br>
    <a href="docs/guides/getting-started.md#optional-components"><img src="https://img.shields.io/badge/spaCy-optional-09A3D5?logo=spacy&amp;logoColor=white" alt="Optional spaCy event extraction"></a>
    <a href="#how-rewrite-suggestions-work"><img src="https://img.shields.io/badge/Gemini-scene%20edits-4285F4?logo=googlegemini&amp;logoColor=white" alt="Gemini for automatic scene edits"></a>
    <a href="docs/guides/getting-started.md#automatic-scene-edits"><img src="https://img.shields.io/badge/Ollama-local%20fallback-343434?logo=ollama&amp;logoColor=white" alt="Ollama local fallback"></a>
    <a href="docs/operations/local-pilot.md"><img src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&amp;logoColor=white" alt="Docker Compose deployment guide"></a>
  </p>
  <p>
    <a href="#1-the-problem">The problem</a> ·
    <a href="#demo-videos">Demo videos</a> ·
    <a href="#table-of-contents">Contents</a> ·
    <a href="#2-quick-start">Quick start</a> ·
    <a href="#7-how-narrativeiq-solves-it">How it works</a> ·
    <a href="#8-system-architecture">Architecture</a> ·
    <a href="#9-tech-stack-and-models">Tech stack</a> ·
    <a href="#11-benchmarks-and-verification">Benchmarks</a> ·
    <a href="#research-papers">Research papers</a>
  </p>
</div>

## 1. The problem

An editor can remember a great twist and still miss it in a new script. Change the setting, swap the leads and rewrite every line of dialogue, and the same story can look unfamiliar on the page.

**NarrativeIQ compares a draft with your back catalogue.** It ranks possible matches, puts the source passages side by side and lets you try a different decision in a scene. A rescan shows what changed against the same reference stories.

### Why it is hard

Imagine two pitches crossing an editor's desk six months apart. One is a corporate romance about the sale of an airport. The other is a royal succession drama about a missing seal.

Read the columns separately first. Then read across each row.

| Story element | The Last Flight | The Seventh Seal |
| --- | --- | --- |
| **Protagonist** | A billionaire works undercover as a baggage handler. | A princess takes a job as a seamstress. |
| **First meeting** | The airline CEO turns him away at the airport lounge. | A merchant refuses to let her inspect the coronation banners at a hotel. |
| **First reversal** | He produces a carbon copy of a missing invoice to clear the CEO. | She produces a tailor's sketch to clear the merchant of theft. |
| **Romance** | The CEO falls for the man she dismissed. | The merchant falls for the woman he turned away. |
| **Identity reveal** | At a shareholder meeting, he tells her he owns the airline. | At a winter gala, she tells him she belongs to the royal family. |
| **Family pressure** | His uncle threatens to disinherit him unless he sells the airport. | Her elder sister threatens to imprison the merchant unless she gives up the throne. |
| **Climax** | A dead director's signature proves the sale agreement was forged. | A reversed petal on the royal seal proves the abdication decree was forged. |
| **Ending** | He inherits control of the airline and earns the CEO's forgiveness. | She inherits the throne and reconciles with the merchant. |

The hidden identity is a familiar trope. The more revealing parallel is **what happens after the secret comes out**. A relative issues an ultimatum, a tiny flaw in a document breaks the scheme, and the lead wins both power and reconciliation. A viewer who knows one story has a good reason to anticipate the other's ending.

### The editorial bottleneck

A reviewer might search for “airport”, “airline” or “forged invoice” and never find the royal drama. Searching for every romance with a secret identity creates a different problem. The editor now has to read dozens of titles to find the one with the same payoff.

NarrativeIQ helps narrow that reading list. The editor can ask **which decisions repeat, where they occur, and which one would change the ending if rewritten**.

### What the software found

We compared The Last Flight and The Seventh Seal locally using multilingual MiniLM.

| Check | Observed result |
| --- | --- |
| Full passage scan at the default thresholds | **0** passage pairs flagged |
| Mean similarity across corresponding sections | **0.294** cosine |
| Aligned events | **9** paired actions |
| Stricter decision chain | **8** paired actions |
| Source check | **18 of 18** cited excerpts matched the original text at their recorded offsets |
| First edit point | The princess's disclosure at the winter gala |

No individual passage pair crossed a threshold. Across the two stories, the nine aligned events follow this sequence.

> Conceal identity → Reject → Protect → Fall in love → Reveal status → Threaten → Expose forgery → Inherit → Reconcile

The [broader evaluation](#11-benchmarks-and-verification) includes cases the system missed.

## Demo videos

Follow a 50-episode draft through comparison, editing and a rescan. The [recorded session](docs/guides/walkthrough.md) used a Library of 100 works. A fresh installation starts empty. [Run the built-in example](#try-a-comparison) or [import your own stories](#build-the-reference-catalogue) to follow the workflow. The [editor guide](docs/guides/editor-guide.md) covers the current controls.

### 1. Search the whole library

**2:06** · Select an episode folder, check the reading order and choose multilingual MiniLM. At **1:20**, see why the closest match ranks first and how to tell whether the two plots actually repeat.

https://github.com/user-attachments/assets/e759a2d3-9fba-4fd1-9440-1c6f9296aff0

### 2. Review Gemini suggestions and rescan

**2:50** · At **0:31**, see the two excerpts Gemini compares. All three suggestions trigger review warnings. At **1:21**, the editor revises the scene, checks continuity and rescans against the same references.

https://github.com/user-attachments/assets/c2b95abc-b079-4560-b2d1-9222089195bd

### 3. Trace a character through the timeline

**2:06** · Follow a character back to the source passages. At **1:01**, compare a confrontation in episode 12 with the ending in episode 50. See where the script supplies enough evidence to estimate predictability.

https://github.com/user-attachments/assets/5e21089c-d461-4d54-bc03-a9c10fa2a28a

---

## Table of contents

| For editors and writers | For developers | For reviewers |
| --- | --- | --- |
| [1. The problem](#1-the-problem) | [7. How NarrativeIQ solves it](#7-how-narrativeiq-solves-it) | [11. Benchmarks and verification](#11-benchmarks-and-verification) |
| [2. Quick start](#2-quick-start) | [8. System architecture](#8-system-architecture) | [12. Limitations and privacy](#12-limitations-and-privacy) |
| [3. Review your own script](#3-review-your-own-script) | [9. Tech stack and models](#9-tech-stack-and-models) | [13. Development and testing](#13-development-and-testing) |
| [4. Read a match and test an edit](#4-read-a-match-and-test-an-edit) | [10. Command line](#10-command-line) | [14. Contributing and references](#14-contributing-and-references) |
| [5. Features and audience insights](#5-features-and-audience-insights) | [Project structure](#project-structure) | [Evaluation methods](evaluation/methods/methods.md) |
| [6. Story formats and languages](#6-story-formats-and-languages) | [Storage and backups](docs/operations/operations.md) | [Reader study guide](evaluation/methods/reader-pilot.md) |

## 2. Quick start

NarrativeIQ runs on your computer. You need **Python 3.11 or newer**, SQLite with FTS5 and internet access for installation. A CPU is enough for the example. You can start with word counts and event rules, then add a local embedding model.

### Get the project

Open a terminal in the folder containing `pyproject.toml`. Skip cloning if you already have the source.

```bash
git clone https://github.com/Arpan01574/NarrativeIQ.git
cd NarrativeIQ
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -B app.py --local-only
```

### macOS and Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -B app.py --local-only
```

Open [NarrativeIQ on port 8504](http://127.0.0.1:8504) when Streamlit starts. The [root launcher](app.py) uses the checkout’s `.venv` if it exists. See [port and storage settings](docs/operations/operations.md#streamlit-configuration) to run a second instance with a separate Vault.

### Try a comparison

> [!IMPORTANT]
> These launch commands keep the dashboard on this computer and disable Gemini, even with a saved API key. Use an installed Ollama model for generated edits or follow the built-in writing prompts. To enable Gemini, review [what gets sent and how to track costs](docs/guides/getting-started.md#automatic-scene-edits) before launching without `--local-only`.

**Start your library.** Open **Library → Import text** and add a reference story you have permission to use. Repeat for other titles. Under **New story**, upload a different draft and select **Analyse story**. Leave filters empty to search every eligible reference.

**For a quick tour**, open **New story → Try an example** and select **Run example comparison**. This demonstration uses three sample references and keeps them separate from your library.

### Enable semantic matching

To use multilingual MiniLM, stop the app, install the encoder once and restart. The model runs locally after download.

```powershell
.\.venv\Scripts\python.exe -B -m src.scripts.setup.download_models multilingual
.\.venv\Scripts\python.exe -B app.py --local-only
```

For macOS and Linux, substitute `.venv/bin/python` for `.\.venv\Scripts\python.exe` in the remaining examples. [Setup guide](docs/guides/getting-started.md) · [Other encoders](#choose-an-encoder)

## 3. Review your own script

### One draft against the whole library

For example, if you import 100 eligible stories, the default search works in four steps.

| Stage | Stories | What happens |
| --- | ---: | --- |
| Search | 100 | Compare the draft with every eligible reference using story sections, wording and event patterns. |
| Shortlist | 20 | Keep promising matches, including stories with similar decisions in different settings. |
| Compare in depth | 10 | Check scenes, event order, character relationships and endings. |
| Show results | 5 | Rank the closest stories. Select one to read its evidence next to your draft. |

Open **Results → How the shortlist was selected** to see the counts for your draft. **Closest stories** controls how many results you see. Selecting titles or a genre under **Advanced comparison settings** narrows the search itself. Small libraries can return fewer matches.

**What do the scores mean?** explains each score. A similarity score of 80% does not mean that 80% of the manuscript was copied. **Rank** orders the selected finalists by overall overlap. **Priority** identifies the matches most worth reviewing for a possible edit.

### Build the reference catalogue

Your Library starts empty. Import references under separate titles and keep episodes of one series in reading order. For a new draft, you can upload a folder like this.

```text
My series/
├── Episode 01.txt
├── Episode 02.txt
└── Episode 03.txt
```

**The library grows after a completed comparison.** A saved submission becomes a reference for the next new title. Rescanning an edit keeps the original reference set.

For a large catalogue, open **Library → Prepare the catalogue for faster comparisons**. Select the encoder you plan to use and click **Prepare catalogue**. This builds the local index and reusable summaries without creating a draft or sending a manuscript to a writing service. Run it again after imports or corrections.

### Submit a draft

<details>
<summary>Preview a 50-episode folder upload</summary>

</details>

1. Open **New story**. Paste text, upload a TXT or DOCX file, or supply a folder or ZIP of episodes.
2. Check the draft title. Use a name distinct from your references. For one long manuscript, choose **Split one manuscript into episodes** and inspect the boundaries.
3. Leave **Story format** on **Auto** or choose a format. Select the language separately. Check the model selection, especially for Roman-script Hindi or a mixed-language library.
4. Leave the reference selection empty to search the eligible catalogue. Use **Advanced comparison settings** to narrow the search.
5. Select **Analyse story** to review the result immediately. For a long comparison, choose **Run in background**. Return to **New story → Background comparisons**, select **Refresh comparisons** and then **Open saved result**. [Progress, cancellation and recovery](docs/operations/operations.md#background-comparisons)

### Which matches deserve an edit?

Start with **Priority 1** in the **Review** column when it appears. Under **Inspect a reference**, choose a story and open **Compare scenes**. Look for the decisions and consequences that repeat. **Try an edit** shows the suggested changes for the selected story.

| Result | What the editor should check |
| --- | --- |
| **Shared sequence** | Read the paired actions in order. Does the same character make the same costly decision? |
| **Shared cause and effect** | Read the clauses linked by words such as “because” or “इसलिए”. Check whether the same problem drives the same response. |
| **Mixed evidence** | Inspect the warning and citations. An opposite ending, changed character roles, a denial or a flashback can change the interpretation. |
| **Passages to review** | Look for wording or scene overlap. The search has too little structural evidence to infer a repeated plot. |

For example, “The witness fled because the mayor threatened her” and “The judge threatened the clerk, so the clerk fled” describe the same direction of influence. “The clerk fled. The judge threatened her” gives an order but leaves the reason open.

**Working with screenplays or subtitles?** Library imports also handle Fountain, Final Draft XML, SRT, VTT, CSV and JSON records. See [file formats and schemas](docs/guides/data-formats.md).

## 4. Read a match and test an edit

### Key terms

| Term | Meaning in NarrativeIQ |
| --- | --- |
| **Work / part** | A title and one of its episodes, chapters or script files. A short story can have one part. |
| **Revision** | A saved version of a part. Source citations stay attached to that version after an edit. |
| **Passage** | A span of extracted text with start and end character offsets. It can carry scene, speaker and timing information. |
| **Vault** | The local SQLite database holding manuscripts, passage locations, reviews, revisions and reports. |
| **Catalogue** | The reference works eligible for the current search. |
| **Event cue** | A possible action such as a rejection or rescue. The extractor records who acted, when identifiable, and whether the action is affirmed, denied or uncertain. |
| **Decision chain** | Actions aligned in reading order across two works. A supported chain needs at least three distinct action types in separate clauses. |

### What the editor sees

The report lets the editor read the two source passages that support each action. Here are two pairs from the scripts above.

| Action | Draft · The Seventh Seal | Reference · The Last Flight |
| --- | --- | --- |
| Reveal | “At the winter gala she disclosed her rank.” | “At the shareholders' meeting he revealed his identity.” |
| Threat | “Her elder sister threatened to have the merchant imprisoned unless the princess renounced her claim by sunrise.” | “His uncle threatened to cut him out of the family trust unless he sold the airport by midnight.” |

The threat targets a loved one in one story and a fortune in the other. That difference gives the writer a choice. Would the princess still want the throne if saving the merchant meant giving it up?

### How rewrite suggestions work

1. **Find an edit point.** The local comparison looks for repeated decisions, a similar dialogue exchange, a choice made under similar pressure or shared wording. It favors a reveal or discovery, then a major decision with consequences in later parts. A high text score alone cannot trigger a rewrite.
2. **Compare three directions.** For a complete plot scene up to 2,400 characters, Gemini suggests three ways to continue from the same decision. Shift control to another character, show what the decision costs or leave two incompatible choices open. The app keeps the original passage and shows the new lines separately. A wording edit requests a rephrasing. For an order-only match, verify the connection before requesting edits.
3. **Check the proposed text.** In **Recommendations**, compare both sources, edit the replacement and click **Check proposed edit**. Review earlier character facts, later choices, repeated wording and alternatives that read too similarly. The preview leaves the manuscript unchanged.
4. **Review the whole draft.** The revision plan highlights up to three supported matches. Look for event pairs shared by several titles, distinctive turns worth keeping and opportunities to change a predictable next event. **Write a combined plan with local Ollama** generates a brief covering character motivation, a twist, an episode hook and a continuity question.
5. **Decide and rescan.** Accepting saves a new revision. Rescan to compare ordered events, character ties, next-event frequency, distinctive wording, open questions and continuity flags against the original. You can reject a proposal or request three edits for another reference. Reopening a saved report makes no new API request.

For changes across episodes, expand **Revise several scenes together**. Select distinct passages and check every replacement before saving. Conflicting or stale edits stop the whole save. A rescan compares the same reference versions and highlights distinctive choices that may have disappeared. Treat a new fact, an invented name or an unexplained change of intent as a reason to revise the option.

NarrativeIQ rejects incomplete or duplicate alternatives, unchanged text and new runs of eight words copied from the reference. Local checks flag possible borrowed names, changes to a character mentioned later and near-identical suggestions. A warning is a reason to reread the scene. These checks cannot verify every fact in a series.

If Gemini is disabled, unavailable or returns incomplete, duplicate or unchanged text, the app tries an installed local Ollama model. If neither generates usable edits, the original rule-based prompts remain available for manual editing. The dashboard identifies the source of each suggestion. [Generation code](src/engine/reporting.py) · [Provider selection and revision handling](src/core/intelligence.py)

### Test a different decision

Suppose the writer changes the gala scene in The Seventh Seal so the princess leaves before revealing her identity.

> At the winter gala she gave the merchant her place at the high table and left through the kitchen.

In a local comparison against The Last Flight, the edit changed two measures.

| Measure | Original | Revised |
| --- | ---: | ---: |
| Aligned events | 9 | 8 |
| Mean section cosine with multilingual MiniLM | 0.294 | 0.292 |

**The edit creates a continuity problem.** In the next sentence the merchant still bows to the princess as protocol demands. If she left before disclosing her rank, how did he recognize her? The writer could let him notice the royal seal on her invitation, making him responsible for keeping her secret.

### How to read the numbers

The event-overlap percentage can change with language settings. For example, the optional English spaCy pipeline can add verb cues to the event list. Record the language and extraction settings alongside scores when comparing runs.

| Report field | What it measures | How to use it |
| --- | --- | --- |
| Section similarity | Mean cosine across up to four corresponding sections, using the selected text representation. Cosine ranges from −1 to 1. | Check for matching language, situations or topics. Compare scores within the same model and search scope. |
| Ordered event overlap | Twice the aligned event count divided by the total event count across both stories. | Inspect the actions. A single common trope can produce a high ratio in a short script. |
| Actions in chain | The number of supported actions aligned in sequence, allowing small gaps. | Compare the actors, motives and consequences in the original passages. |
| Episode distance | One minus the nearest episode cosine, clipped to 0–1, among the detailed comparisons. | A low value identifies an episode worth reading beside its closest reference. |
| Unseen wording | Distinct five-word sequences in the draft absent from the searched references. | Check which wording is new within this catalogue. Plot originality needs a separate reading. |

> [!IMPORTANT]
> A cosine of 0.86 describes vector similarity. It cannot tell you what percentage of a plot was copied. A first-place result can occur even when every reference is unrelated.

## 5. Features and audience insights

### Core features

| Feature | What an editor can do | Workspace |
| --- | --- | --- |
| **Catalogue search** | Compare a submission against all eligible references or narrow the search to a genre or selected titles. | New story |
| **Semantic comparison** | Find passages describing similar situations with different wording, including comparisons across languages. | Results · Compare |
| **Wording reuse** | Inspect repeated word sequences separately from semantic scores. | More tools → Compare |
| **Plot structure** | Follow shared actions in order, inspect gaps and check evidence that contradicts the proposed match. | Results · Plot events |
| **Source citations** | Trace a quotation to the work, part, revision, passage and character offsets in the extracted text. | Results · Library |
| **Episode comparison** | Find the closest reference episode for each draft episode among the detailed comparisons. | Originality |
| **Rewrite and rescan** | Review alternatives, accept a new revision and compare it with the original against fixed reference versions. | Recommendations |
| **Editorial history** | Reopen a saved analysis and download its evidence, scores, decisions and available aggregate observations. | Results → Download analysis JSON |
| **Offline comparison** | Run catalogue or two-file comparisons locally. Use `--model wording` without downloaded weights. | [Command line](#10-command-line) |

### Engagement indicators from the script

In **Timeline → Characters in this draft**, select a name to see the speaker labels, action mentions and original passages behind the count. The dashboard groups differences in capitalization and preserves distinct names.

Suppose a courier spots a forged royal seal in episode one. The princess learns the truth in episode three. What keeps that question alive for two episodes? Run a new analysis and open **Timeline → Engagement review** to inspect the clues, the reveal and the passages in between.

| Indicator | What the app looks for | What to check |
| --- | --- | --- |
| **Next-event familiarity** | How often at least two reference titles follow a similar setup with the observed action | Could the courier make a less familiar choice? |
| **Curiosity and suspense** | Open questions, linked clues, who knows a fact, conflict, stakes and deadlines | What does the princess risk by waiting? |
| **Emotion and character** | Emotion words, mixed feelings, goals, vulnerabilities and actions | Does the character make a choice that shows what matters to her? |
| **Distinctive wording** | Five-word sequences absent from the catalogue | Is the language new even if the plot is familiar? |
| **Repetition and potential stopping points** | Repeated confrontations, recaps, familiar decisions and quiet endings | Does the second confrontation change anything? |
| **Ending hook** | Questions and tension in the closing lines | Does the following episode pay off the promise? |

Select an episode, inspect the source passages and open **Try a different ending**. Write a change yourself or ask local Ollama for a proposal. Save a revision and rescan to compare nine indicators in **Results → Original vs revised engagement cues**. The [scoring guide](docs/intelligence/engagement.md) explains the formulas, missing values and three adjustable editorial profiles.

### Audience analytics from observed data

**Try it without reader data.** Open **More tools → Audience → Synthetic demo** to compare two openings, inspect simulated choices and explore forecasts for six fictional releases. Everything runs in memory. The examples stay separate from your Vault.

For real observations, **More tools → Audience** links measurements to the exact revision, audience group and observation window.

To compare two versions, open **Studies**, include earlier revisions and select the original followed by its rewrite. The editor can compare continuation choices and correct predictions, including counts and 95% intervals. The [reader pilot guide](evaluation/methods/reader-pilot.md) explains assignments, grading and missing responses.

| Data supplied | What becomes measurable |
| --- | --- |
| Responses before a reveal | Prediction accuracy, curiosity, optional suspense and the choice to continue |
| Reader and episode records | Number of readers, completion, drop-off, time spent, replays and ratings |
| Scene continuation counts | How many people reached a passage and how many continued |
| Historical release outcomes | Estimates based on earlier story families, with errors measured on later releases |

A script alone cannot establish audience enjoyment, dopamine release, reflexes or future retention. To test whether the gala rewrite helps, randomly assign consenting readers to one version, ask what they expect next and measure how many continue. Keep the prediction and continuation results separate.

[Audience file formats](docs/guides/data-formats.md#observed-audience-data) · [Reader pilot](evaluation/methods/reader-pilot.md) · [Report fields](docs/guides/data-formats.md#catalogue-report-json)

## 6. Story formats and languages

### Which format should I choose?

Start with **Auto**. It looks at each file for scene headings, speech, timestamps and narration. When the preview disagrees with the manuscript, choose a format yourself. Any format can contain a single story or a series, in any supported language.

| Format | Choose it for | Try it in **New story → Try an example** |
| --- | --- | --- |
| **Screenplay** | Scenes, action and dialogue, with or without timing | The night shift · The cable car |
| **Audio Script** | Spoken narration, sound effects and music | The missing track |
| **Prose** | Paragraphs, chapters and complete stories | The hotel porter · The second lifeboat · Dust road · The borrowed badge |
| **Dialogue or Transcript** | Named speakers, theatre scripts and subtitles | Opening night |
| **Mixed Script** | Narration, scene directions and dialogue in the same work | The last edition |

For example, a Hinglish story told in paragraphs is **Prose**. Choose **Hinglish / mixed** for its language. For a 14-episode drama with voice-over and scene directions, choose **Mixed Script** and supply one numbered file per episode.

### Practice exercises

Use **New story → Explore 180 short comparison exercises** to try the separate [multilingual benchmark](evaluation/methods/story-cases.md). Compare two three-beat plots, reveal the intended relationship or search 18 sample references. These exercises stay outside the personal library.

### Language coverage

| Language | Stories | Practical guidance |
| --- | ---: | --- |
| English | 42 | English MiniLM is an option for an English-only library. |
| Hindi | 37 | Use a multilingual encoder. Check names, negations and indirect dialogue. |
| Hinglish / mixed | 15 | Select the mixed-language setting for Roman-script Hindi. |
| Marathi | 6 | Choose Marathi explicitly. Hindi and Marathi share the Devanagari script. |

An encoder can find related passages even when the event rules miss a character or motive. Check the excerpts when a match crosses languages. [Language evaluations](evaluation/fixtures/README.md#hinglish-retrieval) · [Archive description](evaluation/README.md#archive-and-parser)

## 7. How NarrativeIQ solves it

There are two ways to compare stories. **New story** asks which works deserve a closer read. **More tools → Compare** asks which individual passages cross a match threshold.

### Two signals for passage matching

Choose **More tools → Compare → Semantic + wording**. Select the works or passages, enable **Use multilingual semantic model**, then click **Create full comparison → Run or resume scan**. The scan checks eligible pairs using two independent signals.

| Signal | Calculation | Default rule for saving a finding |
| --- | --- | --- |
| **Semantic similarity** | Cosine similarity between normalized passage embeddings from a local MiniLM encoder | Score **≥ 0.65**. The editor can adjust this threshold. |
| **Lexical overlap** | Jaccard similarity of sets of consecutive three-word sequences after case normalization. For shorter passages, the sequence uses the available words. | Score **≥ 0.50**. The wording threshold is fixed. |

A pair qualifies when **either** signal meets its threshold. In **Wording only** mode, the scan uses just the lexical rule. For example, if two passages share three distinct word sequences out of six distinct sequences in their union, their score is **3 ÷ 6 = 0.50**. That qualifies even if their semantic score is lower than 0.65.

When a scan finds matching passages, **Show ordered passage matches** traces a longest sequence of those passages in source order. The [catalogue search](src/core/intelligence.py) separately aligns **actions**, so it can still find a shared plot when the [full passage scan](src/core/compare.py) returns zero matches.

### Stage 1 · Search the catalogue

1. **Parse and preserve the text.** The importer stores a version of each episode, extracts passages and keeps their locations in the source text.
2. **Compare corresponding sections.** The app divides each work into up to four successive sections. It compares the opening with the opening, and so on. For short synopses, multilingual encoders also compare groups of sentences. Wording mode uses hashed word counts.
3. **Look for repeated decisions.** The app checks adjacent event pairs and longer sequences across the eligible references. This gives a differently worded retelling a route into the shortlist.
4. **Shortlist 20 stories.** Combine text rank, shared five-word sequences, adjacent events, decision chains and patterns of pressure, choice and outcome. Each title gets one slot.
5. **Rerank and compare 10.** Hybrid search checks whether recurring characters keep consistent roles when names change. Experimental BGE reranking reads selected excerpts together. [Local tests](evaluation/README.md#staged-retrieval) favored hybrid search for speed and retrieval.
6. **Show the five finalists.** Sort the selected titles by overall overlap, highest first. Ties keep the retrieval order. Missing scores come last. Plot evidence determines the separate review priority. Five related titles can appear without a single repeated-plot finding.

These are the default limits. Smaller catalogues use the available titles. A rescan checks former top results against the same reference revisions even if they fall outside the new shortlist.

### Stage 2 · Compare the evidence

For comparable series with at least six parts, the [episode comparison](src/core/episode_alignment.py) checks how well the match holds up across the story. A shared opening followed by unrelated decisions weakens the evidence. The [scene checks](src/core/scene_evidence.py) also look for changing roles, explicit goals, consequences and contradictory actions. An inferred motive remains a hypothesis.

A decision chain needs at least three distinct supported action types in separate clauses. The alignment can skip up to two intervening actions per side at each step. Gaps and limited coverage reduce its score.

For example, “The princess protected the merchant” and “The princess never protected the merchant” share most of their words. The second statement denies the act. Inspect **Evidence for the structural ranking** to see contradictions and the source text.

The final order combines the text rank, evidence from consecutive actions and the strength of the decision chain. Reviewed event cards can refine the result. The editor checks whether the motives and consequences also agree.

**What if the dialogue is completely different?** Imagine that a courier demands an envelope, a clerk refuses, and the courier reveals that she owns the company. In another script a stranger asks to open a safe, the guard refuses, and the stranger gives his real name. The system can recognize a request, refusal and disclosure by the same two speaking roles. If the guard discloses his own identity instead, the last speaker has changed. Inspect the cited lines to decide whether the two choices have the same effect.

**What if only the topic matches?** The results keep related stories visible. The plot-review flag prioritizes stronger evidence, such as linked decisions, a distinctive pressure and response, or an ordered match that also carries through to the ending. The order check compares the original arrangement with every different arrangement of three or four sections. Use the source passages to check for a different motive, resolution or timeline.

### Ranking details

- In mixed catalogues with at least three Latin-script and three Devanagari-script references, the [ranking code](src/core/catalogue_ranking.py) estimates how similar unrelated titles typically look in each script. It adjusts the order while keeping the raw scores visible. Very close section matches at 0.90 or above retain priority.
- The [cast comparison](src/core/story_structure.py) checks who acts, who is affected and how their roles change. A matching pair of [linked decisions](src/core/plot_dynamics.py) across parts adds 1/1,220 to the ranking score when there are no cautions. The report marks the motive as a hypothesis and shows the source scenes.
- A matched pressure, choice and later outcome, or a three-turn exchange with the same speaker roles, can add a rarity bonus of up to 1/122. Only the rarest matching pattern counts. A pattern found in every reference gets no bonus.
- The [reciprocal rank fusion](https://research.google/pubs/reciprocal-rank-fusion-outperforms-condorcet-and-individual-rank-learning-methods/) step combines text and event ranks with a smoothing constant of 60. If there is no supported consecutive pair, the text rank supplies both terms.
- Event pairs shared by many reference titles carry less weight. An aligned decision chain adds its coverage and density score divided by 122. A caution halves the chain contribution. A shared explicit cause and effect adds 1/610 when there are no cautions.
- When both titles carry the romance genre, the default 1.4 weight gives supported adjacent actions an extra contribution. The displayed event overlap stays unweighted.
- Reviewed comparisons can reorder candidates within the reviewed positions. Saved reports retain the model, original revisions and reference scope.

[Ranking implementation](src/core/intelligence.py) · [Decision alignment](src/core/decision_chain.py) · [Reviewed events](src/core/plot_alignment.py) · [Scoring details](docs/architecture/architecture.md#ranking-and-revision-evidence)

## 8. System architecture

The dashboard and CLI share the same local comparison engine. The dashboard adds the rewrite and review steps. Only the Gemini branch of this editing workflow sends text to a hosted model.

```mermaid
flowchart TD
    A["Draft and reference stories"] --> B["Parse files, split episodes and record source offsets"]
    B --> V[("SQLite Vault")]
    V --> S["Semantic search<br/>Sentence Transformers"]
    S <--> Q[("Local Qdrant index")]
    V --> W["Wording analysis<br/>Word counts and shared sequences"]
    V --> E["Event extraction<br/>Actions, participants and polarity"]
    S --> A1["Compare episode progression where available"]
    A1 --> R["Shortlist up to 20 stories"]
    W --> R
    E --> R
    R --> P["Rerank by recurring roles or experimental BGE"]
    P --> D["Compare up to 10 stories in depth"]
    D --> C["Check who acted, later effects and conflicting evidence"]
    C --> U["Five closest stories and up to three editorial priorities"]
    D -->|One eligible finding| G["Gemini scene edits"]
    G -->|Validated alternatives| U
    G -->|Unavailable or invalid| F["Local Ollama or editing prompts"]
    F --> U
    V --> T["Timeline and text signals"]
    T --> U
    O["Observed reader and scene data"] -->|Match by revision| U
    U --> K["Check proposed edits together for continuity and lost choices"]
    K -->|Editor accepts| N["Save a revision and rescan pinned references"]
    N --> V
    U --> J["Export analysis JSON"]
```

### Data stores

| Default location | Purpose |
| --- | --- |
| `data/vault.sqlite` | Story revisions, source passages, SQLite FTS5 search, reviewed events, editorial decisions and saved reports |
| `data/qdrant/` | English MiniLM passage vectors |
| `data/qdrant_multilingual/` | Multilingual MiniLM passage vectors |
| `data/qdrant_bge_m3/` | BGE-M3 passage vectors |
| `data/qdrant_e5_large/` | Multilingual E5 large passage vectors |
| `models/` | Downloaded model weights and tokenizer files |

The local Vault stores your imported texts, submitted revisions, reports and review decisions. [Back up your work](docs/operations/operations.md#back-up-and-restore) before changing computers.

### Project structure

Run [`python app.py --local-only`](#try-a-comparison) to open the Streamlit dashboard. Choose **New story → Try an example** to compare a draft with three sample stories.

```text
NarrativeIQ/
├── app.py                     Streamlit dashboard and local launcher
├── src/
│   ├── interface/             Library, comparison views and scene editor
│   ├── core/                  Story imports, Vault search and revision history
│   ├── engine/                Character, event, plot and scene analysis
│   ├── commands/              Command-line story comparison
│   ├── scripts/               Model setup, catalogue imports and benchmark runs
│   └── tests/                 Unit, integration and regression checks
├── evaluation/
│   ├── datasets/, fixtures/   Story collections and reference cases
│   ├── methods/               Scoring rules and reviewer instructions
│   └── results/               Retrieval scores and scene editing studies
├── data/, models/             Vault storage and local model setup guides
├── docs/
│   ├── README.md              Documentation index
│   ├── guides/                Story formats, setup and editor walkthrough
│   ├── architecture/          System design and code map
│   ├── intelligence/          Engagement indicators and reader studies
│   ├── academic/              Presentation notes and research limitations
│   ├── operations/, release/  Deployment, backups and portability checks
│   └── assets/                Three demo videos and dashboard screenshots
├── .github/workflows/         Windows, Linux and Docker checks
├── .streamlit/                Dashboard theme and server settings
├── .vscode/                   Optional editor and launch settings
├── .env.example               Optional model and provider settings
├── Dockerfile, compose.yaml   Container build and local deployment
├── pyproject.toml             Dependencies, package data and CLI commands
├── CONTRIBUTING.md            Development setup and submission checks
├── LICENSE, NOTICE            License terms and distribution exclusions
└── README.md                  Setup, examples and benchmark highlights
```

**Follow one draft** · [Import a story](src/core/manuscript_upload.py) → [Find similar passages](src/core/story_search.py) → [Compare decisions](src/core/decision_chain.py) → [Review an edit](src/core/editorial.py)

[Editor guide](docs/guides/editor-guide.md) · [Code map](docs/architecture/architecture.md#code-map) · [Benchmark results](evaluation/README.md) · [Run a study](src/scripts/README.md) · [Documentation](docs/README.md)

**Project files** · [Dependencies](pyproject.toml) · [Security and editor access](docs/operations/operations.md#editor-access-on-one-computer) · [Contributing](CONTRIBUTING.md) · [License](LICENSE) · [Notice](NOTICE)

The repository includes [storage instructions](data/README.md) and a [model setup guide](models/README.md). Manuscripts, the SQLite Vault, Qdrant indexes, downloaded weights and private `.env` settings stay local.

**Moving to another computer**

| What to take | What to do |
| --- | --- |
| Project source | Install from this checkout and import your own reference stories. |
| Personal work | Transfer a [Vault backup](data/README.md#select-and-protect-storage) privately if you want previous reports, new stories and edits. A fresh Vault starts empty. |
| Local setup | Recreate `.venv`, install dependencies and download only the models you use. Configure credentials privately if needed. Vector indexes can be rebuilt. |

[Moving to another computer](docs/release/release-review.md#portability-checks)

### Follow one submission through the code

| Step | Where to look |
| --- | --- |
| Read the upload and split episodes | [Manuscript upload](src/core/manuscript_upload.py) · [Parser](src/core/parser.py) · [Vault](src/core/vault.py) |
| Retrieve stories and build the report | [Catalogue analysis](src/core/intelligence.py) · [Section search](src/core/story_search.py) · [Embedding index](src/core/compare.py) |
| Inspect actions and structure | [Narrative extraction](src/core/narrative.py) · [Decision chain](src/core/decision_chain.py) · [Plot structure](src/core/story_structure.py) |
| Inspect the dashboard and edit a scene | [Streamlit workspace](src/interface/input_page.py) · [Editorial services](src/core/editorial.py) |
| Compare text signals with observations | [Episode signals](src/core/story_signals.py) · [Engagement review](src/core/engagement_review.py) · [Audience data](src/core/audience.py) · [Forecasts](src/core/forecast.py) |

## 9. Tech stack and models

| Component | Technology | Version or requirement | What it does |
| --- | --- | --- | --- |
| Runtime | Python | 3.11+ | Runs the dashboard, CLI and evaluation scripts |
| Dashboard | Streamlit | 1.67.0 | Imports, visualizations, evidence review and editing |
| Private deployment | [Docker Compose](docs/operations/local-pilot.md) | Linux containers | Starts a local workspace with access controls, persistent storage and a health check |
| Local storage | SQLite + FTS5 | Python standard library with FTS5 | Stores revisions, indexed text, decisions and reports |
| Vector index | Qdrant Client | 1.20.0 | Stores and retrieves local passage embeddings per encoder |
| Embeddings | Sentence Transformers · PyTorch | Sentence Transformers 6.3.0 | Encodes passages on CPU for semantic comparison |
| Word features | scikit-learn | ≥1.6, <2 | Builds normalized hashed word-count vectors for wording mode |
| Numerical analysis | NumPy · SciPy | NumPy ≥1.25, <3 · SciPy ≥1.11, <2 | Computes vector scores and optimal character assignments |
| Tables and graphs | pandas · NetworkX | pandas ≥2, <4 · NetworkX ≥3 | Displays episode data and compares character relationships |
| Document input | python-docx | ≥1.1, <2 | Extracts manuscript text from Word documents |
| English language parsing | spaCy · `en_core_web_sm` | Optional spaCy ≥3.8, <4 | Adds subject, verb and object cues to English passages |
| Event alignment | Python · [decision chain](src/core/decision_chain.py) | Project implementation | Aligns actions in reading order and penalizes skipped actions |
| Writing assistance | Gemini · Ollama | `google-genai` ≥2.30.1 · local Ollama service | Generates editable scene alternatives with a local fallback |
| Experimental reranking | [BGE reranker](src/core/reranking.py) | `BAAI/bge-reranker-v2-m3` | Scores selected draft and reference excerpts together on CPU |
| Installed commands | `narrativeiq` · `narrativeiq-ui` | Package 0.2.0 | Runs the CLI or starts the dashboard |

### Choose an encoder

Start with **multilingual MiniLM** for a mixed-language library. The download target and the CLI selector differ for this model.

| Encoder | Vector dimensions | Token window | Download target | CLI `--model` |
| --- | ---: | ---: | --- | --- |
| `paraphrase-multilingual-MiniLM-L12-v2` | 384 | 128 | `multilingual` | `minilm` |
| `all-MiniLM-L6-v2` | 384 | 256 | `english` | `english` |
| `BAAI/bge-m3` | 1,024 | 8,192 | `bge_m3` | `bge_m3` |
| `intfloat/multilingual-e5-large` | 1,024 | 512 | `e5_large` | `e5_large` |

The window is the encoder's input budget for one pass. Special tokens and model prefixes use part of it. The [embedding code](src/core/compare.py) splits longer passages into windows and combines their vectors. A story can span many passages and episodes.

### Where spaCy and SciPy fit

- **spaCy extracts language cues.** In “The princess telephoned the merchant,” the English parser can identify the subject, action and object. [Narrative extraction](src/core/narrative.py) looks for verbs missed by the rule set on unreviewed English passages. It can leave participants unnamed. These extra verbs do not earn a decision-chain bonus.
- **SciPy pairs character roles.** A lead who protects someone has a different role from the person being protected. [Cast comparison](src/core/story_structure.py) and [reviewed plot alignment](src/core/plot_alignment.py) use `linear_sum_assignment` to find the highest-scoring one-to-one pairing of characters across stories.

The retrieval model controls search. The writing model handles proposed edits separately. The dashboard reads `GEMINI_API_KEY` or `GOOGLE_API_KEY` at startup and defaults to `gemini-3.5-flash-lite`. [Configure rewrite providers](docs/guides/getting-started.md#automatic-scene-edits)

[Model setup](models/README.md) · [Pinned model revisions](src/scripts/setup/download_models.py) · [Python dependencies](pyproject.toml)

## 10. Command line

### Compare your own files

Replace `episodes`, `draft.txt` and `reference.txt` with your paths. For a catalogue search, import references into the selected Vault first. The examples use [multilingual MiniLM](#enable-semantic-matching). If the weights are unavailable, use `--model wording` in either command.

```powershell
# Search the local catalogue for the five closest stories to an episode folder
.\.venv\Scripts\python.exe -B -m src.cli episodes --title-a "New serial" --model minilm --top-k 5

# Keep a two-story review in the Vault and export the report to your home directory
.\.venv\Scripts\python.exe -B -m src.cli draft.txt reference.txt --model minilm --save-to-vault --output "$HOME\story-review.json"
```

When the closest match has an aligned sequence, `ranked[0].decision_chain.matches` lists paired actions with source passages and offsets. A null `decision_chain` means the evidence was insufficient. [Read the JSON report](docs/guides/data-formats.md)

After `pip install -e .`, activate the environment to use `narrativeiq --help` or `python -m narrativeiq --help` from another directory. In the checkout, `python -m src.cli --help` opens the same [CLI](src/cli.py). Use `narrativeiq-ui --local-only` for the dashboard. Pair comparisons use temporary storage unless you pass `--save-to-vault`.

If a local Qdrant index is locked, close the other process using that Vault and encoder before retrying. [Operations and recovery](docs/operations/operations.md)

## 11. Benchmarks and verification

### When should an editor trust a warning?

The [v15 study](evaluation/results/accuracy-v15.md) separates finding the right title from deciding whether the plots match. On **eight fresh story families**, BGE-M3 placed all 16 retellings first, flagged 15 for review and correctly identified all eight changed continuations. It also warned on **three of eight unrelated searches**, up from one with the earlier code. Review the cited scenes before acting on a warning.

The table below shows the separate **25-family regression check**. It covers 100 queries against the same 25 titles in English, Hindi, Marathi and Hinglish across five formats. These cases were available during development.

| What happened | MiniLM · default | BGE-M3 · recommended for this study |
| --- | ---: | ---: |
| Intended source in the top three | 41/50 | **48/50** |
| Translated source in the top three | 19/25 | **23/25** |
| Correct full-plot review flag | 35/50 | **40/50** |
| Partial retelling correctly labelled | 12/25 | **18/25** |
| Unrelated searches with a warning, lower is better | 9/25 | **4/25** |

BGE-M3 returned fewer unrelated warnings than MiniLM on the 25-family regression set. On the eight fresh families it raised more unrelated warnings (3/8 versus 1/8). Both sets use author-assigned labels. See the [full results](evaluation/results/accuracy-v15.md) for the trade-offs.

[528 query records](evaluation/results/accuracy-v15.csv) · [Detailed measurements](evaluation/results/checks-v15.json) · [Reproduce the study](evaluation/results/accuracy-v15.md#reproduce-from-a-source-checkout) · [Other benchmarks](evaluation/README.md#earlier-comparisons)

### Timing and editing evidence

- **Local timing.** One prepared 50-episode MiniLM search took 67.97 seconds through save, export and 4,326 citation checks. [Measure a local run](evaluation/README.md#local-performance-and-workflow) with your own hardware and reference set.
- **Scene edits.** Gemini returned six English and Hinglish suggestions. All six kept the original passage. Three passed automatic checks. Hindi and Marathi returned service errors, so the pilot reached **3 of 12 requested options**. Review every proposal before saving. [Four-language results](evaluation/results/scene-edits-v16.md)
- **Next actions.** The forecast beat frequency on 253 archive boundaries, 89 to 39. It lost on 120 newly labelled boundaries, 3 to 7. Treat this display as experimental. [Forecast study](evaluation/README.md#forecast-and-engagement)
- **Verification.** See [offline checks](src/tests/README.md) and [release notes](docs/release/release-review.md).

### Why hybrid search is the default

In an eight-query development comparison, both the hybrid and neural rerankers put all four true retellings in the first three results. Each flagged only one for review. Hybrid runs without a separate cross-encoder download. The [optional neural reranker](src/core/reranking.py) remains available for comparison.

### How often does a familiar trope mislead the search?

In the [romance evaluation](evaluation/fixtures/README.md#romance-retrieval), each of 24 drafts competed against 24 references. Twelve drafts had a designated retelling. The other twelve had a designated same-genre story with a different plot. Each row below uses **the same cases and event rules**.

| Text representation | Retelling ranked first ↑ | Retelling in top three ↑ | Different plot in top three ↓ |
| --- | ---: | ---: | ---: |
| Word counts | 9 / 12 | 11 / 12 | 4 / 12 |
| Multilingual MiniLM | 7 / 12 | 10 / 12 | 4 / 12 |
| BGE-M3 | 9 / 12 | 10 / 12 | 6 / 12 |
| Multilingual E5 large | 9 / 12 | 10 / 12 | 5 / 12 |

**What this means for an editor.** MiniLM surfaced four of the twelve designated distractors (33%). That exceeds the project's 20% target. Inspect the paired decisions and the ending before asking a writer to change a story. These small samples cannot establish a best model for every catalogue.

### Other recorded benchmarks

These recorded evaluations use different tasks and datasets. Their figures describe the linked runs.

| Evaluation | Recorded result | Unit of comparison |
| --- | --- | --- |
| [SemEval narrative similarity](evaluation/fixtures/README.md#catalogue-comparison) | The preferred story ranked first in 234 of 400 cases (58.5%, 95% interval 53.7%–63.3%). | Human preference between two English story summaries for a given anchor |
| [HinGE retrieval](evaluation/fixtures/README.md#hinglish-retrieval) | Mean recall at rank one was 95.1% for BGE-M3 and 84.6% for multilingual MiniLM. | Known passage translations across 24 search directions |

The passage results support trying BGE-M3 for Hinglish. Whole-series retrieval and audience response require separate evaluations. [Evaluation guide](evaluation/README.md)

## 12. Limitations and privacy

[How to interpret the scores](docs/academic/limitations.md) · [Private data and backups](docs/operations/operations.md#back-up-and-restore) · [Release review](docs/release/release-review.md)

| What can go wrong | What to do |
| --- | --- |
| Two romances share a familiar setup but end differently. | Compare the decisive choices and their consequences. A shared trope alone is weak evidence. |
| An implicit action, pronoun, flashback or complicated denial confuses the extractor. | Read the cited source and correct the event in **Plot events**. |
| A short or indirect scene has too few distinct actions for a chain. | Check individual passages and episode matches. A missing chain leaves the question open. |
| A translation changes the names, idiom or writing system. | Verify the language and compare excerpts with a bilingual reviewer. |
| A revision seems more original because its overlap score fell. | Check continuity and test both versions with readers before attributing an improvement to the edit. |

**Editorial responsibility.** A similarity report helps prioritize review. It cannot determine plagiarism, authorship or copyright infringement.

**Private material.** The dashboard binds to the local machine. When launched without local-only mode and with a Gemini key present, automatic editing sends one draft excerpt and one reference excerpt (each up to 3,000 characters), the kind of match and up to 12 action labels to Google. Excerpts may contain names or sensitive details. Use `app.py --local-only` or the local CLI for restricted manuscripts. Keep reports, credentials and backups private.

Use `NARRATIVEIQ_HOME` to select a different application root or `NARRATIVEIQ_DATA` for a separate Vault and indexes. See [operations and recovery](docs/operations/operations.md) before migrating a live database.

## 13. Development and testing

From the repository root, run the default suite and an isolated comparison. These PowerShell settings disable hosted editing and select the offline test mode for this shell.

```powershell
$env:NARRATIVEIQ_LOCAL_ONLY = "1"
$env:NARRATIVEIQ_TEST_MODEL = "0"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s src/tests
.\.venv\Scripts\python.exe -B -m src.scripts.verification.check_story_review
```

The [example review](src/scripts/verification/check_story_review.py) searched three temporary references using wording alone. **Demo · The airport driver** ranked first. The check verified citation offsets, accepted an edit and rescanned the same references. The shared action sequence fell from six to five.

### Run the model tests and reproduce the catalogue checks

| Verified on Windows with Python 3.13 | Passed | Skipped |
| --- | ---: | ---: |
| Portable copy without downloaded models | 403 | 6 |
| Both MiniLM encoders cached and enabled | 409 | 0 |

For the full run, [install both encoders](models/README.md), set `$env:NARRATIVEIQ_TEST_MODEL = "1"` and repeat the test command. [Test guide](src/tests/README.md) · [Benchmark commands](src/scripts/README.md) · [Evaluation results](evaluation/README.md) · [Release review](docs/release/release-review.md)

## 14. Contributing and references

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development and review checklist. For a matching change, include a retelling the system should find and a similar-looking story it should distinguish. Use original or authorized examples and check that every quotation resolves to its source.

### Research papers

The papers below explain the methods, datasets and research questions behind the project. NarrativeIQ's specific thresholds, decision-chain scoring and suggested edits are engineering choices. Their performance must be evaluated separately.

#### Narrative similarity and evaluation

| Paper | Relevance to NarrativeIQ |
| --- | --- |
| [AIStorySimilarity](https://aclanthology.org/2024.conll-1.13/) · Chun, 2024 | Background on representing long stories for narrative comparison and creative search. |
| [Causal Thinking and the Representation of Narrative Events](https://eric.ed.gov/?id=EJ323878) · Trabasso and van den Broek, 1985 | Motivation for distinguishing the reason for an action from its position in a sequence. |
| [COGNAC at SemEval-2026](https://aclanthology.org/2026.semeval-1.290/) · Erana et al., 2026 | Separates theme, course of action and outcome when judging difficult comparisons. |
| [Lost in Stories](https://aclanthology.org/2026.findings-acl.410/) | Motivates checking consistency across a long story when an edit changes a local fact. |
| [SemEval-2026 Task 4](https://aclanthology.org/2026.semeval-1.429/) · Hatzel et al., 2026 | The story similarity task behind the [English preference evaluation](evaluation/fixtures/README.md#catalogue-comparison). The task asks which of two candidates is closer to an anchor story. |
| [HinGE](https://aclanthology.org/2021.eval4nlp-1.20/) · Srivastava and Singh, 2021 | Source dataset for the project's [Hinglish passage retrieval checks](evaluation/fixtures/README.md#hinglish-retrieval). |

#### Embeddings and ranking

| Paper | Relevance to NarrativeIQ |
| --- | --- |
| [Sentence-BERT](https://aclanthology.org/D19-1410/) · Reimers and Gurevych, 2019 | Encoding text independently so the app can compare vectors efficiently. |
| [Making Monolingual Sentence Embeddings Multilingual](https://aclanthology.org/2020.emnlp-main.365/) · Reimers and Gurevych, 2020 | Background on placing passages in different languages in a common vector space. |
| [M3-Embedding](https://arxiv.org/abs/2402.03216) · Chen et al., 2024 | The BGE-M3 model family. NarrativeIQ uses its dense embeddings. |
| [Multilingual E5 Text Embeddings](https://arxiv.org/abs/2402.05672) · Wang et al., 2024 | Technical report for the E5 encoder option. |
| [Reciprocal Rank Fusion](https://research.google/pubs/reciprocal-rank-fusion-outperforms-condorcet-and-individual-rank-learning-methods/) · Cormack, Clarke and Büttcher, 2009 | The basis for combining ranked lists. NarrativeIQ adds its own action evidence and weighting. |

#### Curiosity, suspense and audience research

| Paper | How to apply it carefully |
| --- | --- |
| [Modelling Suspense in Short Stories](https://aclanthology.org/2020.acl-main.161/) · Wilmot and Keller, 2020 | Uses human suspense judgments to evaluate computational models. Our episode cues require their own reader study. |
| [Interval estimation for differences in proportions](https://pubmed.ncbi.nlm.nih.gov/9595617/) · Newcombe, 1998 | The method behind the two-version reader comparison for independent binary responses. |
| [The Psychology of Curiosity](https://www.cmu.edu/dietrich/sds/docs/loewenstein/PsychofCuriosity.pdf) · Loewenstein, 1994 | The information-gap account suggests asking what the audience knows and what it still wants to learn. |
| [The Wick in the Candle of Learning](https://www.psychologicalscience.org/journals/psychological-science/j.1467-9280.2009.02402.x/) · Kang et al., 2009 | A study of curiosity and memory with trivia questions. Its findings motivate testing which questions readers remember after a reveal. |
| [Neural evidence that suspense narrows attentional focus](https://pubmed.ncbi.nlm.nih.gov/26143014/) · Bezdek et al., 2015 | A study of attention during suspenseful film excerpts. A count of threats in a script cannot reproduce that measurement. |

[How the project interprets these studies](docs/architecture/architecture.md#evidence-and-interpretation) · [Design a reader study](evaluation/methods/reader-pilot.md)

---

### Licence and distribution

The [MIT licence](LICENSE) covers the original software. See [NOTICE](NOTICE) for exclusions. Keep private manuscripts and review reports out of Git.

[Back to top](#narrativeiq) · [Getting started](docs/guides/getting-started.md) · [Editor guide](docs/guides/editor-guide.md) · [Architecture](docs/architecture/architecture.md) · [Evaluation](evaluation/README.md)
