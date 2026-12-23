# Getting started

Run the commands from the checkout containing `pyproject.toml`. The local app uses Python 3.11 or later and SQLite with FTS5. You need internet access for installation and any model downloads. A new machine needs its own Python environment. You can start with an empty Vault, without a previous installation, model cache or experiment folder.

## Install

The project folder contains the source, setup configuration and reading catalogue. No second working directory, old test output or database snapshot is required. On another computer, install fresh dependencies and the encoders you want. A new Vault starts empty. Use the Library import below to populate it. To bring over your own reviews and revisions, follow the [Vault backup and restore guide](../operations/operations.md#back-up-and-restore).

| Step | Windows PowerShell | macOS or Linux |
| --- | --- | --- |
| Create environment | `python -m venv .venv` | `python3 -m venv .venv` |
| Install | `.\.venv\Scripts\python.exe -m pip install -e .` | `.venv/bin/python -m pip install -e .` |
| Download the multilingual encoder | `.\.venv\Scripts\python.exe -B -m src.scripts.setup.download_models multilingual` | `.venv/bin/python -B -m src.scripts.setup.download_models multilingual` |
| Launch on this computer | `.\.venv\Scripts\python.exe -B app.py --local-only` | `.venv/bin/python -B app.py --local-only` |

Open [http://127.0.0.1:8504](http://127.0.0.1:8504). The encoder download is optional. Without compatible weights, use wording and event rules, or pass `--model wording` to the CLI. Stop Streamlit with Ctrl+C.

For longer drafts, choose **Run in background** and check **New story → Background comparisons**. [See job progress, retry a comparison or set up editor keys](../operations/operations.md).

## VS Code

Open the folder containing `pyproject.toml` and choose the virtual environment with **Python: Select Interpreter**. **Run and Debug → Run NarrativeIQ (Streamlit)** starts the [root launcher](../../app.py) using the [checked-in configuration](../../.vscode/launch.json). For a session with hosted editing disabled, run `python app.py --local-only` in the activated terminal.

## Get to a result on an empty Vault

For a private demonstration set `NARRATIVEIQ_LOCAL_ONLY=1` in the launch environment. An explicitly local launch or a test run with `NARRATIVEIQ_TEST_MODEL` set skips the project’s `.env` file. Supply any required local settings through the launch environment.

[Import your own reference stories](#how-a-full-library-search-works) or [try the built-in example](../../README.md#try-a-comparison).

Select **Recommendations** and change the disclosure so that Maya transfers ownership to her employees. Accept the edit, rescan and compare the action counts. Reopen the older report to read the original. Running the example again after an edit creates a numbered draft and preserves your changes. A smaller count alone cannot establish a better story.

| Format | What to inspect |
| --- | --- |
| Screenplay | The clinic scene uses named speakers. The cable car rescue includes timing. |
| Audio Script | Follow the sound cues in the recording studio. |
| Prose | Try one complete story, multiple chapters or the Hinglish example. |
| Dialogue or Transcript | Follow the speakers in the theatre scene. |
| Mixed Script | Read the screenplay opening followed by the prose continuation. |

For your own files, start with **Auto**. Check the first-file suggestion, then override it if needed. Language and episode count are independent of the format.

For your own comparison, use **Library** to import a reference. The reference becomes searchable in your Vault. Existing unclassified works can be included through **Library → Catalogue availability**. Import drafts in **New story** with separate titles. Select one file per episode or use **Split one manuscript into episodes** and inspect the proposed boundaries. [Input formats](data-formats.md)

## How a full library search works

Open **Library → Import text**. Add a distinct title for each reference work. Keep the same title across its episodes.

Open **New story** and submit one draft. **Full library search** shows how many references will be checked. With 100 eligible titles and **Closest stories** set to five, the app searches 100, shortlists 20, compares 10 in depth and displays five. Select any result to read its evidence. Clear title and genre filters to restore a full search.

A saved comparison makes that submission eligible as a reference for the next new title.

Open **How the shortlist was selected** for the counts in your report. A high rank can reflect a shared topic. Use **What do the scores mean?** to interpret the evidence before editing. **How to use NarrativeIQ** in the sidebar gives a short walkthrough.

The default hybrid search needs no extra model. To reproduce the slower cross-encoder experiment, run `python -m src.scripts.setup.download_models reranker` with the project interpreter. The weights alone use 2.27 GB. Enable **Experimental BGE scene reranking** in **Advanced comparison settings**, or pass `--reranker neural` to the CLI. Keep the weights available when rescanning a neural report. A single reference needs no reranking. [Benchmark and limitations](../../evaluation/README.md#staged-retrieval)

## Automatic scene edits

The terminal commands with `--local-only` disable Gemini. To see the supported settings, open [the environment template](../../.env.example). To enable cloud edits, set `GEMINI_API_KEY` in the launching environment or the private project-root `.env` file and restart with `python -B app.py` in the activated environment. Leave `NARRATIVEIQ_LOCAL_ONLY` unset. `GOOGLE_API_KEY` is also accepted. The default writing model is `gemini-3.5-flash-lite`. Use `GEMINI_MODEL` to specify a different supported model.

With Gemini enabled, a foreground analysis, demo or rescan automatically sends one eligible pair of excerpts to Google with the match type and action labels. Each excerpt is limited to 3,000 characters. Confirm you can share the material. Charges may apply. Background comparisons defer generation until you request it. [Monitor requests, token use and estimated cost](../operations/operations.md#monitor-editing-costs).

The app tries local Ollama if the key is absent or Gemini cannot supply three usable edits. Start Ollama with a downloaded instruction model. Set `OLLAMA_MODEL` to the installed model name to select it explicitly. The final fallback is a set of editing prompts. You can still write your own replacement. [Editing guide](editor-guide.md)

Gemini uses one request attempt with a 60-second timeout setting. A timeout can leave delivery uncertain. For a service error, keep working with the local options and try the hosted editor later. For a quota or access error, check the account first. A manual retry can consume more quota. The [four-language pilot](../../evaluation/results/scene-edits-v16.md) separates live responses from offline checks.

## Optional components

| Need | Setup |
| --- | --- |
| Other encoders | [Model names and download targets](../../models/README.md) |
| English subject–verb extraction | Run `python -m pip install -e ".[english-events]"` and `python -m spacy download en_core_web_sm` in the activated environment. |
| Different data directory | Set `NARRATIVEIQ_DATA` before startup. Keep index and database together. [Operations](../operations/operations.md) |

## Checks

Run `python -B -m src.scripts.verification.check_story_review` inside the environment for a disposable comparison including an edit and rescan. See [regression tests](../../src/tests/README.md) and [benchmark commands](../../src/scripts/README.md). If no browser opens, visit the loopback URL printed in the terminal. A locked local index usually means another process is using the same encoder and Vault.
