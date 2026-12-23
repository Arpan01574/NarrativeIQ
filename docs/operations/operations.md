# Operations

## Run on this computer

From the [installed checkout](../guides/getting-started.md#install), run the following in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B app.py --local-only
```

On Linux or macOS use `.venv/bin/python -B app.py --local-only`. Use the loopback address in the terminal. Keep the terminal open until your jobs finish. Press **Ctrl+C** to stop the server.

The sidebar shows **Local mode · Gemini disabled**. The launcher binds to `127.0.0.1`, ignores Gemini keys, disables Streamlit telemetry and uses installed models. Without an encoder, select wording mode. Without a local Ollama model, use the built-in editorial prompts. No Docker daemon, account or API key is required for this workflow.

### Where the stories live

| Default location | Purpose |
| --- | --- |
| `data/vault.sqlite` | Imported text, searchable reference revisions, reports and cached story summaries. |
| `data/qdrant_multilingual/` | Local multilingual MiniLM passage vectors. English MiniLM uses `data/qdrant/`. |

One project directory is sufficient. The app needs no second archive on another drive. **Library → Prepare the catalogue for faster comparisons** builds or updates the selected index. The first run can take time. Embedded Qdrant warns for collections above 20,000 points. Allow only one app process to use an index at a time.

## Background comparisons

1. For a large catalogue, choose **Library → Prepare the catalogue for faster comparisons → Prepare in background**. This optional step builds reusable summaries. Select **Refresh progress** to check preparation. After a restart, start preparation again to reuse finished entries.
2. Enter a draft in **New story** and select **Run in background**. The initial import and model load may take a moment. You can switch pages or close the tab while the server runs.
3. Return to **New story → Background comparisons** and select **Refresh comparisons**. Progress counts restart for each stage as the worker reads the draft, searches references and compares finalists. One comparison runs per Vault in this app, with up to eight waiting. Use **Cancel comparison** to stop at the next checkpoint.
4. Select **Open saved result**. The queue saves a report without requesting generated prose. For a supported match, choose **Recommendations → Write three edits for this match** separately.

SQLite stores the job status, model choice, settings and selected revision IDs. The job list shows your 12 most recent submissions. Saving the report, updating the searchable submission and marking the job complete happen in one transaction. A failed or cancelled job creates no partial report. The imported draft and completed cache entries remain available.

**After a server interruption**, restart with the same Vault and editor key. Refresh after 90 seconds without a worker heartbeat. Choose **Retry saved inputs** to run the comparison again from the saved draft and reference revisions. This starts a new job and can use newer event annotations. If a work has been withdrawn, start a new comparison. Retrying never replays a writing API call.

## Editor access on one computer

For personal use on a trusted computer the local launcher opens directly. For a shared demonstration, create the key file once outside the checkout. Use one key per editor.

```powershell
$env:NARRATIVEIQ_ACCESS_FILE = Join-Path $HOME "narrativeiq-access.json"
.\.venv\Scripts\python.exe -B -m src.interface.access $env:NARRATIVEIQ_ACCESS_FILE --editor author --editor reviewer
.\.venv\Scripts\python.exe -B app.py --local-only
```

In later sessions set the same environment variable and run only the launch command. Give each person only their own key. Use separate browser sessions or **Sign out** between editors. An unreadable or invalid configured file locks access. Named editors can manage their own queue and share the full catalogue and saved reports. Use separate Vaults for private collections. [Study keys and optional Docker setup](local-pilot.md)

**Local privacy review.** Keep the Vault, key file, exports, backups and terminal output private. Anyone with direct file access can read the manuscripts. The app checks expanded DOCX sizes, limits ZIP and DOCX packages to 10,000 entries each and reads uploaded archives in memory. New story uploads share a 200 MiB expanded content limit. Use trusted files and keep the server on loopback.

## Monitor editing costs

Open **Library → Gemini usage and estimated cost**. The panel covers dashboard edit requests logged in this Vault since monitoring was added. Switch between all dates and **Today only (UTC)**. It groups attempts, failures, unconfirmed attempts and available input, output and reasoning token counts by model. A request interrupted before a response stays unconfirmed.

For optional cloud editing, set both `NARRATIVEIQ_INPUT_USD_PER_MILLION` and `NARRATIVEIQ_OUTPUT_USD_PER_MILLION` to your model's rates before launch. The estimate charges output and reasoning tokens at the output rate. The subtotal includes only requests with counts and prices, including failed edits with returned usage. Missing amounts remain unknown. The usage table stores no prompts, manuscripts, API keys or responses. [Provider settings](../guides/getting-started.md#automatic-scene-edits)

## Choose a Vault

Set `NARRATIVEIQ_DATA` in the launching shell so the browser and command-line tools use the same Vault. Without an override a source checkout uses `data/`. The browser reads the project `.env` only when local-only mode is off and `NARRATIVEIQ_TEST_MODEL` is unset. Existing shell variables take precedence. Standalone commands such as `src.core.backup` read the shell environment. [Storage map](../../data/README.md)

## Back up and restore

From the project root, use an unused snapshot filename and an empty restoration directory:

```powershell
$snapshot = Join-Path $HOME "narrativeiq-snapshot.sqlite"
$restored = Join-Path $HOME "narrativeiq-restored"
.\.venv\Scripts\python.exe -B -m src.core.backup save $snapshot
.\.venv\Scripts\python.exe -B -m src.core.backup restore $snapshot $restored
$env:NARRATIVEIQ_DATA = $restored
.\.venv\Scripts\python.exe -B app.py --local-only
```

The backup takes a consistent SQLite snapshot and checks its integrity. Reopen a saved review and verify that the quoted passages resolve. The snapshot includes stored text and editorial decisions. Provision encoder weights separately and allow derived vector indexes to rebuild as needed. Keep original collector files separately if you need their complete source layout.

## Verify software and evaluate workloads

| Goal | Command or reference |
| --- | --- |
| Run the regression suite | [Default and optional model tests](../../src/tests/README.md) |
| Test simultaneous editors on the same PC | [Full-length and synthetic comparisons](../../evaluation/README.md#concurrent-reviews) |
| Check passage or event rankings | [Evaluation runners and label requirements](../../evaluation/README.md) |
| Measure cold and warm analysis | `.\.venv\Scripts\python.exe -m src.core.benchmark --vault data --query-work "My draft" --models wording`. Substitute an imported title. [Benchmark inputs](../../src/scripts/README.md) |

## Streamlit configuration

The project launcher starts Streamlit from the project root so it finds [config.toml](../../.streamlit/config.toml).

| Setting | Effect |
| --- | --- |
| `server.port = 8504` | Default dashboard URL is [127.0.0.1:8504](http://127.0.0.1:8504). |
| `server.address = "127.0.0.1"` | Listens on the local computer. Open the URL printed in the terminal. |
| `server.headless = false` | Opens the default browser after the server starts. |
| `server.showEmailPrompt = false` | Skips the first-run email question. |
| `server.enableAgentApi = false` | Keeps the Streamlit agent API disabled. |
| `client.showErrorDetails = "none"` | Keeps unexpected exception details out of the browser. Treat the server terminal as private. |
| `browser.gatherUsageStats = false` | Disables Streamlit usage telemetry. |
| `client.toolbarMode = "minimal"` | Keeps the app toolbar compact. |
| `theme` and `theme.sidebar` | Set the light reading area, green sidebar, heading sizes, chart colors and spacing. |

Restart after changing configuration. For a headless local session on a different port, use `python app.py --local-only --server.headless=true --server.port=8511`. For Docker Compose, set `NARRATIVEIQ_PORT` before starting the [private pilot](local-pilot.md). Give concurrent instances separate [Vault directories](../../data/README.md).

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Browser did not appear | Open the URL in the terminal. Check [local browser settings](operations.md#streamlit-configuration) and that the process is still running. |
| Empty Library after restart | Verify `NARRATIVEIQ_DATA` in the launching shell. A new directory starts an empty Vault. |
| No references | Import a story in Library or run the built-in example. |
| Unavailable encoder or generation service | Check the selected encoder folder, or use wording mode. For local generation, check that Ollama lists a downloaded model. |
| Structural rank is missing | Check selected revisions, reviewed event counts and whether the candidate duplicates the draft. |
| Accepted rewrite cannot be rescanned | Review passages in the revised part. Older structural reports without review-version pins need a new baseline. |
