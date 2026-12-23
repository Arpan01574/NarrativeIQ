# Private NarrativeIQ pilot

For a classroom demo on your own computer, follow [the local launcher and editor key instructions](operations.md#editor-access-on-one-computer). The Docker steps below are optional.

Docker Compose runs a separate editorial workspace on one trusted computer. It publishes the dashboard on loopback and keeps the database in a named volume. Restarting the same Compose project reuses the volume.

## Start a private session

Install Docker with Compose, switch to Linux containers and open the project root. The initial image build needs access to the public Python base image and package indexes. Install your [local encoders](../../README.md#choose-an-encoder) in the checkout before using semantic comparison.

Compose stores your Vault in a named volume and mounts local models read-only. Sign in and import your own references in Library.

Create the credentials file once in a private directory outside the repository. These examples create separate keys for two editors and study number 1. Replace the example editor IDs with your own. Omit the study argument if you have no reader studies.

```powershell
$env:NARRATIVEIQ_ACCESS_FILE = Join-Path $HOME "narrativeiq-access.json"
.\.venv\Scripts\python.exe -B -m src.interface.access $env:NARRATIVEIQ_ACCESS_FILE --editor editor1 --editor editor2 --study 1
docker compose up --build -d --wait
docker compose ps
```

On macOS or Linux, use a private file readable by the container user. Linux bind mounts preserve host file permissions. The runtime uses UID 10001. On a native Linux Docker installation, grant only this UID read access to the secret with a file ACL if needed.

```bash
export NARRATIVEIQ_ACCESS_FILE="$HOME/narrativeiq-access.json"
.venv/bin/python -B -m src.interface.access "$NARRATIVEIQ_ACCESS_FILE" --editor editor1 --editor editor2 --study 1
# Native Linux only, if the container user cannot read the file
# setfacl -m u:10001:r "$NARRATIVEIQ_ACCESS_FILE"
docker compose up --build -d --wait
docker compose ps
```

- Open [127.0.0.1:8504](http://127.0.0.1:8504) and sign in with your own editor key. The [native launcher](../../app.py) uses the same default port. To run both, set `$env:NARRATIVEIQ_PORT = "8511"` in PowerShell before `docker compose up` and open [127.0.0.1:8511](http://127.0.0.1:8511) for the container.
- Each named editor has the same permissions across this Vault. The application records the ID, action, report and time in `editor_activity` for saved analyses, subsequent generation attempts and accepted or rejected suggestions. These entries stay out of the exported story report. Older files with a shared `editor` key still work without personal attribution. Never mix a shared editor key with named keys.
- The file contains working secrets. Keep it accessible only to authorized operators and the service account. On Windows, check the parent folder's access permissions. Never paste the keys into a URL, ticket or repository.
- Create the study under **More tools → Audience**. A separate participant browser session can open `/?study=1` with only the **study:1** value. Reader codes are separate from access keys. Each study needs its own key. Include additional `--study` arguments for additional study IDs.
- Use **Sign out** before handing the device to another person. Keys are checked on reruns. Switching scopes, rotating keys or returning after 30 minutes of inactivity requires signing in again. A previously rendered screen can remain visible until the next interaction.
- To rotate access, generate a new file at a new path, update the environment variable and run `docker compose up -d --force-recreate --wait`. Keep the environment variable set for subsequent Compose commands. The generator refuses to overwrite files.

The container's HTTP health check verifies Streamlit is listening. Separately verify that the sign-in form appears, a wrong key fails, and a valid editor can save and reopen a test report. If the credentials file is unreadable, the application stays locked.

## Operate the pilot

The application runs as an unprivileged user with a read-only root filesystem, temporary scratch space, a read-only models mount and a named volume under `/var/lib/narrativeiq`. The image disables Gemini calls and model downloads. The default container cannot reach the host's loopback Ollama service, so local editorial prompts remain available. Docker's standard bridge allows outbound traffic. Use host network controls if your policy requires outbound isolation.

- Prepare references from **Library → Prepare the catalogue for faster comparisons**. Select **Refresh progress** to check preparation. Its status lives in memory. Starting again reuses completed cache entries.
- For a draft, choose **New story → Run in background**. Comparison status and inputs persist in SQLite. See [cancellation and recovery](operations.md#background-comparisons).
- Keep one application process per local Qdrant directory. Avoid separate indexing processes or replicas writing to that directory. Multiple sessions in this application share the model lock.
- Run `docker compose exec -T editor python -B -m src.scripts.verification.validate_audience` for the local observation counts and eligible backtests. Handle even aggregate results as sensitive, especially when study groups are small.
- Run `docker compose stop` before copying the data directory. Use `docker compose cp editor:/var/lib/narrativeiq/. <private-backup-directory>` with a new protected destination. Restart with `docker compose start`. Verify restoration on an isolated volume before relying on the backup.
- Run `docker compose down` to stop and remove the application while preserving the named volume. Removing the volume deletes the pilot data.

For a native installation using Gemini, optional environment variables `NARRATIVEIQ_INPUT_USD_PER_MILLION` and `NARRATIVEIQ_OUTPUT_USD_PER_MILLION` enable an estimate in the saved review. Set both to the rates for the configured model. It counts reported input, output and reasoning tokens. Discounts, caching, tier changes and provider charges without returned usage can differ. Check billing separately.

## Before offering commercial access

The named keys provide access to a shared pilot. Before commercial hosting, configure identity management, separate catalogue permissions, access logs, HTTPS, request limits, an approved hosting location and a tested backup and recovery policy. The local activity table covers editorial actions only. Anyone with database write access can change it. Decide how to handle manuscript rights, study consent, deletion and provider access. Measure capacity with actual workloads and review the [validation evidence](../../evaluation/README.md#staged-retrieval). No external service is provisioned by these commands.
