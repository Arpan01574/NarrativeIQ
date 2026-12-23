# Contributing to NarrativeIQ

## Set up a working copy

Install the checkout in an editable environment using the [setup guide](docs/guides/getting-started.md). Choose a separate Vault for manual changes so you can repeat the workflow without altering your editorial records.

Activate the environment before using the `python` commands below. Run them from the directory containing `pyproject.toml`. Use a new shell for everyday work so the development Vault setting stays isolated.

```powershell
$env:NARRATIVEIQ_DATA = Join-Path ([System.IO.Path]::GetTempPath()) ("narrativeiq-dev-" + [guid]::NewGuid())
python -B app.py --local-only
```

## Work in the right place

Keep this checkout in its own virtual environment. Refresh an existing installation with `python -m pip install -e .`. Put Streamlit pages in [src/interface](src/interface), analysis algorithms in [src/engine](src/engine) and shared services in [src/core](src/core). Launch the dashboard with `python app.py` and the comparison CLI with `python -m src.cli`.

| Change | What to exercise |
| --- | --- |
| Parser or importer | Import a small independent example twice. Check offsets against the original text and verify revision reuse. |
| Retrieval or ranking | Compare a paraphrase, a changed outcome and an unrelated target using the same revision IDs and reference scope. |
| Reports, reviews or schema | Save a decision, reopen it and inspect both citations. Exercise recovery when stored formats change. |
| Browser or CLI | Launch `python app.py --local-only` and check `python -m src.cli --help`. Use a temporary Vault and take a draft through to a saved report. |
| Documentation | Try commands from the indicated directory. Check links against files included in Git and describe any private prerequisites. |

[Source map](README.md#project-structure) · [Regression commands](src/tests/README.md) · [Benchmark scripts](src/scripts/README.md) · [Release checks](docs/release/release-review.md)

## Before a GitHub commit

Keep personal data, models, credentials and exported reports outside version control.

1. Run `python -B -m unittest discover -s src/tests` and `python -B -m src.scripts.verification.check_story_review`. The second command exercises a complete review with temporary data. For encoder changes, also test with the relevant weights installed.
2. Review `git status --short --untracked-files=all` and `git ls-files --others --exclude-standard`. Confirm that private text, credentials, weights, Vaults and reader data are absent.
3. Stage the intended files. Inspect `git diff --cached --stat` and `git diff --cached --check` before committing. Keep model weights and private materials in their own storage.
4. Verify `git remote -v` before pushing. Use a repository you control. If the remote already has commits, reconcile that history before publishing this checkout.

Describe the user-visible change, how you tested it and which optional inputs you used. Keep dated measurements together in [evaluation](evaluation/README.md). Preserve frozen reading packets and blank worksheets. Save new ratings and study outputs outside the source tree.
