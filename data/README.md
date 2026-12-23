# Local data and the Vault

A fresh checkout contains no personal manuscripts, vector indexes or saved reviews. Launch `python app.py --local-only` from the repository root to create the SQLite Vault. Use **Library → Import text** for references or [run the example](../README.md#try-a-comparison) to try a review without a personal catalogue.

| Local path | What lives there | When you need it |
| --- | --- | --- |
| `vault.sqlite` | Text revisions, passage offsets, review decisions, saved reports, reader responses and measured counts | All persistent workflows |
| `vault.sqlite-wal`, `vault.sqlite-shm` | SQLite transaction and shared-memory files | Managed by SQLite while the database is active |
| `qdrant/`, `qdrant_multilingual/`, `qdrant_bge_m3/`, `qdrant_e5_large/` | Derived vector collections organized by encoder | Created as local semantic indexes are used |
| [Private study material](../evaluation/README.md#private-evidence) | Private snapshots, review worksheets and exports stored outside the checkout | Optional research records |
| Your draft and reference folders | Each folder holds the UTF-8 episode files for one work | Pass both folder paths to the CLI for a two-story comparison. [CLI example](../README.md#10-command-line) |

## Select and protect storage

- Set **NARRATIVEIQ_DATA** before launch to choose a different Vault directory. Set **NARRATIVEIQ_HOME** to locate the project assets when using a separately installed package.
- Use **Library** or the collector to import material. Merely copying files under this folder leaves the Vault unchanged.
- Save a private snapshot with `python -B -m src.core.backup save ../narrativeiq-snapshot.sqlite` from the project root. Choose a fresh destination. Reimporting the archive alone cannot recover your edits or decisions. Back up original manuscripts separately. [Recovery commands](../docs/operations/operations.md#back-up-and-restore)
- Keep manuscripts, databases and exports private.
