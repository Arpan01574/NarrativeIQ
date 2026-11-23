from dataclasses import astuple
from hashlib import sha256
from pathlib import Path
import sqlite3
import os
import re
from contextlib import closing, nullcontext

from .parser import SCENE_SCRIPT, detect, parse, plain_format

_source_root = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("NARRATIVEIQ_HOME", _source_root if (_source_root / "pyproject.toml").is_file() else Path.cwd())).resolve()
DATA = Path(os.environ.get("NARRATIVEIQ_DATA", ROOT / "data"))


def connect(folder=DATA):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    return _initialize(sqlite3.connect(folder / "vault.sqlite", timeout=30))


def in_memory():
    """Isolate demonstration data from every on-disk Vault."""
    return _initialize(sqlite3.connect(":memory:"))


def _initialize(db):
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS revision(
        id INTEGER PRIMARY KEY, work TEXT NOT NULL, part TEXT NOT NULL, hash TEXT NOT NULL,
        source TEXT NOT NULL, format TEXT NOT NULL, UNIQUE(work,part,hash,format));
    CREATE TABLE IF NOT EXISTS passage(
        id INTEGER PRIMARY KEY, rev INTEGER NOT NULL REFERENCES revision(id),
        start INTEGER NOT NULL, end INTEGER NOT NULL, channel TEXT, scene TEXT,
        speaker TEXT, emotion TEXT, timing TEXT);
    CREATE TABLE IF NOT EXISTS work_settings(
        work TEXT PRIMARY KEY, genre TEXT NOT NULL DEFAULT '', withdrawn INTEGER NOT NULL DEFAULT 0);
    CREATE TABLE IF NOT EXISTS work_role(
        work TEXT PRIMARY KEY, role TEXT NOT NULL CHECK(role IN ('draft','reference','example')));
    CREATE TABLE IF NOT EXISTS catalogue_submission(
        work TEXT NOT NULL, revision INTEGER PRIMARY KEY REFERENCES revision(id));
    CREATE INDEX IF NOT EXISTS submission_work ON catalogue_submission(work);
    CREATE TABLE IF NOT EXISTS merged_source(hash TEXT PRIMARY KEY, source TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS merged_origin(
        revision INTEGER NOT NULL REFERENCES revision(id), document TEXT NOT NULL REFERENCES merged_source(hash),
        name TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL, PRIMARY KEY(revision,document,name,start));
    CREATE INDEX IF NOT EXISTS passage_revision ON passage(rev);
    CREATE TABLE IF NOT EXISTS event_review(
        id INTEGER PRIMARY KEY, passage INTEGER NOT NULL REFERENCES passage(id),
        cards TEXT NOT NULL, origin TEXT NOT NULL);
    CREATE INDEX IF NOT EXISTS event_versions ON event_review(passage,id);
    CREATE TABLE IF NOT EXISTS event_vector(
        encoder TEXT NOT NULL, phrase TEXT NOT NULL, vector BLOB NOT NULL,
        PRIMARY KEY(encoder,phrase));
    CREATE TABLE IF NOT EXISTS panel(
        id INTEGER PRIMARY KEY, family TEXT NOT NULL, cohort TEXT NOT NULL, language TEXT NOT NULL,
        prompt TEXT NOT NULL, rubric TEXT NOT NULL, variants TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS response(
        id INTEGER PRIMARY KEY, panel INTEGER NOT NULL REFERENCES panel(id),
        family TEXT NOT NULL, participant TEXT NOT NULL, variant INTEGER NOT NULL,
        prediction TEXT, curiosity INTEGER, continued INTEGER, payoff INTEGER, correct INTEGER,
        UNIQUE(family,participant));
    CREATE TABLE IF NOT EXISTS scene_outcome(
        passage INTEGER NOT NULL REFERENCES passage(id), cohort TEXT NOT NULL,
        window TEXT NOT NULL, reached INTEGER NOT NULL, advanced INTEGER NOT NULL,
        PRIMARY KEY(passage,cohort,window));
    CREATE TABLE IF NOT EXISTS reader_episode(
        revision INTEGER NOT NULL REFERENCES revision(id), cohort TEXT NOT NULL, window TEXT NOT NULL,
        reader TEXT NOT NULL, completed INTEGER NOT NULL, duration_s INTEGER, replays INTEGER,
        stop_reason TEXT, rating INTEGER, review TEXT, attachment TEXT,
        PRIMARY KEY(revision,cohort,window,reader));
    CREATE TABLE IF NOT EXISTS collector_source(
        revision INTEGER PRIMARY KEY REFERENCES revision(id), story_id TEXT NOT NULL,
        family TEXT NOT NULL, metadata TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS trope_review(
        family TEXT NOT NULL, trope TEXT NOT NULL, present INTEGER NOT NULL,
        passage INTEGER NOT NULL REFERENCES passage(id),PRIMARY KEY(family,trope));
    CREATE TABLE IF NOT EXISTS catalogue_decision(
        report INTEGER NOT NULL REFERENCES editorial_report(id), work TEXT NOT NULL,
        alternative INTEGER NOT NULL, status TEXT NOT NULL, revision INTEGER REFERENCES revision(id),
        PRIMARY KEY(report,work,alternative));
    CREATE TABLE IF NOT EXISTS structural_edit(
        rewrite INTEGER PRIMARY KEY REFERENCES rewrite(id), report INTEGER NOT NULL REFERENCES editorial_report(id),
        plan TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS event_proposal(
        passage INTEGER NOT NULL REFERENCES passage(id), model TEXT NOT NULL, digest TEXT NOT NULL,
        schema_version INTEGER NOT NULL, cards TEXT NOT NULL,
        PRIMARY KEY(passage,model,digest,schema_version));
    CREATE VIRTUAL TABLE IF NOT EXISTS wording USING fts5(text);
    CREATE TABLE IF NOT EXISTS run(
        id INTEGER PRIMARY KEY, mode TEXT, threshold REAL, model TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS pair(
        id INTEGER PRIMARY KEY, run INTEGER REFERENCES run(id), q INTEGER REFERENCES revision(id),
        t INTEGER REFERENCES revision(id), state TEXT DEFAULT 'Pending', error TEXT,
        UNIQUE(run,q,t));
    CREATE TABLE IF NOT EXISTS finding(
        id INTEGER PRIMARY KEY, pair INTEGER REFERENCES pair(id),
        q INTEGER REFERENCES passage(id), t INTEGER REFERENCES passage(id),
        semantic REAL, lexical REAL, UNIQUE(pair,q,t));
    CREATE INDEX IF NOT EXISTS finding_pair ON finding(pair);
    CREATE TABLE IF NOT EXISTS review(
        finding INTEGER PRIMARY KEY REFERENCES finding(id), decision TEXT NOT NULL, note TEXT);
    CREATE TABLE IF NOT EXISTS narrative_judgment(
        finding INTEGER PRIMARY KEY REFERENCES finding(id), theme TEXT, action TEXT, outcome TEXT, relation TEXT);
    CREATE TABLE IF NOT EXISTS run_selection(
        run INTEGER REFERENCES run(id), side TEXT CHECK(side IN ('q','t')),
        rev INTEGER REFERENCES revision(id), PRIMARY KEY(run,side,rev));
    CREATE TABLE IF NOT EXISTS source_file(
        revision INTEGER REFERENCES revision(id), digest TEXT NOT NULL, name TEXT NOT NULL,
        data BLOB NOT NULL, PRIMARY KEY(revision,digest));
    CREATE TABLE IF NOT EXISTS editorial_report(
        id INTEGER PRIMARY KEY, module TEXT NOT NULL, title TEXT NOT NULL, payload TEXT NOT NULL,
        created TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS editor_activity(
        id INTEGER PRIMARY KEY, editor TEXT NOT NULL,
        action TEXT NOT NULL CHECK(action IN ('review','generate','accept','reject')),
        report INTEGER NOT NULL REFERENCES editorial_report(id) ON DELETE CASCADE,
        alternative INTEGER, revision INTEGER REFERENCES revision(id),
        created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS run_passage(
        run INTEGER REFERENCES run(id),side TEXT CHECK(side IN ('q','t')),pid INTEGER REFERENCES passage(id),
        PRIMARY KEY(run,side,pid));
    CREATE TABLE IF NOT EXISTS translation_link(
        source INTEGER REFERENCES revision(id), target INTEGER REFERENCES revision(id),
        source_language TEXT NOT NULL, target_language TEXT NOT NULL,
        PRIMARY KEY(source,target), CHECK(source!=target));
    CREATE TABLE IF NOT EXISTS rewrite(
        id INTEGER PRIMARY KEY, passage INTEGER NOT NULL REFERENCES passage(id), constraints_text TEXT,
        draft TEXT NOT NULL, model TEXT NOT NULL, accepted INTEGER REFERENCES revision(id));
    CREATE TABLE IF NOT EXISTS ballot(
        id INTEGER PRIMARY KEY, variants TEXT NOT NULL, winner INTEGER REFERENCES revision(id),
        rationale TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS launch_outcome(
        revision INTEGER REFERENCES revision(id), family TEXT NOT NULL,cohort TEXT NOT NULL,
        metric TEXT NOT NULL,released TEXT NOT NULL,observed TEXT NOT NULL,
        starters INTEGER NOT NULL,completers INTEGER NOT NULL,
        PRIMARY KEY(revision,cohort,metric));
    CREATE TABLE IF NOT EXISTS work_external_id(
        work TEXT NOT NULL REFERENCES work_settings(work) ON UPDATE CASCADE,
        external_id TEXT NOT NULL,
        PRIMARY KEY(external_id));
    CREATE INDEX IF NOT EXISTS work_external_id_work ON work_external_id(work);
    CREATE TABLE IF NOT EXISTS job_failures(
        id INTEGER PRIMARY KEY,
        draft_id TEXT NOT NULL,
        timestamp TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        error_type TEXT NOT NULL,
        traceback_hash TEXT NOT NULL);
    CREATE INDEX IF NOT EXISTS job_failures_draft ON job_failures(draft_id);
    CREATE TABLE IF NOT EXISTS review_job(
        id INTEGER PRIMARY KEY, editor TEXT NOT NULL, model TEXT NOT NULL,
        draft INTEGER NOT NULL REFERENCES revision(id), inputs TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('queued','running','cancelled','failed','interrupted','complete')),
        stage TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0, total INTEGER NOT NULL DEFAULT 0,
        report INTEGER UNIQUE REFERENCES editorial_report(id) ON DELETE CASCADE,
        error TEXT, created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, heartbeat REAL NOT NULL);
    CREATE INDEX IF NOT EXISTS review_job_owner ON review_job(editor,id);
    CREATE TABLE IF NOT EXISTS api_usage(
        id INTEGER PRIMARY KEY, created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        model TEXT NOT NULL, outcome TEXT NOT NULL,
        input_tokens INTEGER, output_tokens INTEGER, reasoning_tokens INTEGER, estimated_usd REAL);
    """)
    with db:
        db.execute("BEGIN IMMEDIATE")
        if "suspense" not in {r[1] for r in db.execute("PRAGMA table_info(response)")}:
            db.execute("ALTER TABLE response ADD COLUMN suspense INTEGER CHECK(suspense BETWEEN 1 AND 5)")
        if "include_camera" not in {r[1] for r in db.execute("PRAGMA table_info(run)")}:
            # The first schema always included camera blocks. Preserve those saved runs.
            db.execute("ALTER TABLE run ADD COLUMN include_camera INTEGER NOT NULL DEFAULT 1")
        if "language" not in {r[1] for r in db.execute("PRAGMA table_info(revision)")}:
            db.execute("ALTER TABLE revision ADD COLUMN language TEXT NOT NULL DEFAULT ''")
        if "cue" not in {r[1] for r in db.execute("PRAGMA table_info(passage)")}:
            db.execute("ALTER TABLE passage ADD COLUMN cue TEXT NOT NULL DEFAULT ''")
        scene_fields = {r[1] for r in db.execute("PRAGMA table_info(scene_outcome)")}
        for column in ("session_duration_s", "replay_count"):
            if column not in scene_fields:
                db.execute(f"ALTER TABLE scene_outcome ADD COLUMN {column} INTEGER")
    return db


def assign_role(db, work, role):
    """Set an import's purpose in the same transaction as the source revision."""
    if role not in {"draft", "reference", "example"}:
        raise ValueError("Unknown story role.")
    existing = db.execute("SELECT role FROM work_role WHERE work=?", (work,)).fetchone()
    if existing:
        if existing[0] != role:
            raise ValueError(f"This title belongs to a {existing[0]}. Use a different story title.")
        return
    if db.execute("SELECT 1 FROM collector_source c JOIN revision r ON r.id=c.revision WHERE r.work=?", (work,)).fetchone():
        raise ValueError("This title belongs to the reference catalogue. Use a different story title.")
    if role == "example" and db.execute("SELECT 1 FROM revision WHERE work=?", (work,)).fetchone():
        raise ValueError("A story already uses this example title. Your text has been preserved.")
    db.execute("INSERT INTO work_role VALUES(?,?)", (work, role))


def ingest(db, work, part, source, fmt="Auto", *, manage_transaction=True, language="", role=None):
    work, part = work.strip(), part.strip()
    if not work or not part:
        raise ValueError("Work and part names are required.")
    automatic = fmt == "Auto"
    if automatic:
        fmt = detect(source)
    digest = sha256(source.encode()).hexdigest()
    with db if manage_transaction else nullcontext():
        if role:
            assign_role(db, work, role)
        if automatic and fmt == SCENE_SCRIPT:
            # An auto-import of these same bytes previously used the plain-text detector.
            # Prefer an explicitly imported new parse, otherwise reuse the published revision.
            legacy = plain_format([line.strip() for line in source.splitlines() if line.strip()])
            existing = db.execute("""SELECT id FROM revision WHERE work=? AND part=? AND hash=?
                AND format IN (?,?) ORDER BY (format=?) DESC LIMIT 1""",
                (work, part, digest, fmt, legacy, fmt)).fetchone()
            if existing:
                return existing[0]
        fmt, passages = parse(source, fmt)
        if not passages:
            raise ValueError(f"No searchable passages in {part}.")
        cur = db.execute("INSERT OR IGNORE INTO revision(work,part,hash,source,format,language) VALUES(?,?,?,?,?,?)",
                         (work, part, digest, source, fmt,language.strip()))
        if not cur.rowcount:
            return db.execute("SELECT id FROM revision WHERE work=? AND part=? AND hash=? AND format=?",
                              (work, part, digest, fmt)).fetchone()[0]
        rev = cur.lastrowid
        for p in passages:
            pid = db.execute("INSERT INTO passage(rev,start,end,channel,scene,speaker,emotion,timing,cue) VALUES(?,?,?,?,?,?,?,?,?)",
                             (rev, *astuple(p))).lastrowid
            db.execute("INSERT INTO wording(rowid,text) VALUES(?,?)", (pid, source[p.start:p.end]))
    return rev


def part_order(row):
    return tuple(int(token) if i % 2 else token.casefold()
                 for i, token in enumerate(re.split(r"(\d+)", row["part"])))


def latest(db):
    return db.execute("""SELECT max(id) AS id, work,part FROM revision
                         GROUP BY work,part ORDER BY work,part""").fetchall()


def passages(db, rev):
    return db.execute("""SELECT p.*, substr(r.source,p.start+1,p.end-p.start) AS text
                         FROM passage p JOIN revision r ON p.rev=r.id
                         WHERE rev=? ORDER BY p.start""", (rev,)).fetchall()


def preview_parse(db, rev):
    """Map the current parser's offsets back to immutable stored passage IDs."""
    revision = db.execute("SELECT format,source FROM revision WHERE id=?", (rev,)).fetchone()
    if revision is None:
        raise ValueError("Unknown source revision.")
    fmt, source = revision
    if fmt in ("Prose", "Dialogue") and detect(source) == SCENE_SCRIPT:
        fmt = SCENE_SCRIPT
    fmt, current = parse(source, fmt)
    saved = db.execute("SELECT id,start,end FROM passage WHERE rev=? ORDER BY start", (rev,)).fetchall()
    rows = []
    first = 0
    for span in current:
        while first < len(saved) and saved[first]["end"] <= span.start:
            first += 1
        i = first
        overlaps = []
        while i < len(saved) and saved[i]["start"] < span.end:
            overlaps.append(saved[i]["id"])
            i += 1
        rows.append(dict(stored_passage_ids=overlaps, start=span.start, end=span.end, channel=span.channel,
                         scene=span.scene, speaker=span.speaker, text=source[span.start:span.end]))
    return fmt, rows


def set_external_id(db, work: str, external_id: str, *, manage_transaction=True) -> None:
    """Associate a stable external_id with a work title (A5).
    The same external_id may not be claimed by a different title.
    Re-assigning the same (work, external_id) pair is a no-op.
    """
    work = work.strip()
    external_id = external_id.strip()
    if not work or not external_id:
        raise ValueError("Work title and external_id are both required.")
    with db if manage_transaction else nullcontext():
        db.execute("INSERT OR IGNORE INTO work_settings(work) VALUES(?)", (work,))
        existing = db.execute(
            "SELECT work FROM work_external_id WHERE external_id=?", (external_id,)
        ).fetchone()
        if existing and existing["work"] != work:
            raise ValueError(
                f"external_id {external_id!r} is already claimed by {existing['work']!r}."
            )
        db.execute(
            "INSERT OR IGNORE INTO work_external_id(work, external_id) VALUES(?,?)",
            (work, external_id),
        )


def resolve_external_id(db, external_id: str) -> list[str]:
    """Return every work title linked to this external_id (A5)."""
    rows = db.execute(
        "SELECT work FROM work_external_id WHERE external_id=?", (external_id.strip(),)
    ).fetchall()
    return [r["work"] for r in rows]


def record_job_failure(db, draft_id: str, error_type: str, traceback_text: str) -> int:
    """Insert a durable failure record for a draft analysis job (A12).
    Returns the new failure row id.
    """
    import hashlib
    from datetime import datetime, timezone
    tb_hash = hashlib.sha256(traceback_text.encode()).hexdigest()
    ts = datetime.now(timezone.utc).isoformat()
    with db:
        return db.execute(
            "INSERT INTO job_failures(draft_id, timestamp, error_type, traceback_hash)"
            " VALUES(?,?,?,?)",
            (str(draft_id), ts, str(error_type), tb_hash),
        ).lastrowid


def query_job_failures(db, draft_id: str | None = None) -> list:
    """Return job failure records, optionally filtered to a draft_id (A12)."""
    if draft_id:
        rows = db.execute(
            "SELECT * FROM job_failures WHERE draft_id=? ORDER BY id DESC",
            (str(draft_id),),
        ).fetchall()
    else:
        rows = db.execute(
            "SELECT * FROM job_failures ORDER BY id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def import_examples(db, root=ROOT):
    files = sorted(root.glob("*/episode-*.txt"))
    imported = []
    for path in files:
        if path.parent.name in ("data", "models", "tests"):
            continue
        imported.append(ingest(db, path.parent.name, path.stem, path.read_bytes().decode("utf-8-sig")))
    return imported


class Vault:
    """Wrapper around Vault database connection and queries."""

    def __init__(self, folder=DATA):
        self.folder = Path(folder) if folder else DATA

    def connect(self):
        return connect(self.folder)

    def list_works(self) -> list:
        with closing(connect(self.folder)) as db:
            rows = db.execute("SELECT DISTINCT work, format FROM revision ORDER BY work").fetchall()
            return [{"id": r["work"], "title": r["work"], "format": r["format"]} for r in rows]

    def list_parts(self, work: str) -> list:
        with closing(connect(self.folder)) as db:
            rows = db.execute("SELECT DISTINCT part FROM revision WHERE work=? ORDER BY part", (work,)).fetchall()
            return [r["part"] for r in rows]

    def passage_count(self) -> int:
        with closing(connect(self.folder)) as db:
            row = db.execute("SELECT COUNT(*) as c FROM passage").fetchone()
            return row["c"] if row else 0

    def reviewed_event_count(self) -> int:
        with closing(connect(self.folder)) as db:
            row = db.execute("SELECT COUNT(*) as c FROM event_review").fetchone()
            return row["c"] if row else 0

    def trope_review_count(self) -> int:
        return 0

    def get_reviewed_events(self, work_id: str | None = None) -> list:
        with closing(connect(self.folder)) as db:
            query = """
                SELECT er.id, er.cards, er.origin, p.rev, r.work, r.part, p.scene, p.speaker
                FROM event_review er
                JOIN passage p ON er.passage = p.id
                JOIN revision r ON p.rev = r.id
            """
            params = []
            if work_id:
                query += " WHERE r.work = ?"
                params.append(work_id)
            rows = db.execute(query, params).fetchall()
            out = []
            for r in rows:
                import json
                try:
                    cards = json.loads(r["cards"])
                except Exception:
                    cards = []
                for c in cards:
                    out.append({
                        "id": r["id"],
                        "work": r["work"],
                        "part": r["part"],
                        "scene": r["scene"],
                        "speaker": r["speaker"],
                        "event_type": c.get("event", "unknown") if isinstance(c, dict) else str(c),
                        "actor": c.get("actor", r["speaker"] or "") if isinstance(c, dict) else "",
                        "quote": c.get("quote", "") if isinstance(c, dict) else "",
                        "episode_index": 1,
                    })
            return out
