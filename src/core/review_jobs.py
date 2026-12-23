"""Single-process, local-only comparisons. SQLite pins inputs and owns final results."""
from collections import deque
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from threading import Lock, Thread
import time
import traceback

from . import intelligence, vault


LEASE_SECONDS = 90
MAX_PENDING = 8


def _recover(db):
    # A second browser may be observing a live job. Only expire abandoned leases.
    cutoff = time.time() - LEASE_SECONDS
    with db:
        db.execute("""UPDATE review_job SET state='interrupted',stage='Worker stopped'
                      WHERE state IN ('queued','running') AND heartbeat < ?""", (cutoff,))


def recent(db, editor):
    _recover(db)
    return [dict(r) for r in db.execute("""
        SELECT j.id,j.state,j.stage,j.done,j.total,j.model,j.created,j.report,j.error,r.work
        FROM review_job j JOIN revision r ON r.id=j.draft
        WHERE j.editor=? ORDER BY j.id DESC LIMIT 12""", (editor or "",))]


def cancel(db, job, editor):
    """Cancellation and final save compete for the same SQLite write lock."""
    with db:
        return db.execute("""
            UPDATE review_job SET state='cancelled',stage='Stopped'
            WHERE id=? AND editor=? AND state IN ('queued','running')""",
            (job, editor or "")).rowcount == 1


def _resolve(db, inputs):
    def title(ids):
        row = db.execute("SELECT work FROM revision WHERE id=?", (ids[0],)).fetchone()
        if not row:
            raise ValueError("A selected revision is no longer available.")
        return row[0]

    work = title(inputs["draft"])
    scope = {title(ids): ids for ids in inputs["references"]}
    blocked = {r[0] for r in db.execute("SELECT work FROM work_settings WHERE withdrawn=1")}
    if work in blocked or blocked.intersection(scope):
        raise ValueError("A selected work is withdrawn. Start a new comparison.")
    return work, scope


class ReviewWorker:
    """One queue per Vault in the desktop application. Never share a UI connection."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.pending = deque()
        self.lock = Lock()
        self.active = False
        self.thread = None

    def wait(self, timeout=None):
        """Wait for the current queue to drain when used outside Streamlit."""
        with self.lock:
            thread = self.thread
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def submit(self, db, model, index, work, revisions, scope, top_k, reranker, editor=None):
        scope = intelligence.catalogue_scope(db, work) if scope is None else scope
        targets = [list(ids) for name, ids in scope.items() if name != work and ids]
        if not revisions or not targets:
            raise ValueError("Choose a draft and at least one other reference.")
        inputs = dict(draft=list(revisions), references=targets, top_k=top_k, reranker=reranker)
        return self._enqueue(db, model, index, inputs, editor)

    def retry(self, db, job, index, editor=None):
        _recover(db)
        row = db.execute("""SELECT inputs,model FROM review_job WHERE id=? AND editor=?
                            AND state IN ('failed','cancelled','interrupted')""",
                         (job, editor or "")).fetchone()
        if not row:
            raise ValueError("This job is unavailable for retry.")
        return self._enqueue(db, row["model"], index, json.loads(row["inputs"]), editor)

    def _enqueue(self, db, model, index, inputs, editor):
        filename = db.execute("PRAGMA database_list").fetchone()[2]
        if not filename or Path(filename).resolve() != self.folder / "vault.sqlite":
            raise ValueError("The worker must use the same on-disk Vault.")
        _resolve(db, inputs)
        with self.lock:
            if len(self.pending) >= MAX_PENDING:
                raise ValueError("The local queue is full. Wait for one comparison to finish.")
            with db:
                job = db.execute("""
                    INSERT INTO review_job(editor,model,draft,inputs,state,stage,total,heartbeat)
                    VALUES(?,?,?,?,'queued','Waiting',?,?)""",
                    (editor or "", model, inputs["draft"][0], json.dumps(inputs),
                     len(inputs["references"]), time.time())).lastrowid
            self.pending.append((job, index))
            if not self.active:
                self.active = True
                try:
                    self.thread = Thread(target=self._drain, name="review-queue", daemon=True)
                    self.thread.start()
                except RuntimeError:
                    self.thread = None
                    self.pending.pop()
                    self.active = False
                    cancel(db, job, editor)
                    raise
        return job

    def _drain(self):
        while True:
            with self.lock:
                if not self.pending:
                    self.active = False
                    return
                job, index = self.pending.popleft()
            # A model call may take minutes with no progress callback. Keep all leases alive.
            task = Thread(target=self._execute, args=(job, index), name="local-comparison", daemon=True)
            try:
                task.start()
            except RuntimeError:
                # No worker claimed this job. Expiry makes it recoverable on the next visit.
                continue
            while task.is_alive():
                task.join(timeout=10)
                if not task.is_alive():
                    break
                with self.lock:
                    jobs = [job, *(i for i, _ in self.pending)]
                try:
                    with closing(vault.connect(self.folder)) as db, db:
                        db.executemany("""UPDATE review_job SET heartbeat=? WHERE id=?
                                          AND state IN ('queued','running')""", [(time.time(), i) for i in jobs])
                except sqlite3.Error:
                    # A transient busy connection can recover on the next heartbeat.
                    continue

    def _execute(self, job, index):
        with closing(vault.connect(self.folder)) as db:
            def progress(stage, done, total):
                with db:
                    updated = db.execute("""UPDATE review_job SET stage=?,done=?,total=?,heartbeat=?
                                            WHERE id=? AND state='running'""",
                                         (stage, done, total, time.time(), job))
                    if not updated.rowcount:
                        raise InterruptedError()

            with db:
                claim = db.execute("""UPDATE review_job SET state='running',stage='Reading draft',heartbeat=?
                                      WHERE id=? AND state='queued'""", (time.time(), job))
                if not claim.rowcount:
                    return
            row = db.execute("SELECT inputs,editor FROM review_job WHERE id=?", (job,)).fetchone()
            try:
                inputs = json.loads(row["inputs"])
                work, scope = _resolve(db, inputs)
                report = intelligence.analyze(
                    db, index, work, inputs["top_k"], revisions=inputs["draft"], scope=scope,
                    reranker=inputs["reranker"],
                    progress=lambda n, total, _: progress("Searching references", n, total) if n < total else None,
                    detail_progress=lambda n, total: progress("Comparing finalists", n, total))
                # Never call a provider from a queued job or replay a paid request after a restart.
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    if not db.execute("SELECT 1 FROM review_job WHERE id=? AND state='running'", (job,)).fetchone():
                        return
                    _resolve(db, inputs)
                    rid = intelligence.insert_run(db, report, editor=row["editor"])
                    db.execute("""UPDATE review_job SET state='complete',stage='Saved',report=?,done=total
                                  WHERE id=?""", (rid, job))
            except Exception as exc:
                db.rollback()
                with db:
                    changed = db.execute("""UPDATE review_job SET state='failed',error=?,stage='Failed'
                                            WHERE id=? AND state='running'""", (type(exc).__name__, job))
                if changed.rowcount:
                    vault.record_job_failure(db, f"review-{job}", type(exc).__name__, traceback.format_exc())
