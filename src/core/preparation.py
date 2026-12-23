"""Shared, single-worker catalogue preparation for one running application."""
from contextlib import closing
from threading import Event, Lock, Thread

from . import intelligence, vault


class Preparation:
    def __init__(self):
        self._lock = Lock()
        self._cancel = Event()
        self._state = {"state": "idle"}

    def snapshot(self):
        with self._lock:
            return self._state.copy()

    def stop(self):
        self._cancel.set()

    def start(self, folder, index):
        with self._lock:
            if self._state["state"] == "running":
                return False
            self._cancel.clear()
            self._state = dict(state="running", model=index.collection, completed=0, total=0)
            try:
                Thread(target=self._run, args=(folder, index), daemon=True, name="catalogue-preparation").start()
            except RuntimeError:
                self._state["state"] = "failed"
                raise
        return True

    def _run(self, folder, index):
        def progress(completed, total, _name):
            with self._lock:
                self._state.update(completed=completed, total=total)
            if self._cancel.is_set() and completed < total:
                raise InterruptedError()

        try:
            with closing(vault.connect(folder)) as db:
                result = intelligence.prepare_catalogue(db, index, progress)
            final = dict(state="complete", **result)
        except InterruptedError:
            final = dict(state="stopped")
        except Exception as exc:
            # No manuscript, title, SQL or local file names in shared job status.
            final = dict(state="failed", error=type(exc).__name__)
        with self._lock:
            self._state.update(final)
