"""Local Phase 5 checks with isolated Vaults and no provider requests."""
from contextlib import closing
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

from src.core import backup, intelligence, manuscript_upload, review_jobs, usage, vault
from src.interface import launch


class LocalReviews(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.root / "vault"
        self.db = self.enterContext(closing(vault.connect(self.folder)))
        self.worker = review_jobs.ReviewWorker(self.folder)
        self.addCleanup(self.worker.wait, 20)
        self.index = intelligence.WordingIndex()
        self.draft = intelligence.import_parts(self.db, "Night bus", [
            ("1", "Ira protected Leo. Leo lied to Ira."),
            ("2", "Ira confronted Leo. Leo revealed a letter.")], role="draft")
        self.ref = intelligence.import_parts(self.db, "Last boat", [
            ("1", "Iris protected Ron. Ron lied to Iris."),
            ("2", "Iris confronted Ron. Ron revealed a key.")], role="reference")

    def submit(self, owner="a"):
        return self.worker.submit(self.db, "wording", self.index, "Night bus", self.draft, None, 5, "hybrid", owner)

    def latest(self, owner="a"):
        return review_jobs.recent(self.db, owner)[0]

    def test_queued_editors_and_restore(self):
        with patch.object(intelligence, "generate_rewrites", side_effect=AssertionError("background API call")):
            self.submit()
            self.submit("b")
            self.assertTrue(self.worker.wait(30))
        a, b = self.latest(), self.latest("b")
        self.assertEqual((a["state"], b["state"]), ("complete", "complete"))
        self.assertNotEqual(a["report"], b["report"])
        self.assertEqual(len(review_jobs.recent(self.db, "a")), 1)
        self.assertEqual([r[0] for r in self.db.execute("SELECT editor FROM editor_activity ORDER BY id")], ["a", "b"])
        self.assertFalse(review_jobs.cancel(self.db, a["id"], "a"))
        backup.backup(self.folder / "vault.sqlite", self.root / "copy.sqlite")
        backup.restore(self.root / "copy.sqlite", self.root / "restored")
        with closing(vault.connect(self.root / "restored")) as restored:
            self.assertEqual(intelligence.export_run(restored, a["report"])["query_revisions"], self.draft)

    def test_cancel_is_scoped_and_retry_uses_pinned_revisions(self):
        began, allow = Event(), Event()
        original = self.index.vectors

        def pause(rows):
            began.set()
            allow.wait(12)
            return original(rows)

        with patch.object(self.index, "vectors", side_effect=pause):
            job = self.submit()
            try:
                self.assertTrue(began.wait(10))
                self.assertEqual(self.latest()["state"], "running")
                self.assertFalse(review_jobs.cancel(self.db, job, "b"))
                self.assertTrue(review_jobs.cancel(self.db, job, "a"))
                self.assertEqual(self.latest()["state"], "cancelled")
            finally:
                allow.set()
            self.assertTrue(self.worker.wait(20))
        self.assertEqual(self.db.execute("SELECT count(*) FROM editorial_report").fetchone()[0], 0)
        intelligence.import_parts(self.db, "Night bus", [("1", "A replacement.")], role="draft")
        intelligence.import_parts(self.db, "New reference", [("1", "Another title.")], role="reference")
        with self.assertRaises(ValueError):
            self.worker.retry(self.db, job, self.index, "b")
        self.worker.retry(self.db, job, self.index, "a")
        self.assertTrue(self.worker.wait(20))
        report = intelligence.export_run(self.db, self.latest()["report"])
        self.assertEqual(report["query_revisions"], self.draft)
        self.assertEqual(report["candidates_searched"], 1)

    def test_failed_write_is_atomic_and_private(self):
        original = intelligence.insert_run

        def broken(*a, **kw):
            original(*a, **kw)
            raise ValueError("private text or API key")

        with patch.object(intelligence, "insert_run", side_effect=broken):
            job = self.submit()
            self.assertTrue(self.worker.wait(30))
        self.assertEqual(self.latest()["state"], "failed")
        for table in ("editorial_report", "editor_activity"):
            self.assertEqual(self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)
        failures = vault.query_job_failures(self.db)
        self.assertEqual(len(failures), 1)
        self.assertNotIn("private text", str([self.latest(), *map(dict, failures)]))
        self.worker.retry(self.db, job, self.index, "a")
        self.assertTrue(self.worker.wait(30))
        self.assertEqual(self.latest()["state"], "complete")

    def test_expired_lease_and_withdrawn_reference(self):
        with patch.object(self.worker, "_execute"):
            job = self.submit()
            self.assertTrue(self.worker.wait(10))
        self.assertEqual(self.latest()["state"], "queued")
        with self.db:
            self.db.execute("UPDATE review_job SET heartbeat=0,state='running'")
        self.assertEqual(self.latest()["state"], "interrupted")
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO work_settings(work,withdrawn) VALUES('Last boat',1)")
        with self.assertRaisesRegex(ValueError, "withdrawn"):
            self.worker.retry(self.db, job, self.index, "a")

    def test_usage_covers_unknown_cost_and_unsaved_attempts(self):
        row = {"suggestions": [{"draft": {"quote": "Ira forgave Leo."},
                                "archive": {"quote": "Iris forgave Ron."}, "kind": "event"}]}
        def unavailable(*args, **kwargs):
            kwargs["usage"].update(input_tokens=20, output_tokens=50, reasoning_tokens=5, estimated_usd=.003)
            raise RuntimeError("Gemini returned unusable edits.")

        with patch("src.engine.reporting.gemini_key", return_value="fake"), \
             patch("src.engine.reporting.hosted_alternatives", side_effect=unavailable), \
             patch("src.core.editorial.local_models", return_value=[]):
            intelligence.generate_rewrites(row, db=self.db)
        model = row["gemini_usage"][0]["model"]
        usage.finish(self.db, usage.start(self.db, model), True, {})
        usage.start(self.db, model)
        stats, = usage.summary(self.db, today=True)
        self.assertEqual((stats["attempts"], stats["measured"], stats["priced"]), (3, 1, 1))
        self.assertEqual((stats["failures"], stats["unconfirmed"]), (1, 1))
        self.assertAlmostEqual(stats["estimate"], .003)
        self.assertNotIn("forgave", json.dumps(stats))

    def test_local_launcher_ignores_cloud_keys_and_address_override(self):
        with patch.object(sys, "argv", ["app.py", "--local-only"]), \
             patch.dict(os.environ, {"GEMINI_API_KEY": "unused"}), patch("subprocess.call") as call:
            launch.main()
            self.assertIn("--server.address=127.0.0.1", call.call_args.args[0])
            env = call.call_args.kwargs["env"]
            self.assertEqual(env["NARRATIVEIQ_LOCAL_ONLY"], "1")
            self.assertFalse(env["GEMINI_API_KEY"])
            sys.argv.append("--server.address=0.0.0.0")
            with self.assertRaises(SystemExit):
                launch.main()

    def test_dashboard_queue_refresh_reopen_and_sign_out(self):
        from streamlit.testing.v1 import AppTest
        from src.interface import access, operations

        path = self.root / "keys.json"
        access.initialize(path, editors=["a", "b"])
        values = json.loads(path.read_text(encoding="utf8"))
        connect = vault.connect
        with patch.dict(os.environ, {"NARRATIVEIQ_ACCESS_FILE": str(path),
                                     "NARRATIVEIQ_LOCAL_ONLY": "1", "GEMINI_API_KEY": "unused"}), \
                patch.object(vault, "connect", side_effect=lambda folder=self.folder: connect(folder)), \
                patch.object(operations, "_worker", return_value=self.worker), \
                patch("src.interface.input_page._model_available", return_value=False), \
                patch("src.core.intelligence.generate_rewrites", side_effect=AssertionError("not in background")):
            app = AppTest.from_file(str(Path(__file__).parents[3] / "app.py"), default_timeout=45).run()

            def widget(kind, label):
                return next(w for w in getattr(app, kind) if w.label == label)

            widget("text_input", "Access key").set_value(values["editor:a"])
            widget("button", "Sign in").click().run()
            widget("segmented_control", "Upload method").set_value("Paste text").run()
            widget("text_area", "Draft manuscript").set_value("Ira protected Leo. Leo confronted Ira.").run()
            widget("text_input", "Draft title").set_value("Background draft")
            widget("button", "Run in background").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(self.worker.wait(30))
            widget("button", "Refresh comparisons").click().run()
            widget("button", "Open saved result").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["workspace"], "Results")
            self.assertEqual(self.latest()["state"], "complete")
            widget("button", "Sign out").click().run()
            self.assertFalse(any(b.key and b.key.startswith("nav_") for b in app.sidebar.button))
            widget("text_input", "Access key").set_value(values["editor:b"])
            widget("button", "Sign in").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(any(b.label == "Open saved result" for b in app.button))

    def test_nested_document_size_limit_before_parser(self):
        buffer = BytesIO()
        with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as out:
            out.writestr("word/document.xml", b"x" * 2000)
        doc = SimpleNamespace(name="episode.docx", size=len(buffer.getvalue()), getvalue=buffer.getvalue)
        with patch.object(manuscript_upload, "MAX_TEXT_BYTES", 1000):
            with self.assertRaisesRegex(ValueError, "expanded DOCX"):
                manuscript_upload.read_uploads([doc])
