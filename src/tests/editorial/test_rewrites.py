"""Verify the editor's generation boundary with synthetic text and no external requests."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.core import editorial, example, intelligence, usage, vault
from src.engine import reporting


def edits():
    return [
        dict(title=f"Option {i}", suggestion=f"Alternative consequence {i}.",
             replacement=f"Maya handed the staff a petition with {i} signatures.",
             continuity_check="Check how Arjun responds.")
        for i in range(1, 4)
    ]


def turns():
    additions = ("Maya rejected the offer.", "Maya confessed her fear.", "Maya asked, “Stay or leave?”")
    return [dict(title=p["title"], suggestion=p["suggestion"], continuation=addition,
                 continuity_check=p["continuity_check"]) for p, addition in zip(edits(), additions, strict=True)]


class RewriteTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.db = vault.connect(self.folder)
        self.addCleanup(self.db.close)
        self.enterContext(patch.dict(os.environ, {"GEMINI_API_KEY": "synthetic-key", "GOOGLE_API_KEY": "",
                                                   "NARRATIVEIQ_LOCAL_ONLY": "0",
                                                   "GEMINI_MODEL": "", "OLLAMA_MODEL": ""}))
        self.local = self.enterContext(patch.object(editorial, "local_models", return_value=["local-editor"]))
        self.generate = self.enterContext(patch.object(editorial, "generate",
                                                      return_value=json.dumps({"alternatives": edits()})))
        self.client = self.enterContext(patch("google.genai.Client"))
        self.remote = self.client.return_value.__enter__.return_value.models.generate_content
        self.remote.return_value.text = json.dumps({"alternatives": turns()})

    def report(self):
        draft, refs = example.prepare(self.db)
        return intelligence.analyze(self.db, intelligence.WordingIndex(), example.DRAFT,
                                    revisions=draft, scope=refs)

    def test_only_excerpts_and_action_hints_leave_the_vault(self):
        report = self.report()
        self.remote.assert_not_called()
        row = report["ranked"][0]
        source = row["suggestions"][0]
        malicious = [dict(plan, draft={"revision": -1}, method="untrusted", replacement="Erase this scene.")
                     for plan in turns()]
        self.remote.return_value.text = json.dumps({"alternatives": malicious})
        intelligence.generate_rewrites(row)
        self.local.assert_not_called()
        sent = self.remote.call_args.kwargs
        self.assertEqual(sent["model"], reporting.DEFAULT_GEMINI_MODEL)
        self.assertEqual(row["rewrite_prompt_version"], reporting.GEMINI_PROMPT_VERSION)
        self.assertEqual(json.loads(sent["contents"]), {
            "draft": source["draft"]["quote"], "reference": source["archive"]["quote"],
            "focus": "event", "shared_actions": [m["event_type"] for m in row["decision_chain"]["matches"]]})
        for plan in row["suggestions"]:
            self.assertEqual(plan["draft"], source["draft"])
            self.assertEqual(plan["later_evidence"], source["later_evidence"])
            self.assertIn("Google Gemini", plan["method"])
        rid = intelligence.save_run(self.db, report)
        restored = intelligence.export_run(self.db, rid)
        self.assertNotIn("synthetic-key", json.dumps(restored))
        self.assertEqual(restored["ranked"][0]["suggestions"][0]["replacement"],
                         source["draft"]["quote"] + " " + turns()[0]["continuation"])
        with self.assertRaisesRegex(ValueError, "already"):
            intelligence.generate_for_saved(self.db, rid, row["work"])
        self.remote.assert_called_once()

    def test_bad_gemini_output_uses_local_model(self):
        row = self.report()["ranked"][0]
        self.remote.return_value.text = '{"alternatives":[]}'
        intelligence.generate_rewrites(row)
        self.assertIn("Local Ollama", row["suggestions"][0]["method"])
        self.assertIn("unusable", row["rewrite_status"])
        self.generate.assert_called_once()

    def test_verified_scene_comparison_does_not_rank_or_change_source(self):
        row = self.report()["ranked"][0]
        score = row["ranking_score"]
        source = row["suggestions"][0]
        comparison = dict(relation="unclear", draft_quote=source["draft"]["quote"],
                          reference_quote=source["archive"]["quote"], reason="The outcome remains unresolved.")
        self.remote.return_value.text = json.dumps(dict(comparison=comparison, alternatives=turns()))
        intelligence.generate_rewrites(row)
        self.assertEqual(row["scene_assessment"], comparison)
        self.assertEqual(row["ranking_score"], score)
        self.assertEqual(row["suggestions"][0]["draft"], source["draft"])
        self.remote.assert_called_once()

    def test_offline_and_unusable_edits_leave_prompts_intact(self):
        row = self.report()["ranked"][0]
        previous = row["suggestions"]
        os.environ["GEMINI_API_KEY"] = ""
        self.generate.return_value = "not JSON"
        intelligence.generate_rewrites(row)
        self.remote.assert_not_called()
        self.assertIs(row["suggestions"], previous)
        self.assertIn("local editorial prompts", row["rewrite_status"])
        self.local.reset_mock()
        intelligence.generate_rewrites({"suggestions": []})
        self.local.assert_not_called()

    def test_reject_invalid_and_copied_replacements(self):
        for replacement in ("", "DRAFT", "  other   excerpt ", edits()[1]["replacement"], "bad\x00text"):
            plans = edits()
            plans[0]["replacement"] = replacement
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                reporting.parse_edits(json.dumps({"alternatives": plans}), "Draft", "Other excerpt")

    def test_failure_does_not_leak_key_and_saved_decision_is_protected(self):
        report = self.report()
        row = report["ranked"][0]
        self.remote.side_effect = RuntimeError("synthetic-key")
        self.local.return_value = []
        rid = intelligence.save_run(self.db, report)
        intelligence.generate_for_saved(self.db, rid, row["work"])
        saved = intelligence.export_run(self.db, rid)
        self.assertNotIn("synthetic-key", json.dumps(saved))
        self.assertIn("Gemini was unavailable", saved["ranked"][0]["rewrite_status"])
        intelligence.decide(self.db, rid, row["work"], 0, None)
        with self.assertRaisesRegex(ValueError, "decision"):
            intelligence.generate_for_saved(self.db, rid, row["work"])
        self.remote.assert_called_once()

    def test_dashboard_autogenerates_once_and_waits_for_acceptance(self):
        from streamlit.testing.v1 import AppTest
        from src.interface import input_page

        connect = vault.connect
        self.remote.return_value.usage_metadata = SimpleNamespace(
            prompt_token_count=100, candidates_token_count=80, thoughts_token_count=20)
        with patch.object(vault, "connect", side_effect=lambda: connect(self.folder)), \
                patch.dict(os.environ, {"NARRATIVEIQ_INPUT_USD_PER_MILLION": "1",
                                        "NARRATIVEIQ_OUTPUT_USD_PER_MILLION": "2"}), \
                patch.object(input_page, "_model_available", side_effect=lambda key: key == "wording"):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[3] / "app.py"), default_timeout=60).run()
            app.button(key="example_review").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(self.db.execute("SELECT count(*) FROM catalogue_decision").fetchone()[0], 0)
            app.sidebar.button(key="nav_Recommendations").click().run()
            field = next(w for w in app.text_area if w.label == "Edited replacement passage")
            self.assertEqual(field.value, "Maya revealed her identity at the board meeting. " + turns()[0]["continuation"])
            self.assertTrue(any(turns()[0]["continuation"] == t.value for t in app.text))
            next(w for w in app.button if w.label == "Accept edited passage").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            accepted = self.db.execute("SELECT status,revision FROM catalogue_decision").fetchone()
            self.assertEqual(accepted["status"], "Accepted")
            new_text = self.db.execute("SELECT source FROM revision WHERE id=?", (accepted["revision"],)).fetchone()[0]
            self.assertIn(field.value, new_text)
            app.sidebar.button(key="nav_Results").click().run()
            app.sidebar.button(key="nav_Library").click().run()
            app.checkbox(key="api_usage_today").check().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("USD 0.000300" in m.value for m in app.markdown))
            row, = usage.summary(self.db)
            self.assertEqual((row["attempts"], row["failures"], row["unconfirmed"]), (1, 0, 0))
            self.remote.assert_called_once()
