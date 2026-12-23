"""Regression checks for a disguised retelling, an almost-verbatim distractor and edition isolation."""
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.core import audience, example, imports, intelligence, vault
from src.core.parser import LEGACY_FORMATS as STORY_FORMATS
from src.interface import input_page


class DecisionChainTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = vault.connect(folder.name)
        self.addCleanup(self.db.close)
        self.index = intelligence.WordingIndex()

    def test_hidden_identity_beats_same_location_and_vocabulary(self):
        draft, refs = example.prepare(self.db)
        self.assertEqual(intelligence.catalogue_scope(self.db, ""), {})
        for k in (1, 3):
            with self.subTest(k=k):
                report = intelligence.analyze(self.db, self.index, example.DRAFT, k, revisions=draft, scope=refs)
                best = report["ranked"][0]
                self.assertEqual(best["work"], example.RETELLING)
                self.assertGreater(best["semantic_rank"], 1)
                matches = best["decision_chain"]["matches"]
                self.assertEqual(report["draft"]["events"][0]["stage"], "exposition")
                self.assertEqual([m["event_type"] for m in matches],
                                 ["concealed identity", "rejection", "protection", "romance", "revelation", "reconciliation"])
                for match in matches:
                    for side in ("draft", "archive"):
                        cite = match[side]
                        text = self.db.execute("SELECT source FROM revision WHERE id=?", (cite["revision"],)).fetchone()[0]
                        self.assertEqual(text[cite["start"]:cite["end"]], cite["quote"])
                self.assertEqual(len({s["suggestion"] for s in best["suggestions"]}), 3)
                self.assertEqual(best["suggestions"][0]["draft"], matches[4]["draft"])
                self.assertEqual(best["suggestions"][0]["later_evidence"], matches[5]["draft"])
                curve = report["originality"]["novelty_curve"]
                self.assertEqual([r["draft_revision"] for r in curve["nearest_episodes"]], draft)
                self.assertEqual(len(curve["novelty_series"]), 4)
                json.dumps(report, allow_nan=False)

    def test_replaying_edited_example_preserves_history_and_allows_a_new_edit(self):
        from src.scripts.verification.check_story_review import check

        original, _ = example.prepare(self.db)
        self.assertEqual(example.prepare(self.db)[0], original)
        for _ in range(2):
            result = check(self.db, self.index)
            self.assertEqual((result["before_chain"], result["after_chain"]), (6, 5))
        self.assertEqual(self.db.execute("SELECT count(*) FROM catalogue_decision WHERE status='Accepted'").fetchone()[0], 2)
        self.assertEqual(intelligence.catalogue_scope(self.db, ""), {})
        self.assertEqual(self.db.execute("SELECT source FROM revision WHERE id=?", (original[-1],)).fetchone()[0],
                         example.STORIES[example.DRAFT][-1])

    def test_nine_format_examples_use_real_parsing_and_search(self):
        expected = {
            "Serialized Prose": example.RETELLING, "Code-Mixed Serial": example.RETELLING,
            "Vertical Screenplay": example.MYSTERY, "Dialogue Drama": example.MYSTERY,
            "Audio Fiction": example.MYSTERY, "Hybrid Serial": example.MYSTERY,
            "Timed Vertical Screenplay": example.RESCUE, "Complete Short Story": example.RESCUE,
            "Multi-Part Mini-Series": example.RESCUE,
        }
        self.assertEqual(set(STORY_FORMATS), set(example.SAMPLES))
        for family in STORY_FORMATS:
            with self.subTest(family=family):
                draft, scope = example.prepare(self.db, family)
                title, language, parts = example.SAMPLES[family]
                self.assertEqual(len(draft), len(parts))
                for rev, text in zip(draft, parts, strict=True):
                    row = self.db.execute("SELECT format,language FROM revision WHERE id=?", (rev,)).fetchone()
                    self.assertEqual(tuple(row), (family, language))
                    passages = vault.passages(self.db, rev)
                    self.assertTrue(passages)
                    for p in passages:
                        self.assertEqual(p["text"], text[p["start"]:p["end"]])
                    if family == "Timed Vertical Screenplay":
                        self.assertTrue(all(p["timing"] for p in passages))
                    if family in {"Vertical Screenplay", "Audio Fiction", "Dialogue Drama"}:
                        self.assertTrue(any(p["speaker"] and p["scene"] for p in passages))
                report = intelligence.analyze(self.db, self.index, title, 3, revisions=draft, scope=scope)
                top = report["ranked"][0]
                self.assertEqual(top["work"], expected[family])
                self.assertGreaterEqual(len(top["decision_chain"]["matches"]), 4)
                self.assertEqual(len(top["suggestions"]), 3)
                self.assertEqual(intelligence.catalogue_scope(self.db, ""), {})

    @patch("src.core.intelligence.generate_rewrites", return_value=None)
    def test_demo_ui_and_timeline_without_local_models(self, rewrites):
        from pathlib import Path
        from streamlit.testing.v1 import AppTest

        app = Path(__file__).resolve().parents[3] / "app.py"
        folder = Path(self.db.execute("PRAGMA database_list").fetchone()[2]).parent
        connect = vault.connect
        with patch.object(vault, "connect", side_effect=lambda: connect(folder)), \
                patch.object(input_page, "_model_available", side_effect=lambda key: key == "wording"):
            at = AppTest.from_file(str(app), default_timeout=40).run()
            at.selectbox(key="example_format").set_value("Screenplay").run()
            at.selectbox(key="example_story_Screenplay").set_value("Timed Vertical Screenplay").run()
            at.button(key="example_review").click().run()
            rewrites.assert_called_once()
            self.assertFalse(at.exception)
            self.assertFalse(at.error)
            self.assertEqual(at.dataframe[0].value.iloc[0]["Reference"], example.RESCUE)
            self.assertEqual(len(at.selectbox(key="decision_1_0").options), 4)
            self.assertTrue(at.get("download_button"))
            at.sidebar.button(key="nav_Timeline").click().run()
            rewrites.assert_called_once()
            self.assertFalse(at.exception)
            self.assertIn("Episode signals", [s.value for s in at.subheader])

    def test_insertions_and_contradictions(self):
        draft = "Mira betrayed Ravi. Ravi protected Mira. Mira revealed the truth."
        intelligence.import_parts(self.db, "Draft", [("Part 1", draft)], role="draft")
        references = {
            "Inserted": "Dev betrayed Nisha. Dev fled. Nisha saved Dev. Dev disclosed the truth.",
            "Reversed": "Dev disclosed the truth. Nisha saved Dev. Dev betrayed Nisha.",
            "Denial": "Dev never betrayed Nisha. Nisha saved Dev. Dev disclosed the truth.",
            "Conditional": "Dev might betray Nisha. Nisha saved Dev. Dev disclosed the truth.",
            "Question": "Did Dev betray Nisha? Nisha saved Dev. Dev disclosed the truth.",
            "Claim": "Nisha said Dev betrayed Nisha. Nisha saved Dev. Dev disclosed the truth.",
            "Swapped actor": "Ravi betrayed Mira. Ravi protected Mira. Mira revealed the truth.",
            "Single trope": "Nisha protected Dev. Nisha protected Dev. Nisha protected Dev.",
        }
        for name, text in references.items():
            intelligence.import_parts(self.db, name, [("Part 1", text)], role="reference")
        report = intelligence.analyze(self.db, self.index, "Draft", len(references))
        rows = {row["work"]: row for row in report["ranked"]}
        self.assertEqual(rows["Inserted"]["decision_chain"]["skipped"], 1)
        self.assertTrue(rows["Denial"]["structural_evidence"]["contrary"])
        self.assertTrue(rows["Swapped actor"]["structural_evidence"]["contrary"])
        for name in set(references) - {"Inserted"}:
            self.assertIsNone(rows[name]["decision_chain"], name)

    def test_cross_language_cues(self):
        stories = {
            "Hindi": "मीरा ने रवि को धोखा दिया। रवि ने मीरा को बचाया। राज़ खुल गया।",
            "Marathi": "मीराने रविला फसवले। रविने मीराला वाचवले। सत्य उघड झाले।",
            "Hinglish": "Mira ne Ravi ko dhokha diya. Ravi ne Mira ko bachaya. Raaz khul gaya.",
            "English": "Dev betrayed Nisha. Nisha rescued Dev. Dev revealed his secret.",
        }
        for work, story in stories.items():
            intelligence.import_parts(self.db, work, [("1", story)])
        report = intelligence.analyze(self.db, self.index, "English")
        for row in report["ranked"]:
            with self.subTest(work=row["work"]):
                self.assertIsNotNone(row["decision_chain"])
                self.assertEqual(len(row["decision_chain"]["matches"]), 3)

    def test_collector_plus_library_excludes_drafts_and_examples(self):
        supplied = vault.ingest(self.db, "Supplied", "1", "An opening chapter.")
        with self.db:
            self.db.execute("INSERT INTO collector_source VALUES(?,?,?,?)", (supplied, "1", "one", "{}"))
        added, = imports.import_file(self.db, "two.txt", b"A second story.", "Library", role="reference")
        for title in ("Draft 1", "Draft 2"):
            intelligence.import_parts(self.db, title, [("1", "A submission.")], role="draft")
        self.assertEqual(intelligence.catalogue_scope(self.db, "Draft 2"),
                         {"Supplied": [supplied], "Library": [added["revision"]]})
        with self.assertRaises(ValueError):
            intelligence.import_parts(self.db, "Library", [("1", "A replacement.")], role="draft")
        with self.db:
            self.db.execute("INSERT INTO work_settings(work,withdrawn) VALUES('Library',1)")
        self.assertEqual(intelligence.catalogue_scope(self.db, "Draft 2"), {"Supplied": [supplied]})

    def test_edit_keeps_evidence_for_title_outside_top_k(self):
        draft, refs = example.prepare(self.db)
        before = intelligence.analyze(self.db, self.index, example.DRAFT, 1, revisions=draft, scope=refs)
        rewritten = [(part, f"The hotel audit {i} found no issues.") for i, (part, _) in enumerate(example.episodes(example.DRAFT))]
        new = intelligence.import_parts(self.db, example.DRAFT, rewritten, role="example")
        after = intelligence.analyze(self.db, self.index, example.DRAFT, 1, revisions=new, scope=refs, baseline=before)
        change = next(r for r in after["comparison_to_baseline"] if r["work"] == example.RETELLING)
        self.assertIsNone(change["after_rank"])
        self.assertEqual((change["before_chain"], change["after_chain"]), (6, 0))

    def test_audience_observations_only_join_the_saved_revision(self):
        draft, refs = example.prepare(self.db)
        report = intelligence.analyze(self.db, self.index, example.DRAFT, revisions=draft, scope=refs)
        rid = intelligence.save_run(self.db, report)
        self.assertFalse(report["audience"]["observed"])
        other = refs[example.RETELLING][0]
        audience.import_reader_episodes(self.db, ",".join(audience.READER_FIELDS) + "\n" +
            f"{draft[0]},A,w1,person1,1,80,0,,5,Private text,\n"
            f"{draft[0]},B,w2,person2,0,,,,2,,\n{other},A,w1,person3,1,,,,1,,\n")
        data = intelligence.export_run(self.db, rid)["audience"]
        self.assertEqual([(r["cohort"], r["mean_rating"]) for r in data["episodes"]], [("A", 5), ("B", 2)])
        self.assertNotIn("Private text", json.dumps(data))
        self.assertNotIn("person1", json.dumps(data))
        self.assertFalse(audience.draft_outcomes(self.db, example.DRAFT, draft[1:])["observed"])

    def test_mixed_catalogue_avoids_english_only_encoder(self):
        with patch.object(input_page, "_model_available", side_effect=lambda key: key in {"english", "minilm"}):
            self.assertEqual(input_page._auto_model("en", "Serialized Prose", multilingual_catalogue=True), "minilm")
        with patch.object(input_page, "_model_available", side_effect=lambda key: key == "english"):
            self.assertEqual(input_page._auto_model("mixed", "Serialized Prose"), "wording")
        self.assertEqual(input_page._detect_language("Kya usne apna raaz bataya hai?"), "mixed")
