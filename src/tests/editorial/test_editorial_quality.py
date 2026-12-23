"""Editorial evidence, rewrite safety, study denominators and cached rankings."""
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.core import audience, intelligence, narrative, story_search, vault
from src.engine import reporting


class EditorialQuality(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = vault.connect(folder.name)
        self.addCleanup(self.db.close)
        self.index = intelligence.WordingIndex()

    def compare(self, draft, reference):
        query = intelligence.import_parts(self.db, "Draft", [("1", draft)], role="draft")
        other = intelligence.import_parts(self.db, "Earlier", [("1", reference)], role="reference")
        return intelligence.analyze(self.db, self.index, "Draft", revisions=query,
                                    scope={"Earlier": other})["ranked"][0]

    def test_cause_direction_and_exact_evidence(self):
        row = self.compare("Liv fled because Rex threatened Liv.", "Ada threatened Ted so Ted fled.")
        link, = row["plot_evidence"]["shared_causes"]
        self.assertEqual((link["cause"], link["effect"]), ("threat", "flight"))
        for side in ("draft", "archive"):
            for key in ("cause", "effect"):
                src = link[side][key]
                original = self.db.execute("SELECT source FROM revision WHERE id=?", (src["revision"],)).fetchone()[0]
                self.assertEqual(original[src["start"]:src["end"]], src["quote"])

    def test_no_inference_from_order_denial_or_dialogue(self):
        reference = "Ada threatened Ted so Ted fled."
        for line in ("Rex threatened Liv. Liv fled.", "Rex never threatened Liv so Liv fled.",
                     '"Rex threatened Liv so Liv fled."', "If Rex threatened Liv so Liv fled?",
                     "Rex threatened Liv because Liv fled."):
            with self.subTest(line=line):
                self.assertFalse(self.compare(line, reference)["plot_evidence"]["shared_causes"])

    def test_same_setup_opposing_ending(self):
        row = self.compare("Liv hid her identity. Rex betrayed Liv. Liv returned. Liv forgave Rex.",
                           "Ada hid her identity. Ted betrayed Ada. Ada returned. Ada rejected Ted.")
        self.assertIsNotNone(row["decision_chain"])
        self.assertTrue(row["plot_evidence"]["conflicting_endings"])
        self.assertEqual(row["plot_evidence"]["label"], "Mixed evidence")

    def test_renamed_roles_change_mid_story(self):
        row = self.compare("Rex betrayed Liv. Liv protected Rex. Liv revealed the truth.",
                           "Ted betrayed Ada. Ada saved Ted. Ted exposed the fraud.")
        self.assertTrue(row["plot_evidence"]["role_changes"])

    def test_cross_script_causal_evidence(self):
        for line in ("रवि ने मीरा को धमकी दी इसलिए मीरा भाग गई।",
                     "रवीने मीराला धमकावले म्हणून मीरा पळाली.",
                     "Arun ne Tara ko dhamki di isliye Tara bhaag gayi."):
            row = self.compare(line, "Ada threatened Ted so Ted fled.")
            self.assertEqual(len(row["plot_evidence"]["shared_causes"]), 1, line)

    def test_conditionals_and_negations_are_provisional(self):
        for text in ("अगर रवि ने मीरा को धोखा दिया।", "जर रवीने मीराला फसवले.",
                     "Agar Arun ne Tara ko dhokha diya.", "Liv didn’t betray Rex."):
            events = list(narrative.rule_events(dict(quote=text, start=0)))
            self.assertTrue(events, text)
            self.assertTrue(all(e["polarity"] != "affirmed" for e in events), text)

    def test_batch_across_episodes_and_consistent_warm_cache(self):
        refs = intelligence.import_parts(self.db, "Long", [(str(i), f"Liv appeared at gate {i}.") for i in range(257)])
        with patch.object(self.index, "vectors", wraps=self.index.vectors) as vectors:
            ids, matrix = story_search.material(self.db, self.index, refs)
            self.assertEqual(len(ids), matrix.shape[0])
            self.assertEqual(len(ids), 257)
            self.assertEqual(vectors.call_count, 2)
            self.assertEqual([len(call.args[0]) for call in vectors.call_args_list], [256, 1])
        draft = intelligence.import_parts(self.db, "Draft", [("1", "Liv appeared at gate 256.")])
        def run():
            return intelligence.analyze(self.db, self.index, "Draft", revisions=draft, scope={"Long":refs})["ranked"]
        self.assertEqual(run(), run())

    def test_catalogue_preparation_only_rebuilds_changed_references(self):
        for work in ("One", "Two"):
            intelligence.import_parts(self.db, work, [("1", "Liv arrived.")], role="reference")
        intelligence.import_parts(self.db, "Private", [("1", "Liv returned.")], role="draft")
        with patch.object(self.index, "vectors", wraps=self.index.vectors) as vectors:
            first = intelligence.prepare_catalogue(self.db, self.index)
            self.assertEqual(first, {"ready": 2, "skipped": 0, "passages": 2})
            self.assertEqual(vectors.call_count, 2)
            self.assertEqual(first, intelligence.prepare_catalogue(self.db, self.index))
            self.assertEqual(vectors.call_count, 2)
            intelligence.import_parts(self.db, "Two", [("1", "Liv fled.")], role="reference")
            intelligence.prepare_catalogue(self.db, self.index)
            self.assertEqual(vectors.call_count, 3)
        self.assertFalse(self.db.execute("SELECT id FROM editorial_report").fetchall())

    def test_dashboard_prepares_references_and_lists_both_revisions(self):
        from pathlib import Path
        from streamlit.testing.v1 import AppTest

        for text in ("She ran.", "She stayed."):
            intelligence.import_parts(self.db, "Orchard", [("1", "She lost the key.\n\n" + text)], role="reference")
        folder = self.db.execute("PRAGMA database_list").fetchone()[2]
        connect = vault.connect
        with patch.object(vault, "connect", side_effect=lambda: connect(Path(folder).parent)):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[3] / "app.py"), default_timeout=30).run()
            app.sidebar.button(key="nav_Library").click().run()
            next(item for item in app.selectbox if item.label == "Prepare with").set_value("wording").run()
            next(item for item in app.button if item.label == "Prepare catalogue").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("References ready · 1" in s.value for s in app.success))
            app.sidebar.button(key="nav_More tools").click().run()
            next(item for item in app.selectbox if item.label == "Editorial tool").select("Audience").run()
            next(item for item in app.checkbox if item.label.startswith("Include earlier")).check().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(next(s for s in app.multiselect if s.label == "Variant revisions").options), 2)

    def test_balanced_reader_blocks_and_missing_data(self):
        variants = []
        for text in ("She left.", "She stayed."):
            rev, = intelligence.import_parts(self.db, "Original", [("1", "A long wait.\n\n" + text)])
            variants.append((rev, vault.passages(self.db, rev)[-1]["id"]))
        study = audience.create_panel(self.db, "F", "C", "en", "Next?", "Outcome", variants)
        with patch("src.core.audience.choice", side_effect=lambda options: options[-1]):
            a = audience.assign(self.db, study, "one")
            self.assertEqual(a, audience.assign(self.db, study, "one"))
            b = audience.assign(self.db, study, "two")
            audience.assign(self.db, study, "three")
        audience.respond(self.db, a, "Stays", 3, True)
        self.assertEqual(audience.panel_comparison(audience.panel_summary(self.db, study)), [])
        audience.respond(self.db, b, "Returns", 4, False)
        a_row, b_row = audience.panel_summary(self.db, study)
        self.assertEqual((a_row["assigned"], b_row["assigned"], b_row["pending"]), (1, 2, 1))
        self.assertIsNone(b_row["prediction_rate"])
        result, = audience.panel_comparison([a_row,b_row])
        self.assertEqual((result["difference"], result["second_observed"]), (1,1))
        self.assertLess(result["low"], 0)
        self.assertAlmostEqual(result["high"], 1)

    def test_rewrite_copy_and_script_guards(self):
        reference = "A merchant silently traded the only key for a bag of coins."
        for replacement in ("Liv refuses!!!", "She traded the only key for a bag of coins.", "***"):
            edit = dict(title="Offer", suggestion="Try it", continuity_check="Check", replacement=replacement)
            with self.assertRaises(ValueError):
                reporting.parse_edits(json.dumps({"alternatives":[edit]}), "Liv refuses.", reference, 1)
        with self.assertRaises(ValueError):
            reporting.parse_edits(json.dumps({"alternatives":[dict(edit, replacement="I accept.")]}),
                                  "उसने मना किया।", reference, 1)

    def test_rewrite_continuity_warning_is_local(self):
        source = dict(draft=dict(quote="Liv accepted the proposal."), archive=dict(quote="Nell accepted."),
                      later_evidence=dict(quote="Liv signed the last page."), kind="event")
        edits = [dict(replacement="Nell countered with a demand.")]
        reporting.review_edits(edits, source)
        self.assertEqual(len(edits[0]["review_notes"]), 2)

    def test_rewrite_changes_words_but_keeps_choice(self):
        source = dict(draft=dict(quote="Liv revealed the truth."), archive=dict(quote="Nell revealed her secret."),
                      kind="event")
        edits = [dict(replacement="Liv disclosed every detail in the courtroom.")]
        reporting.review_edits(edits, source)
        self.assertTrue(any("same action cues" in note for note in edits[0]["review_notes"]))

    def test_scene_interpretation_requires_both_exact_quotes(self):
        note = dict(relation="shared premise only", reason="The decisions differ.",
                    draft_quote="sold the farm", reference_quote="kept the farm", fake_score=100)
        left, right = "Liv sold the farm.", "Nell kept the farm."
        verified = reporting.grounded_comparison(note, left, right)
        self.assertNotIn("fake_score", verified)
        self.assertIsNone(reporting.grounded_comparison(note, right, left))
        self.assertIsNone(reporting.grounded_comparison(dict(note, reason=None), left, right))

    def test_hindi_cast_change_warning(self):
        source = dict(draft=dict(quote="अंजलि ने बाग की चाबी ली।"), archive=dict(quote="दीपक ने दरवाजा खोला।"),
                      kind="event")
        edits = [dict(replacement="राज ने बाग की चाबी ले ली।")]
        reporting.review_edits(edits, source)
        self.assertTrue(any("original cast" in note for note in edits[0]["review_notes"]))
