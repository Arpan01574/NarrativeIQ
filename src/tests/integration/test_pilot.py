"""Regression checks for local access, ranking, rewrites and observed outcomes."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from src.core import audience, catalogue_ranking, forecast, intelligence, narrative, narrative_insights, preparation, story_structure, vault
from src.engine import reporting
from src.interface import access
from src.scripts.benchmarks import benchmark_pilot
from src.scripts.studies import recommendation_ratings
from src.scripts.verification import validate_audience

APP = Path(__file__).resolve().parents[3] / "app.py"


class PilotTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.db = vault.connect(self.path)
        self.addCleanup(self.db.close)
        self.index = intelligence.WordingIndex()

    def story(self, name, texts):
        parts = [(f"Episode {i}", text) for i, text in enumerate(texts, 1)]
        ids = intelligence.import_parts(self.db, name, parts)
        return narrative.extract(name, ids, self.db)

    def test_response_across_distant_episodes_and_swapped_cast(self):
        draft = self.story("Council", ["Ruth betrayed Jonah.", "Rain fell."] + ["The clock ticked."] * 7
                           + ["Jonah confronted Ruth."])
        ref = self.story("Office", ["Ian betrayed Iris.", "Iris confronted Ian."])
        result = story_structure.compare_cast(draft, ref)
        shift, = result["responses"]
        self.assertEqual(shift["actor"], "Jonah")
        self.assertEqual(shift["archive"]["later"]["part"], "Episode 2")
        self.assertEqual(shift["draft"]["later"]["part"], "Episode 10")
        for pair in (shift["draft"], shift["archive"]):
            for span in pair.values():
                text = self.db.execute("SELECT source FROM revision WHERE id=?", (span["revision"],)).fetchone()[0]
                self.assertEqual(text[span["start"]:span["end"]], span["quote"])
        ref["events"][-1]["presentation"] = "flashback"
        self.assertIsNone(story_structure.compare_cast(draft, ref)["responses"][0]["archive"])

    def test_negations_and_unrelated_people_do_not_prove_a_response(self):
        story = self.story("Hearsay", ["Ruth never betrayed Jonah.", "Jonah confronted Ruth.",
                           "Ruth betrayed Ian.", "Jonah protected Ruth."])
        self.assertFalse(story_structure.role_history(story)[1])

    def test_shared_parent_role_preserves_the_literal_difference(self):
        def parent(label, a, b):
            return dict(events=[], structure=dict(declared_relationships=[dict(actor=a, affected=b, type=label)]))
        cast = story_structure.compare_cast(parent("father", "Joe", "Sam"), parent("mother", "Lou", "Mel"))
        self.assertIn(dict(draft="Joe", reference="Lou"), cast["mapping"])
        self.assertEqual(cast["edge_overlap"], 0)

    def test_role_matches_across_languages(self):
        ref = self.story("Source", ["Iris betrayed Ian."])
        for i, text in enumerate(("नीरा ने कबीर को धोखा दिया।", "नीराने कबीरला फसवले।", "Neera ne Kabir ko dhokha diya.")):
            with self.subTest(text=text):
                draft = self.story(f"Version {i}", [text])
                result = story_structure.compare_cast(draft, ref)
                self.assertEqual(result["edge_overlap"], 1)
                self.assertEqual(len(result["mapping"]), 2)

    def test_sentence_sections_are_ordered_and_bounded(self):
        first = catalogue_ranking.sentence_sections("Horse. Ocean! Star?", self.index)
        reverse = catalogue_ranking.sentence_sections("Star। Ocean। Horse।", self.index)
        self.assertLess(catalogue_ranking.ordered_similarity(first, reverse), .5)
        self.assertAlmostEqual(catalogue_ranking.ordered_similarity(first, first), 1)
        self.assertGreater(catalogue_ranking.order_evidence(first, first)["difference"], 0)
        topic = np.ones((3, 2))
        self.assertEqual(catalogue_ranking.order_evidence(topic, topic)["difference"], 0)
        self.assertIsNone(catalogue_ranking.order_evidence(first, first[:1]))
        self.assertIsNone(catalogue_ranking.sentence_sections("Short.", self.index))
        self.assertIsNone(catalogue_ranking.sentence_sections("Too many." * 41, self.index))

    def test_background_excludes_self_and_requires_two_scripts(self):
        scripts = {str(n): "Latin" if n < 3 else "Devanagari" for n in range(6)}
        profiles = {name: np.eye(6, dtype="f")[i:i+1] for i,name in enumerate(scripts)}
        raw = [(.4, name) for name in profiles]
        self.assertFalse(catalogue_ranking.background_scores(raw[:-1], "Latin", scripts, profiles))
        result = catalogue_ranking.background_scores(raw, "Latin", scripts, profiles)
        self.assertEqual(len(result), 6)
        self.assertAlmostEqual(result["0"]["adjusted"], .2)
        self.assertFalse(catalogue_ranking.background_scores(raw, None, scripts, profiles))

    def test_scoped_continuity_and_blind_edit_text(self):
        story = self.story("Trial", ["Ellen wants to learn French.", "Ruth wants to become mayor.",
                                    "Ruth betrayed Jonah.", "Jonah confronted Ruth."])
        cite = next(e["source"] for e in story["events"] if e["type"] == "betrayal")
        source = dict(draft=cite, archive=dict(quote="John betrayed Clara."), kind="event",
                      issue="Same choice", suggestion="Take a risk", continuity_check="Who pays?")
        opt, = narrative_insights.enrich_suggestions([source], story, {})
        self.assertIn("Ruth", opt["tradeoff_note"])
        self.assertNotIn("Ellen", opt["tradeoff_note"])
        self.assertEqual(opt["continuity"]["later_episodes"], 1)
        opt["replacement"] = "Ruth protected Jonah."
        reporting.review_edits([opt], opt)
        self.assertNotEqual(opt["edit_review"]["before_actions"], opt["edit_review"]["after_actions"])
        sets = {}
        row = dict(work="Other", suggestions=[opt], revisions=[1])
        recommendation_ratings.collect_sets(dict(ranked=[row], query="Trial", query_revisions=[2],
            algorithm="current", model="local"), "private", sets, {}, set())
        reading = next(iter(sets.values()))[0]
        self.assertEqual(reading["replacement"], opt["replacement"])
        self.assertNotIn("method", reading)
        self.assertIn("Jonah", reading["later"])

    def test_counts_only_and_explicit_price(self):
        meta = SimpleNamespace(prompt_token_count=200, candidates_token_count=90, thoughts_token_count=10)
        with patch.dict(os.environ, {"NARRATIVEIQ_INPUT_USD_PER_MILLION": "1", "NARRATIVEIQ_OUTPUT_USD_PER_MILLION": "2",
                                     "NARRATIVEIQ_LOCAL_ONLY": "1", "GEMINI_API_KEY": "never-used"}):
            self.assertAlmostEqual(reporting.token_usage(meta)["estimated_usd"], .0004)
            self.assertFalse(reporting.gemini_key())
            os.environ["NARRATIVEIQ_INPUT_USD_PER_MILLION"] = "nan"
            self.assertNotIn("estimated_usd", reporting.token_usage(meta))
            self.assertEqual(reporting.token_usage(None), {})

    def test_audit_does_not_impute_pending_reader_or_export_text(self):
        self.assertEqual(validate_audience.audit(self.db)["eligible_backtests"], 0)
        rev, = intelligence.import_parts(self.db, "Story", [("1", "A knock.\n\nWho opened the door? Danger!")])
        panel = audience.create_panel(self.db, "F", "C", "en", "What next?", "Key", [(rev, vault.passages(self.db,rev)[-1]["id"])])
        audience.assign(self.db, panel, "secret-one")
        audience.respond(self.db, audience.assign(self.db, panel, "secret-two"), "secret-text", 3, True)
        result = validate_audience.audit(self.db)
        row, = result["panels"]
        self.assertEqual((row["assigned"], row["submitted"], row["continuation"]), (2, 1, 1))
        self.assertIsNone(row["prediction_accuracy"])
        opening, = result["openings"][0]["variants"]
        self.assertEqual((opening["question_cues"], opening["tension_cues"], opening["curiosity"]), (0, 0, 3))
        self.assertNotIn("secret", json.dumps(result))

    def test_held_out_error_is_per_start_and_family_is_excluded(self):
        rows = []
        for i, family in enumerate(["same", "other", "third", "same"], 1):
            rev, = intelligence.import_parts(self.db, str(i), [("1", "The train stopped.")])
            rows.append(f"{rev},{family},C,finish,2024-0{i}-01,2024-0{i}-08,10,{i}")
        audience.import_counts(self.db, "release", ",".join(audience.HEADERS["release"]) + "\n" + "\n".join(rows))
        result = forecast.historical_baseline(self.db, "C", "finish", 7)
        self.assertEqual(result["held_out"][-1]["train_releases"], 2)
        self.assertEqual(result["validation"]["starters"], 20)
        evidence = forecast.held_out_quality([dict(starters=10, predicted=.5, observed=.2, content_predicted=.2,
                                                  family="one")])
        self.assertAlmostEqual(evidence["baseline_brier"], .25)
        self.assertAlmostEqual(evidence["content_brier"], .16)
        self.assertIsNone(forecast.held_out_quality([]))

    def test_concurrent_review_and_conflicting_decisions(self):
        result = benchmark_pilot.measure(self.path, self.index, 2, 2, 2, 2)
        self.assertEqual(result["saved_reports"], 2)
        rid = self.db.execute("SELECT min(id) FROM editorial_report").fetchone()[0]
        row = intelligence.export_run(self.db, rid)["ranked"][0]
        args = (self.db, rid, row["work"], 0)
        rev = intelligence.decide(*args, "Ira stayed.", check_conflict=True)
        self.assertEqual(rev, intelligence.decide(*args, "Ira stayed.", check_conflict=True))
        with self.assertRaisesRegex(ValueError, "different change"):
            intelligence.decide(*args, "Ira ran.", check_conflict=True)

    def test_cancel_background_job_resume_and_reuse_short_query_cache(self):
        for name in ["One", "Two"]:
            intelligence.import_parts(self.db, name, [("1", "Leo arrived.\n\nRain fell.")], role="reference")
        worker = preparation.Preparation()
        began, allow = Event(), Event()
        original = self.index.vectors

        def pause(rows):
            began.set()
            allow.wait(5)
            return original(rows)

        def wait():
            end = monotonic() + 10
            while worker.snapshot()["state"] == "running" and monotonic() < end:
                sleep(.01)
            return worker.snapshot()

        with patch.object(self.index, "vectors", side_effect=pause):
            self.assertTrue(worker.start(self.path, self.index))
            self.assertTrue(began.wait(5))
            self.assertFalse(worker.start(self.path, self.index))
            worker.stop()
            allow.set()
            self.assertEqual(wait()["state"], "stopped")
        with patch.object(self.index, "vectors", wraps=original) as vectors:
            self.assertTrue(worker.start(self.path, self.index))
            self.assertEqual(wait()["ready"], 2)
            for name, revs in intelligence.catalogue_scope(self.db, "").items():
                intelligence.profile(self.db, self.index, name, revs, 1)
            self.assertEqual(vectors.call_count, 1)

    def test_file_permissions_and_key_separation(self):
        path = self.path / "access.json"
        access.initialize(path, [1, 2])
        with self.assertRaises(FileExistsError):
            access.initialize(path)
        keys = access.credentials(path)
        values = json.loads(path.read_text())
        self.assertTrue(access.authorized(keys, "editor", values["editor"]))
        self.assertFalse(access.authorized(keys, "study:1", values["study:2"]))
        self.assertFalse(access.authorized(keys, "editor", values["study:1"]))
        if os.name != "nt":
            self.assertEqual(path.stat().st_mode & 0o077, 0)
        path.write_text(json.dumps({"editor": "a" * 32, "study:1": "a" * 32}))
        with self.assertRaises(ValueError):
            access.credentials(path)

    def test_app_locks_before_connect_and_resets_when_scope_changes(self):
        from streamlit.testing.v1 import AppTest

        path = self.path / "access.json"
        with patch.dict(os.environ, {"NARRATIVEIQ_REQUIRE_ACCESS": "1", "NARRATIVEIQ_ACCESS_FILE": str(path)}):
            with patch.object(vault, "connect", side_effect=AssertionError("unauthorized connection")):
                app = AppTest.from_file(str(APP), default_timeout=20).run()
                self.assertFalse(app.exception)
                self.assertIn("locked", app.error[0].value)
                access.initialize(path, [1])
                app.run()
                values = json.loads(path.read_text())
                app.text_input[0].set_value(values["study:1"])
                app.button[0].click().run()
                self.assertEqual(app.error[0].value, "Access denied.")
            connect = vault.connect
            with patch.object(vault, "connect", side_effect=lambda: connect(self.path)):
                app.text_input[0].set_value(values["editor"])
                app.button[0].click().run()
                self.assertEqual(app.session_state["workspace"], "New story")
                app.query_params["study"] = "1"
                app.run()
                self.assertFalse(any(b.key and b.key.startswith("nav_") for b in app.sidebar.button))
                self.assertEqual(app.text_input[0].label, "Access key")
                self.assertFalse(app.exception)
