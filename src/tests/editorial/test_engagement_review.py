"""End-to-end checks of text signals, historical isolation, and the revision workflow."""
from collections import Counter
from contextlib import closing
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.core import audience, audience_demo, editorial, engagement_review, example, forecast, intelligence, story_signals, vault
from src.engine.bio_scores import classify_emotional_arc
from src.interface.engagement_panel import cast_summary
from src.scripts.verification.validate_engagement import evaluate
from src.scripts.verification.validate_audience import audit


class EngagementReviewTests(unittest.TestCase):
    def setUp(self):
        self.db = vault.in_memory()
        self.addCleanup(self.db.close)
        self.index = intelligence.WordingIndex()

    def report(self, *parts):
        revisions = intelligence.import_parts(self.db, "Draft", [(str(i), text) for i, text in enumerate(parts, 1)])
        refs = {"Reference": intelligence.import_parts(self.db, "Reference", [("1", "A ferry crossed the river at sunset.")])}
        return intelligence.analyze(self.db, self.index, "Draft", revisions=revisions, scope=refs)

    def test_cast_summary_keeps_distinct_titles_and_original_citations(self):
        speaker = {"name": "JULIANA", "appearances": 4, "source": {"part": 1}}
        action = {"name": " Juliana ", "appearances": 3, "source": {"part": 12}}
        alias = {"name": "Lady Juliana", "appearances": 6, "source": {"part": 9}}
        rows = cast_summary([alias, speaker, action, {"name": " "}])
        self.assertEqual([(row["name"], row["mentions"]) for row in rows],
                         [("Juliana", 7), ("Lady Juliana", 6)])
        self.assertEqual(rows[0]["entries"], [speaker, action])
        self.assertEqual(speaker["name"], "JULIANA")
        self.assertEqual(cast_summary([]), [])

    def test_no_emotion_and_constant_emotion_have_distinct_states(self):
        for curve in ([], [0.], [0., 1.], [float("nan"), 1., 2.]):
            self.assertEqual(classify_emotional_arc(curve), "insufficient_evidence")
        self.assertEqual(classify_emotional_arc([0.0]*5), "flat")
        self.assertEqual(classify_emotional_arc([.1, .11, .12]), "flat")
        report = self.report("Iris was not afraid.", "A bus passed.", "The bridge was empty.")
        self.assertEqual(report["draft"]["emotional_arc"]["emotional_arc"], "insufficient_evidence")
        self.assertIsNone(report["engagement"]["scores"]["predictability"])
        self.assertIsNone(report["engagement"]["scores"]["friction"])

    def test_mixed_emotions_and_character_knowledge(self):
        report = self.report("Iris did not know that Jay kept the letter. Iris felt fear but also hope.",
                             "Iris wants to help Jay. Iris feared losing the house.",
                             "Iris learned that Jay kept the letter. Iris felt relief.")
        first, middle, last = report["engagement"]["episodes"]
        self.assertTrue(first["mixed_emotions"])
        self.assertEqual(first["knowledge"][0]["state"], "unaware")
        self.assertEqual(last["knowledge"][0]["state"], "aware")
        self.assertEqual(middle["evidence"]["unaware"], 1)
        self.assertEqual(last["evidence"]["unaware"], 0)
        self.assertEqual(last["payoffs"][0]["delay"], 2)
        self.assertTrue(middle["character_facts"])
        self.assertGreater(middle["scores"]["attachment"], 0)
        for ep in (first, last):
            span = ep["knowledge"][0]["source"]
            source = self.db.execute("SELECT source FROM revision WHERE id=?", (span["revision"],)).fetchone()[0]
            self.assertEqual(source[span["start"]:span["end"]], span["quote"])

    def test_same_part_disclosure_is_distinct_from_answering_a_question(self):
        disclosure = "Iris did not know that Jay kept the letter. Iris learned that Jay kept the letter."
        first, second = self.report(disclosure, disclosure + " Who took the letter? Iris took the letter.")["engagement"]["episodes"]
        self.assertTrue(first["payoffs"])
        issue = "A question receives an answer in the same part."
        self.assertFalse(any(note["issue"] == issue for note in first["suggestions"]))
        self.assertTrue(any(note["issue"] == issue for note in second["suggestions"]))

    def test_unanswered_questions_age_and_payoffs_do_not_leak(self):
        report = self.report("Who took the letter?", "The day passed.", "The train arrived.", "Iris took the letter.")
        a, b, c, d = report["engagement"]["episodes"]
        self.assertFalse(a["payoffs"])
        self.assertEqual(c["evidence"]["stale_questions"], 1)
        self.assertGreater(b["scores"]["curiosity"], c["scores"]["curiosity"])
        self.assertEqual(d["payoffs"][0]["delay"], 3)
        self.assertEqual(d["evidence"]["unanswered"], 0)
        self.assertEqual(report["draft"]["coherence"]["knowledge_ledger"]["open_question_count"], 0)
        early = self.report("Who took the letter?", "The day passed.", "The train arrived.")
        self.assertEqual(early["engagement"]["episodes"][0]["scores"], a["scores"])

    def test_clue_refreshes_an_open_question_only_when_wording_matches(self):
        report = self.report("Who changed the ledger?", "A bus passed.", "The ledger held a clue.")
        last = report["engagement"]["episodes"][-1]
        self.assertTrue(last["clues"])
        self.assertEqual(last["evidence"]["stale_questions"], 0)
        self.assertEqual(last["evidence"]["unanswered"], 1)

    def test_actor_sensitive_transition_and_sparse_backoff(self):
        def action(kind, who, whom):
            return dict(type=kind, actor=who, affected=whom, polarity="affirmed", status="text cue", source={})
        events = [action("betrayal", "A", "B"), action("threat", "B", "A"), action("loss", "A", "B")]
        counts = story_signals.transition_counts(events)
        counts["next_event"]["threat"]["rescue"] = 3
        support = {kind: Counter({key: 2 for key in table}) for kind, table in counts.items()}
        match = story_signals.expectations(events, counts, support)[1]["estimates"]["next_event"]
        self.assertIn("recipient responds", match["basis"])
        self.assertEqual(match["probability"], 1)
        support["contexts"].clear()
        match = story_signals.expectations(events, counts, support)[1]["estimates"]["next_event"]
        self.assertEqual(match["probability"], .25)
        self.assertEqual(match["basis"], "threat")

    def test_fatigue_and_profile_coverage(self):
        line = "The narrator explained the background of every item stored in the old hotel beside the railway station."
        a, b = self.report(line, line)["engagement"]["episodes"]
        self.assertGreater(b["scores"]["fatigue"], a["scores"]["fatigue"])
        self.assertEqual(b["evidence"]["repeated"], 100)
        self.assertTrue(any("recap" in n["action"] for n in b["suggestions"]))
        fit = engagement_review.profile_fit({"fatigue": 20, "hook": 40}, {"fatigue": 1, "hook": 1, "novelty": 1})
        self.assertEqual(fit["score"], 60)
        self.assertEqual(fit["missing"], ["novelty"])
        self.assertIsNone(engagement_review.profile_fit({}, {"hook": 0})["score"])
        with self.assertRaises(ValueError):
            engagement_review.profile_fit({}, {"fatigue": -1})

    def test_repeated_conflict_and_paired_coverage(self):
        a, b = self.report("Iris betrayed Jack.", "Iris betrayed Jack.")["engagement"]["episodes"]
        self.assertIsNone(a["scores"]["fatigue"])
        self.assertEqual(b["scores"]["fatigue"], 20)
        self.assertTrue(b["evidence"]["recurring_conflict"])
        after = dict(version=1, scope="fixed", episodes=[a, b])
        before = dict(after, episodes=[dict(a, scores=dict(a["scores"], fatigue=100)), b])
        changes = engagement_review.compare(before, after)
        self.assertEqual(changes["overall"]["fatigue"]["parts"], 1)
        self.assertEqual(changes["overall"]["fatigue"]["delta"], 0)

    def test_all_languages_and_formats(self):
        data = evaluate()
        self.assertEqual(data["cases"], 36)
        self.assertEqual(data["failures"], [])
        self.assertEqual(data["checks"], data["passed"])

    def test_synthetic_reader_data_never_enters_the_vault(self):
        before = audit(self.db)
        result = audience_demo.run()
        self.assertTrue(result["synthetic"])
        self.assertEqual(result["history"]["validation"]["releases"], 4)
        self.assertAlmostEqual(result["differences"][0]["difference"], .25)
        self.assertEqual(result["signal_checks"][-1]["outcome"], "suspense")
        self.assertEqual(result["signal_checks"][-1]["agree"], 1)
        self.assertEqual(audit(self.db), before)

    def test_missing_suspense_is_not_a_zero(self):
        rev = vault.ingest(self.db, "Test", "Part", "Who called?\n\nIris called.", "Prose")
        panel = audience.create_panel(self.db, "F", "C", "en", "Who?", "Iris", [(rev,vault.passages(self.db, rev)[1]["id"])])
        first = audience.assign(self.db, panel, "First")
        audience.respond(self.db, first, "Lina", 1, 0)
        self.assertIsNone(audience.opening_signals(self.db, panel)[0]["suspense"])
        other = audience.assign(self.db, panel, "Other")
        with self.assertRaises(ValueError):
            audience.respond(self.db, other, "Jay", 2, 1, suspense=6)
        audience.respond(self.db, other, "Jay", 2, 1, suspense=4)
        self.assertEqual(audience.opening_signals(self.db, panel)[0]["suspense"], 4)

    def test_forecast_excludes_target_family_title_and_late_windows(self):
        values = [",".join(audience.HEADERS["release"])]
        for i, family in enumerate(("same", "one", "two", "three"), 1):
            rev = vault.ingest(self.db, f"Book {i}", "1", f"An episode {i}.")
            values.append(f"{rev},{family},demo,finish,2024-0{i}-01,2024-0{i}-08,10,{i}")
        audience.import_counts(self.db, "release", "\n".join(values))
        target = vault.ingest(self.db, "Book 1", "2", "A new episode.")
        def forecast_for(day):
            return forecast.predict_revision(self.db, target, "same", "demo", "finish", 7, day)
        self.assertIsNone(forecast_for(date(2024, 3, 8)))
        prediction = forecast_for(date(2024, 4, 2))
        self.assertEqual(set(prediction["neighbor_revisions"]), {2, 3})
        self.assertAlmostEqual(prediction["predicted"], .25)
        with self.assertRaises(ValueError):
            forecast.predict_revision(self.db, target, "wrong", "demo", "finish", 7, date(2024, 5, 1))

    def test_ending_retry_save_and_matched_comparison(self):
        report = self.report("Iris opened the letter.", "The station emptied.")
        rid = intelligence.save_run(self.db, report)
        response = json.dumps(dict(hook_question="Who had signed it?",
                                   effect="Delay the reveal.", check="Is the signature explained later?"))
        with patch.object(editorial, "generate", side_effect=["{}", response]) as generate:
            option = intelligence.suggest_ending(self.db, rid, 0, "local")
            self.assertNotIn("The station emptied.", json.dumps(generate.call_args.args))
            self.assertEqual(option["replacement"], "Iris opened the letter. Who had signed it?")
            self.assertEqual(intelligence.suggest_ending(self.db, rid, 0, "local"), option)
            self.assertEqual(generate.call_count, 2)
        intelligence.decide(self.db, rid, "Draft", 0, option["replacement"], check_conflict=True, ending=True)
        revisions = intelligence.accepted_revisions(self.db, rid, report["query_revisions"])
        updated = intelligence.analyze(self.db, self.index, "Draft", revisions=revisions, baseline=report,
                                       scope=report["reference_scope"])
        comparison = updated["engagement"]["comparison"]
        self.assertGreater(comparison["episodes"][0]["metrics"]["hook"]["delta"], 0)
        self.assertEqual(comparison["episodes"][1]["metrics"]["hook"]["delta"], 0)
        self.assertIsNone(comparison["overall"]["predictability"]["delta"])
        self.assertIsNone(engagement_review.compare(dict(report["engagement"], scope="changed"), updated["engagement"]))
        with self.assertRaises(ValueError):
            intelligence.decide(self.db, rid, "Draft", 0, "Another ending.", check_conflict=True, ending=True)

    def test_timeline_edits_and_local_rescan(self):
        from streamlit.testing.v1 import AppTest
        with TemporaryDirectory() as folder:
            connect = vault.connect
            with closing(vault.connect(folder)) as db:
                draft, refs = example.prepare(db)
                report = intelligence.analyze(db, self.index, example.DRAFT, revisions=draft, scope=refs)
                rid = intelligence.save_run(db, report)
            with patch.object(vault, "connect", side_effect=lambda: connect(folder)), \
                    patch.object(intelligence, "generate_rewrites") as generate:
                app = AppTest.from_file(str(Path(__file__).resolve().parents[3] / "app.py"), default_timeout=40).run()
                app.sidebar.button(key="nav_Timeline").click().run()
                app.selectbox(key="catalogue_run_id").set_value(rid).run()
                self.assertFalse(app.exception)
                app.selectbox(key=f"profile_{rid}").set_value("Fast serial").run()
                app.text_area(key=f"end_{rid}_0_manual").set_value("The porter heard footsteps. Who else had a key?")
                next(b for b in app.button if b.label=="Save ending as revision").click().run()
                app.button(key=f"end_{rid}_0_rescan").click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertTrue(any(e.label == "Original vs revised engagement cues" for e in app.expander))
                generate.assert_not_called()

    def test_demo_page_needs_no_existing_studies(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_string("from src.interface.audience_page import _demo\n_demo()", default_timeout=35).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.get("download_button"))
        self.assertEqual(len(app.dataframe[0].value), 2)
