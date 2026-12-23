"""Adversarial pairs for plot evidence, personal access and reader validation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.core import audience, catalogue_ranking, events, intelligence, narrative, plot_dynamics, vault
from src.interface import access
from src.scripts.studies import recommendation_ratings


class NarrativeIntelligenceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.db = vault.connect(temp.name)
        self.addCleanup(self.db.close)
        self.index = intelligence.WordingIndex()

    def add(self, name, *parts):
        return intelligence.import_parts(self.db, name, [(f"Chapter {i}", p) for i, p in enumerate(parts, 1)])

    def test_disguised_pressure_choice_and_result_are_cited(self):
        self.add("Draft", "The charity required two trustees. Lily signed the deed. A child discovered the missing stamp.")
        self.add("Other", "A new law forced the change. Ash registered the boat. Police uncovered the second owner.")
        self.add("Same topic", "The charity needed trustees. Lily examined the deed. A child saved the missing stamp.")
        report = intelligence.analyze(self.db, self.index, "Draft", top_k=2)
        by_work = {r["work"]: r for r in report["ranked"]}
        contexts = by_work["Other"]["plot_comparison"]["contexts"]
        self.assertFalse(by_work["Same topic"]["plot_comparison"]["contexts"])
        self.assertEqual(contexts[0]["pattern"], ["obligation", "formal commitment", "discovery"])
        self.assertEqual(by_work["Other"]["suggestions"][0]["draft"]["quote"], "Lily signed the deed.")
        for side in ("draft", "archive"):
            for field in ("setup", "action", "outcome"):
                src = contexts[0][side][field]
                text = self.db.execute("SELECT source FROM revision WHERE id=?", (src["revision"],)).fetchone()[0]
                self.assertEqual(src["quote"], text[src["start"]:src["end"]])

    def test_do_not_infer_unconnected_speculative_or_rejected_actions(self):
        for i, action in enumerate(("Asha never signed the lease.", "Asha might have signed the lease.",
                                    "Did Asha sign the lease?", "She said Asha signed the lease.")):
            name = "Speculation" + str(i)
            ids = self.add(name, f"The law required it. {action} Kim discovered a fraud.")
            self.assertFalse(narrative.extract(name, ids, self.db)["decision_contexts"])
        ids = self.add("Unconnected", "The law required it. Asha signed the deed.", "Kim discovered the truth.")
        self.assertFalse(narrative.extract("Unconnected", ids, self.db)["decision_contexts"])
        ids = self.add("Review", "The law required it. Asha signed the deed for someone she never met. Kim uncovered fraud.")
        self.assertTrue(narrative.extract("Review",ids,self.db)["decision_contexts"])
        events.save_review(self.db, vault.passages(self.db, ids[0])[0]["id"], [], "reviewer", 0)
        self.assertFalse(narrative.extract("Review",ids,self.db)["decision_contexts"])

    def test_cross_language_patterns_and_common_trope_discount(self):
        lines = ("The lender required a guarantee. Ada signed the loan. Her son discovered the truth.",
                 "अदिति मजबूर थी। उसने दस्तखत किए। सबको पता चला।",
                 "अदितीला पैशांची गरज होती। तिने सही केली। मुलाला कळले।",
                 "Leena majboor thi. Usne sign kiya. Ghar par pata chala.")
        paths = []
        for text in lines:
            cue, = plot_dynamics.decision_context([dict(quote=text, revision=1, start=0)])
            paths.append(cue)
        keys = set(map(plot_dynamics.signature, paths))
        self.assertEqual(len(keys), 1)
        result, = plot_dynamics.common_contexts(paths[:1], paths[1:], {next(iter(keys)): 3}, 3)
        self.assertEqual(result["rarity"], 0)

    def test_role_switch_and_motive_keep_the_original_actor(self):
        self.add("Draft", "Lara fears losing the family home. Ivan betrayed Lara.",
                 "Lara arrived.", "Lara confronted Ivan.")
        self.add("Ref", "Nora betrayed Peter.", "Peter confronted Nora.")
        report = intelligence.analyze(self.db, self.index, "Draft")
        link, = report["draft"]["possible_motives"]
        self.assertTrue(link["reversed"])
        self.assertEqual(link["gap"], 2)
        self.assertEqual(link["fact"]["character"], "Lara")
        self.assertEqual(report["ranked"][0]["plot_comparison"]["linked_decisions"][0]["archive"]["actor"], "Peter")
        levels = {e["type"]: e.get("priority") for e in report["draft"]["events"]}
        self.assertEqual(levels["confrontation"], "major")
        self.assertEqual(levels["arrival"], "supporting")

    def test_disguised_identity_requires_the_same_person_and_a_relevant_reveal(self):
        self.add("New", "Iris posed as a clerk.", "Iris revealed her wealth.")
        self.add("Retold", "Ivan pretended to be a driver.", "Ivan disclosed his identity.")
        self.add("Unrelated", "Ella posed as a cook.", "Ben disclosed his identity.")
        report = intelligence.analyze(self.db, self.index, "New")
        result = {r["work"]: r["plot_comparison"]["linked_decisions"] for r in report["ranked"]}
        self.assertEqual(len(result["Retold"]), 1)
        self.assertFalse(result["Unrelated"])

    def test_order_check_rejects_ties_shared_openings_and_weak_endings(self):
        passages = np.eye(3)
        order = catalogue_ranking.order_evidence
        self.assertTrue(order(passages, passages)["strong_order"])
        self.assertFalse(order(passages, passages[[0, 2, 1]])["strong_order"])
        self.assertFalse(order(passages, np.ones((3, 3)))["strong_order"])
        self.assertFalse(order(passages, passages[:2])["strong_order"])
        self.assertFalse(order(passages, np.diag([1., 1., -1.]))["strong_order"])
        evidence = {"cautions": [], "label": "Passages to review"}
        self.assertIsNone(catalogue_ranking.review_reason(evidence, [], order(passages, passages), {"adjusted": -.1}))
        evidence["cautions"] = ["Contradictory endings."]
        self.assertIsNone(catalogue_ranking.review_reason(evidence, [], order(passages, passages), None))

    def test_completely_rewritten_dialogue_requires_consistent_speaker_roles(self):
        stories = {
            "Draft": "AYA: Give me the envelope.\nJOE: No deal.\nAYA: I am the owner.",
            "Retelling": "KAI: Please unlock the safe.\nLIA: I refuse.\nKAI: My real name is Noor.",
            "Different": "KAI: Give me the envelope.\nLIA: No deal.\nLIA: I am the owner.",
        }
        for name, lines in stories.items():
            intelligence.import_parts(self.db, name, [("Episode 1", "SCENE 1: Hall\n" + lines)], fmt="Dialogue Drama")
        results = intelligence.analyze(self.db, self.index, "Draft")
        best, other = results["ranked"]
        self.assertEqual(best["work"], "Retelling")
        self.assertEqual(best["review_reason"], "Similar dialogue structure")
        self.assertFalse(other["plot_comparison"]["contexts"])
        self.assertFalse(best["decision_chain"])
        self.assertIn("No deal", best["suggestions"][0]["draft"]["quote"])

    def test_editor_identity_is_revocable_and_private(self):
        filename = self.folder / "keys.json"
        access.initialize(filename, [2], ["Kai", "senior-2"])
        raw = json.loads(filename.read_text())
        keys = access.credentials(filename)
        self.assertNotIn("editor", raw)
        self.assertEqual(access.identity(keys, "editor", raw["editor:kai"]), "editor:kai")
        self.assertFalse(access.authorized(keys, "study:2", raw["editor:kai"]))
        self.assertFalse(access.authorized(keys, "editor", raw["study:2"]))
        revoked = raw.pop("editor:kai")
        filename.write_text(json.dumps(raw))
        self.assertFalse(access.authorized(access.credentials(filename), "editor", revoked))
        with self.assertRaises(ValueError):
            access.initialize(self.folder / "bad.json", editors=["sam", "SAM"])
        with self.assertRaises(ValueError):
            access.initialize(self.folder / "bad.json", editors=["../shared"])

    def test_decision_activity_is_transactional_and_stays_out_of_exports(self):
        self.add("Draft", "Lara betrayed Ivan.")
        self.add("Public", "Nora betrayed Peter.")
        report = intelligence.analyze(self.db, self.index, "Draft")
        rid = intelligence.save_run(self.db, report, editor="ed-one")
        intelligence.decide(self.db, rid, "Public", 0, "Lara saved Ivan.", editor="ed-two")
        with self.assertRaises(ValueError):
            intelligence.decide(self.db, rid, "Public", 0, "Lara fled.", editor="ed-three", check_conflict=True)
        rows = list(map(tuple, self.db.execute("SELECT editor,action FROM editor_activity ORDER BY id")))
        self.assertEqual(rows, [("ed-one", "review"), ("ed-two", "accept")])
        self.assertNotIn("ed-one", json.dumps(intelligence.export_run(self.db, rid)))

    def test_cue_agreement_counts_measured_pairs_only(self):
        a = dict(question_cues=1, opening_words=20, respondents=3, tension_cues=1, ending_hook=.8, curiosity=2, continued=.9)
        b = dict(a, question_cues=4, opening_words=40, curiosity=4, continued=.5)
        counts = audience.signal_checks([dict(variants=[a,b]), dict(variants=[a,dict(b,respondents=0)])])
        self.assertEqual(counts[0]["agree"], 1)
        self.assertEqual(counts[0]["unavailable"], 1)
        self.assertIsNone(counts[2]["direction_agreement"])
        self.assertEqual(counts[2]["tied"], 1)

    def test_prompts_cannot_be_counted_as_generated_edits(self):
        self.add("Draft", "Iris protected John.")
        self.add("Other", "Greg protected Dan.")
        report = intelligence.analyze(self.db, self.index, "Draft")
        sets = {}
        recommendation_ratings.collect_sets(report, "test", sets, {}, set(), replacements_only=True)
        self.assertEqual(sets, {})
        with self.assertRaisesRegex(ValueError, "saved replacements"):
            recommendation_ratings.prepare([], self.folder / "packet", self.folder, replacements_only=True)
