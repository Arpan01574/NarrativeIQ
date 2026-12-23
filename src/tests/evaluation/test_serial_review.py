"""Long-range connections, preview safety and evidence for the v11 retrieval changes."""
from unittest import TestCase
from types import SimpleNamespace
from threading import RLock
from unittest.mock import Mock

import numpy as np

from src.core import catalogue_ranking, compare, continuity, editorial_review, intelligence, narrative
from src.core import story_search, story_signals, vault
from src.scripts.benchmarks.serial_benchmark import challenge, load_cases
from src.scripts.verification.validate_engagement import serial_controls


class SerialReview(TestCase):
    def setUp(self):
        self.db = vault.in_memory()
        self.addCleanup(self.db.close)
        self.index = intelligence.WordingIndex()

    def add(self, title, parts):
        return intelligence.import_parts(self.db, title, [(str(i), text) for i, text in enumerate(parts, 1)])

    def report(self, draft, ref=None):
        ids = self.add("Trial", draft)
        scope = {"Book": self.add("Book", ref or ["A lamp went out."])}
        return intelligence.analyze(self.db, self.index, "Trial", revisions=ids, scope=scope)

    def test_three_character_motive_and_distant_consequence(self):
        r = self.report(["Ivan betrayed Ruth.", "The train departed.", "Ada protected Ruth.", "Ada confronted Ivan."],
                        ["Lena betrayed John.", "Paul protected John.", "Paul confronted Lena."])
        link = next(x for x in r["draft"]["possible_motives"] if x.get("beneficiary"))
        self.assertEqual((link["beneficiary"], link["gap"]), ("Ruth", 3))
        self.assertEqual(link["bridge"]["part"], "3")
        self.assertEqual(r["ranked"][0]["plot_comparison"]["linked_decisions"][0]["archive"]["beneficiary"], "John")
        self.assertIn("Ada", r["editorial_summary"]["development"][0]["advice"])
        self.assertEqual(sum(e.get("priority") == "major" for e in r["draft"]["events"]), 3)
        self.assertTrue(r["editorial_summary"]["development"][0]["twist"])

    def test_denials_do_not_supply_a_causal_bridge(self):
        r = self.report(["Ivan betrayed Ruth.", "Ada never protected Ruth.", "Ada confronted Ivan."])
        self.assertFalse(any(x.get("beneficiary") for x in r["draft"]["possible_motives"]))

    def test_premise_alone_is_insufficient(self):
        a = np.eye(3)
        self.assertAlmostEqual(catalogue_ranking.trajectory(a, a), 1)
        self.assertLess(catalogue_ranking.trajectory(a, a[::-1]), 1)
        self.assertIsNone(catalogue_ranking.trajectory(a, np.ones_like(a)))
        evidence = {"cautions": [], "label": "Passages to review"}
        order = {"strong_order": True, "ending_floor": .1, "ending_gain": .02}
        self.assertIsNone(catalogue_ranking.review_reason(evidence, [], order, None))

    def test_shuffled_chapters_do_not_match_a_pitch_in_order(self):
        q = (np.arange(3), np.eye(3))
        book = np.zeros((20, 3))
        book[[0, 8, 18]] = np.eye(3)
        ids = np.arange(20)
        self.assertTrue(catalogue_ranking.pitch_evidence(q, (ids, book))["supported"])
        self.assertFalse(catalogue_ranking.pitch_evidence(q, (ids, book[::-1]))["supported"])
        self.assertIsNone(catalogue_ranking.pitch_evidence(q, q))

    def test_opposite_causal_direction_is_cited(self):
        r = self.report(["Iris betrayed Noah so Noah confronted Iris."],
                        ["Lara betrayed John because John confronted Lara."])
        evidence = r["ranked"][0]["plot_evidence"]
        self.assertEqual(len(evidence["reversed_causes"]), 1)
        self.assertIsNone(r["ranked"][0]["review_reason"])

    def test_ordinary_actions_do_not_displace_plot_decisions(self):
        first = dict(type="betrayal", status="text cue", polarity="affirmed")
        middle = dict(first, type="fall", method="spacy-svo")
        end = dict(first, type="confrontation")
        counts = story_signals.transition_counts([first, middle, end])
        self.assertEqual(counts["next_event"]["betrayal"], {"confrontation": 1})

    def test_counterfactual_object_dependencies_and_rollback(self):
        r = self.report(["Iris kept the letter.", "A quiet afternoon.", "Noah read the letter."])
        rev = r["query_revisions"][0]
        cite = narrative.citation("Trial", "1", vault.passages(self.db, rev)[0])
        opt = {"draft": cite, "archive": {"quote": "A letter."}, "kind": "sequence"}
        destroyed = editorial_review.preview(r, opt, "Iris destroyed the letter.")
        self.assertEqual(destroyed["edit_review"]["new_conflicts"], 1)
        self.assertEqual(r["draft"]["coherence"]["coherence_flag_count"], 0)
        changed = editorial_review.preview(r, opt, "Iris hid the key in an apartment.")
        self.assertEqual(changed["edit_review"]["object_dependencies"][0]["part"], "3")
        self.assertIn("home", changed["edit_review"]["unsupported_details"])
        plan = dict(opt, replacement="Iris handed a passport to a stranger.")
        editorial_review.check_plans(r, {"suggestions": [plan]})
        self.assertTrue(plan["requires_revision"])

    def test_copy_or_covered_negation_resets_object_check(self):
        for first in ("Iris destroyed the letter. Iris recovered a copy of the letter.",
                      "Iris never destroyed the letter."):
            spans = list(continuity.mentions(dict(quote=first + " Noah read the letter.", start=0)))
            self.assertFalse(list(continuity.conflicts(spans)))

    def test_script_synonyms_and_object_equivalence(self):
        for text in ("Iris took the blame for Noah.", "जान बचाई।", "जीव वाचवला.", "Ira ne jaan bachayi."):
            self.assertIn("protection", [e["type"] for e in narrative.rule_events(dict(quote=text, start=0))])
        for term in ("chaabi", "चाबी", "किल्ली"):
            self.assertEqual(continuity.objects(term), {"key"})

    def test_episode_controls(self):
        result = serial_controls()
        self.assertEqual(result["checks"], 52+4*8)
        self.assertEqual(result["failures"], [])

    def test_story_and_decoy_are_both_scored_anonymously(self):
        result = challenge(self.db, self.index, {})
        self.assertEqual(result["candidates"], 2)
        self.assertEqual({row["rank"] for row in result["results"].values()}, {1, 2})

    def test_serial_family_leakage_rejected_before_loading_books(self):
        from unittest.mock import patch
        cases = '{"test":[[1]],"development":[[1]]}'
        with patch("src.scripts.benchmarks.serial_benchmark.CASES") as source:
            source.read_text.return_value = cases
            with self.assertRaisesRegex(ValueError, "exactly one split"):
                load_cases()

    def test_cache_reuse_and_invalidation_on_new_revision(self):
        title = "Book"
        revs = self.add(title, ["Iris protected Noah."])
        self.index.vectors = Mock(wraps=self.index.vectors)
        self.assertEqual(intelligence.prepare_catalogue(self.db, self.index)["ready"], 1)
        old = intelligence.profile(self.db, self.index, title, revs, 4)
        intelligence.profile(self.db, self.index, title, revs, 4)
        self.assertEqual(self.index.vectors.call_count, 1)
        changed = self.add(title, ["The sailing boat crossed the lagoon."])
        new = intelligence.profile(self.db, self.index, title, changed, 4)
        self.assertFalse(np.allclose(old["means"], new["means"]))
        self.assertEqual(self.index.vectors.call_count, 2)
        ids, mat = story_search.material(self.db, self.index, iter(revs + changed))
        self.assertEqual(mat.shape[0], len(ids))
        self.assertEqual(len(ids), 2)

    def test_stale_vector_for_reused_id_is_replaced(self):
        idx = compare.LocalIndex.__new__(compare.LocalIndex)
        idx.lock, idx.model_name, idx.collection = RLock(), "minilm", "testing"
        idx.encoder = Mock(max_seq_length=128)
        idx.encoder.tokenizer.num_special_tokens_to_add.return_value = 2
        idx.encoder.tokenizer.encode.return_value = []
        idx.client, idx.models = Mock(), Mock(PointStruct=SimpleNamespace)
        idx.encode = Mock(return_value=np.array([[0., 1.]]))
        for payload in (dict(revision=10, channel="prose"), dict(revision=12, channel="prose", text_sha256="stale")):
            idx.client.retrieve.return_value = [SimpleNamespace(id=1, vector=[1., 0.], payload=payload)]
            mat = idx.vectors([dict(id=1, rev=12, text="A changed scene", channel="prose")])
            np.testing.assert_array_equal(mat, [[0., 1.]])
        self.assertEqual(idx.client.upsert.call_count, 2)
        self.assertEqual(mat.dtype, np.float32)
