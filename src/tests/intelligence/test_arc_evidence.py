"""Counterexamples for evidence that depends on one opening or a repeated frame."""
import json
import unittest

import numpy as np

from src.core import arc_evidence, episode_alignment


def assess(query, *sources):
    items = {i: episode_alignment.compare(query, x, retain_positions=True)
             for i, x in enumerate(sources)}
    episode_alignment.resolve_templates(items)
    json.dumps(items, allow_nan=False)
    return items


class ArcEvidence(unittest.TestCase):
    def test_catalogue_wide_shared_intro_is_not_a_fork(self):
        a = np.eye(10)
        b = a.copy()
        b[6:] = 0.
        self.assertIsNone(assess(a, *([b] * 6))[0]["shift"])

    def test_independent_pool_is_disjoint_and_complete(self):
        from src.scripts.studies.final_cases import inputs

        references, queries, labels = inputs("independent")
        self.assertEqual((len(references), len(queries), len(labels)), (33, 32, 32))
        self.assertFalse(set(queries) & set(inputs("final")[1]))
        self.assertEqual(len({v["group"] for v in labels.values()}), 8)
        self.assertEqual({q.lang for q in queries.values()}, {"en", "mixed", "mr", "hi"})
        self.assertEqual(len({q.fmt for q in queries.values()}), 5)

    def test_changed_continuation_survives_a_final_callback(self):
        a = np.eye(10)
        b = a.copy()
        b[5:9] = 0.
        item = assess(a, b)[0]
        self.assertEqual(item["shift"]["draft_part"], 6)
        self.assertFalse(item["corroborated"])

    def test_inserted_part_preserves_reference_boundary(self):
        a = np.eye(10)
        b = np.insert(a, 2, a[8], axis=0)
        b[7:10] = 0.
        split = assess(a, b)[0]["shift"]
        self.assertEqual((split["last_reference"], split["draft_part"], split["reference_part"]),
                         (7, 7, 8))

    def test_two_shared_episodes_are_not_a_borrowed_arc(self):
        a = np.eye(10)
        b = a.copy()
        b[2:] = 0.
        self.assertIsNone(assess(a, b)[0]["shift"])

    def test_one_weak_middle_episode_preserves_a_strong_resolution(self):
        a = np.eye(9)
        b = a.copy()
        b[4] = 0.
        item = assess(a, b)[0]
        self.assertTrue(item["arc_supported"])
        self.assertTrue(item["corroborated"])
        self.assertIsNone(item["shift"])

    def test_shared_start_without_payoff_does_not_earn_full_review(self):
        a = np.eye(9)
        b = a.copy()
        b[-3:] = 0.
        item = assess(a, b)[0]
        self.assertFalse(item["arc_supported"])
        self.assertFalse(item["corroborated"])

    def test_match_on_the_premise_alone(self):
        story = np.eye(8)
        unrelated = np.zeros_like(story)
        unrelated[0] = story[0]
        result = assess(story, unrelated)[0]
        self.assertTrue(result["premise_only"])
        self.assertFalse(result["corroborated"])
        self.assertIsNone(result["shift"])

    def test_recurring_bookends_keep_one_passage_and_do_not_mask_copies(self):
        a = [["host", "question", f"answer {i}", "sign-off"] for i in range(8)]
        b = [["host", "question", f"other {i}", "sign-off"] for i in range(8)]
        self.assertIsNone(arc_evidence.frame_layout(a, a))
        self.assertEqual(arc_evidence.frame_layout(a, b), [(2, 1)] * 8)
        b[0] = a[0]
        self.assertEqual(arc_evidence.frame_layout(a, b)[0], (2, 1))
        self.assertIsNone(arc_evidence.frame_layout(a, b[:2] + a[2:]))

    def test_directional_control_is_symmetric_for_equal_lengths(self):
        a = np.eye(8)
        b = np.roll(a, 1, axis=0)
        b[:3] = a[:3]
        def score(x, y):
            return arc_evidence.balanced_gain(x, y, np.arange(8), np.diag(x @ y.T))
        np.testing.assert_allclose(score(a, b), score(b, a))
        self.assertFalse(assess(a, b)[0]["corroborated"])
