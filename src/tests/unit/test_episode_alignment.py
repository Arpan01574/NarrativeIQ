import unittest
import numpy as np

from src.core import episode_alignment, scene_evidence
from src.scripts.benchmarks.serial_trials import metrics, normalize
from src.scripts.benchmarks.serial_calibration import sweep


class EpisodeAlignment(unittest.TestCase):
    def test_inserted_chapter_and_split_anchors(self):
        query = np.eye(10)
        longer = np.insert(query, 2, query[8], axis=0)
        self.assertIsNone(episode_alignment.compare(query, longer)["shift"])
        longer[7:10] = query[1:4]
        split = episode_alignment.compare(query, longer)["shift"]
        self.assertEqual((split["draft_part"], split["reference_part"]), (7,8))
        parts = [[dict(start=i, quote=str(i))] for i in range(11)]
        pair = episode_alignment.split_evidence(split, parts, parts)
        self.assertEqual(pair["last_shared"]["archive"]["start"], 6)
        self.assertEqual(pair["first_difference"]["draft"]["start"], 6)
        one = query.copy()
        one[6] = query[1]
        self.assertIsNone(episode_alignment.compare(query, one)["shift"])

    def test_catalogue_wide_stock_resolution(self):
        query = np.eye(9)
        def profile(first):
            return episode_alignment.compare(query, first, retain_positions=True)
        stock = {i: profile(query) for i in range(6)}
        episode_alignment.resolve_templates(stock)
        self.assertFalse(episode_alignment.review_candidates(stock)[0])
        # The cast of titles shares a setting, a stock twist and a final line.
        other = np.roll(query, 3, axis=0)
        other[[0,4,8]] = query[[0,4,8]]
        pool = {i: profile(other) for i in range(6)}
        pool[7] = profile(query)
        episode_alignment.resolve_templates(pool)
        self.assertEqual(episode_alignment.review_candidates(pool)[0], [7])

    def test_gap_and_missing_values(self):
        a = np.eye(9)
        b = a.copy()
        b[4:7] = b[1:4]
        self.assertGreater(episode_alignment.compare(a,a)["sustained"],episode_alignment.compare(a,b)["sustained"])
        self.assertIsNone(episode_alignment.compare(a,b[:5]))
        self.assertIsNone(episode_alignment.compare(a,None))
        self.assertTrue(episode_alignment.compare(a,b)["partial"])
        self.assertFalse(episode_alignment.compare(a,a)["partial"])

    def test_pressure_choice_result(self):
        def story(*quotes):
            return scene_evidence.turning_points([dict(quote=t,passage=i) for i,t in enumerate(quotes)])
        a = story("He was arrested.", "She signed.", "He was released.")
        b = story("He was accused.", "He surrendered his shares.", "She was free.")
        self.assertEqual(scene_evidence.path(a,b)["actions"][1],"commitment")
        self.assertIsNone(scene_evidence.path(a,story("He was arrested.","She never signed.","He was freed.")))

    def test_controls(self):
        self.assertEqual(normalize("Nahi Ne ne nhi"),"Nahi Ne ने nahi")
        with self.assertRaises(ValueError):
            sweep({"split":"reserved"})
        scores = metrics([])
        self.assertIsNone(scores["precision"])
        self.assertIsNone(scores["recall"])
