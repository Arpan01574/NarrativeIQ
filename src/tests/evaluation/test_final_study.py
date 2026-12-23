"""Evaluation invariants for ranking, review and independent holdout accounting."""
import unittest
from unittest.mock import patch

from src.scripts.studies import transfer_study as study


class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.books = study.inputs("transfer")

    def setUp(self):
        refs, queries, labels = self.books
        self.searches = {q: dict(pool=list(refs), ranked=[], citations=0) for q in queries}
        self.run = dict(split="transfer", predictions=self.searches)
        self.key = next(q for q, k in labels.items() if k["kind"] == "negative")
        self.search = self.searches[self.key]
        self.a, self.b = [n for n in refs if n != labels[self.key]["target"]][:2]

    def measure(self):
        with patch.object(study, "inputs", return_value=self.books):
            return study.summary(study.score(self.run))

    def test_count_query_once_and_dropped_positive_as_miss(self):
        self.search["ranked"] = [dict(id=self.a, rank=1, reason="flag"),
                                 dict(id=self.b, rank=2, reason=None, partial={"draft_part": 4})]
        scores = self.measure()
        self.assertEqual(scores["negative_queries_with_either"], 1)
        self.assertEqual(scores["negative_queries_with_both"], 1)
        self.assertEqual(scores["negative_target_flags"], 0)
        self.assertEqual((scores["positives"], scores["recall_hits"]), (12, 0))

    def test_invalid_pool_or_order_never_scores(self):
        self.search["ranked"] = [dict(id=self.a, rank=1, reason="flag")]
        for data in [dict(trace=[]), dict(ranked=self.search["ranked"] * 2),
                     dict(trace=[dict(work=self.a, selected=False)]),
                     dict(pool=self.search["pool"] + [self.a])]:
            original = self.search.copy()
            self.search.update(data)
            with self.assertRaises(ValueError):
                self.measure()
            self.search.clear()
            self.search.update(original)
        del self.searches[self.key]
        with self.assertRaises(ValueError):
            self.measure()
