import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.scripts.benchmarks.editorial_benchmark import evaluate, query_metrics


class FrozenEditorialBenchmark(unittest.TestCase):
    folder = Path(__file__).resolve().parents[3] / "evaluation/fixtures/editorial-v1"

    def test_blank_packet_and_authored_controls(self):
        result = evaluate(self.folder, [self.folder / "blind/worksheet.csv"])
        self.assertEqual(result["pairs"], 48)
        self.assertIsNone(result["agreement"]["fraction"])
        self.assertEqual(result["editorial"]["overall"]["queries"], 0)
        self.assertIsNone(result["editorial"]["overall"]["recall_at_1"]["mean"])
        self.assertEqual(result["authored_controls"]["overall"]["recall_at_1"]["families"], 6)

    def test_partial_disputed_and_duplicate_worksheets(self):
        with (self.folder / "blind/worksheet.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))[:6]
        self.assertEqual(len({r["query"] for r in rows}), 1)
        with TemporaryDirectory() as tmp:
            def sheet(editor, grades):
                path = Path(tmp) / f"{editor}.csv"
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    for row, grade in zip(rows, grades, strict=True):
                        writer.writerow(dict(row, editor=editor, grade=grade, rationale="Test citation."))
                return path
            first = sheet("one", ["2", "1", "0", "0", "0", "0"])
            second = sheet("two", ["0", "insufficient", "0", "0", "0", "0"])
            partial = evaluate(self.folder, [first, second])
            self.assertEqual(partial["consensus_pairs"], 4)
            self.assertEqual(partial["agreement"], dict(agreeing=4, comparisons=5, fraction=0.8))
            self.assertEqual(partial["editorial"]["overall"]["queries"], 0)
            third = sheet("three", ["2", "1", "", "", "", ""])
            self.assertEqual(evaluate(self.folder, [first, second, third])["editorial"]["overall"]["queries"], 1)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                evaluate(self.folder, [first, first])
            rows[0]["packet"] = "other packet"
            with self.assertRaisesRegex(ValueError, "outside"):
                evaluate(self.folder, [sheet("four", ["0"] * 6)])

    def test_graded_ranking_and_negative_only_query(self):
        ranked = [dict(work=key) for key in ("C", "B", "A")]
        values = query_metrics(dict(A=2, B=1, C=0), ranked)
        self.assertEqual(values["recall_at_1"], 0)
        self.assertEqual(values["recall_at_3"], 1)
        self.assertAlmostEqual(values["ndcg_at_3"], 0.58688267)
        self.assertEqual(values["false_positives_at_3"], 1)
        negative = query_metrics(dict(A=0, B=0, C=0), ranked)
        self.assertIsNone(negative["ndcg_at_3"])
        self.assertEqual(negative["false_positives_at_3"], 3)

    def test_published_votes_and_rankings_join_on_test_order(self):
        results = json.loads((self.folder / "semeval-results.json").read_text(encoding="utf-8"))
        predictions = json.loads((self.folder / "semeval-predictions.json").read_text(encoding="utf-8"))
        self.assertEqual(len(predictions["cases"]), 400)
        self.assertEqual([r["line"] for r in results["cases"]], list(range(1, 401)))
        for case in predictions["cases"]:
            self.assertEqual(set(case["scope"]), {r["work"] for r in case["ranked"]})
        pairs = sum(r["reader_pairs"] for r in results["cases"])
        agrees = sum(r["agreeing_pairs"] for r in results["cases"])
        self.assertEqual(results["overall"]["reader_agreement"], agrees / pairs)
