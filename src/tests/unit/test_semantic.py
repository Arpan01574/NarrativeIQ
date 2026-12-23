"""Optional offline model smoke test. Run with NARRATIVEIQ_TEST_MODEL=1."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.core import compare, evaluate, vault


class RetrievalEvaluationTest(unittest.TestCase):
    def test_keyword_and_semantic_scopes(self):
        index = MagicMock()
        index.client.query_points.return_value = SimpleNamespace(points=[])
        with TemporaryDirectory() as folder, closing(vault.connect(folder)) as db:
            rev = vault.ingest(db, "A", "1", "the\n\nrules\n\nnot")
            rows = vault.passages(db, rev)
            def hits(query, method):
                return dict(compare.quick_search(db, index, query, [rev], method=method))
            self.assertEqual(set(hits("the rules", "hybrid")), {rows[0]["id"], rows[1]["id"]})
            self.assertEqual(set(hits("the rules", "keywords")), {rows[1]["id"]})
            self.assertEqual(set(hits("the", "keywords")), {rows[0]["id"]})
            self.assertEqual(set(hits("not the rules", "keywords")), {rows[1]["id"], rows[2]["id"]})
            self.assertEqual(hits("the rules", "semantic"), {})
            index.client.query_points.assert_called()

    def test_devanagari_query_preserves_combining_marks_in_wording_search(self):
        self.assertEqual(compare.wording_query_terms("धर्मेश, धर्मेश! café"), ["धर्मेश", "café"])
        with TemporaryDirectory() as folder, closing(vault.connect(folder)) as db:
            correct = vault.ingest(db, "A", "1", "धर्मेश घरी आला।")
            fragment = vault.ingest(db, "B", "1", "धर हा शब्द आहे।")
            other = vault.ingest(db, "C", "1", "धर्मेश बोलला।")
            hits = compare.quick_search(db, None, "धर्मेश", [correct, fragment], 10)
            self.assertEqual(hits, [(vault.passages(db, correct)[0]["id"], {"wording_rank":1})])
            self.assertEqual(compare.quick_search(db, None, "धर्मेश", [other], channels=["camera"]), [])

    def test_fusion_depth_and_single_signal_recall_match_live_search(self):
        # The semantic and wording channels disagree at depth one. If both pools
        # are expanded before fusion, the second passage gains a vote from both.
        docs = [{"work":"First", "part":"1", "text":"A silent room."},
                {"work":"Second", "part":"1", "text":"A cobalt stone."}]
        cases = [dict(query="cobalt", expected=[dict(work=d["work"], part="1", quote=d["text"])])
                 for d in docs]
        index = MagicMock()
        index.client.query_points.side_effect = lambda *a, limit, **kw: SimpleNamespace(
            points=[SimpleNamespace(id=pid) for pid in (1, 2)[:limit]])
        with patch.object(compare, "LocalIndex", return_value=index):
            first, second = evaluate.evaluate(dict(documents=docs, cases=cases), depth=1)["cases"]
        self.assertEqual([call.kwargs["limit"] for call in index.client.query_points.call_args_list], [1, 1])
        self.assertEqual(first["first_relevant_rank"], 1)
        self.assertIsNone(second["first_relevant_rank"])
        self.assertEqual(second["single_signal_passage_recall"], {"wording_rank":1, "semantic_rank":0})


@unittest.skipUnless(os.getenv("NARRATIVEIQ_TEST_MODEL") == "1", "requires cached English model")
class SemanticSmokeTest(unittest.TestCase):
    def test_paraphrase_across_formats_and_unrelated_target(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            db = vault.connect(folder)
            with db:
                q = vault.ingest(db,"Script","Opening","GROOM: He called off the wedding.")
                t = vault.ingest(db,"Prose","Chapter","The marriage ceremony was cancelled.")
                u = vault.ingest(db,"Unrelated","Chapter","Engineers inspected the submarine hull.")
            index = compare.LocalIndex(folder)
            try:
                run = compare.create_run(db,[q],[t,u],True,0.45)
                list(compare.scan(db,run,index))
                by_target = {r["t"]:r for r in compare.report(db,run)}
                self.assertEqual(by_target[t]["state"],"Complete",by_target[t]["error"])
                self.assertEqual(by_target[t]["matches"],1)
                self.assertEqual(by_target[u]["matches"],0)
                row = db.execute("SELECT semantic,lexical FROM finding").fetchone()
                self.assertIsNone(row["lexical"])
                self.assertGreaterEqual(row["semantic"],0.45)
                hits = compare.quick_search(db,index,"They cancelled the ceremony.",[t,u],2)
                self.assertEqual(hits[0][0],vault.passages(db,t)[0]["id"])
            finally:
                index.client.close()
                db.close()
