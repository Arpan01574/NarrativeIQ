from contextlib import closing
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.core import story_search, vault


class TokenIndex:
    collection = "test"

    def vectors(self, rows):
        tokens = ("open", "hide", "ask", "leave")
        return np.eye(4)[[tokens.index(row["text"]) for row in rows]]


class WholeStoryTests(unittest.TestCase):
    def test_order_citations_and_current_revisions(self):
        with TemporaryDirectory() as folder, closing(vault.connect(folder)) as db:
            for work, sequence in (("Query", ["open", "hide", "ask", "leave"]),
                                   ("Ordered", ["open", "hide", "ask", "leave"]),
                                   ("Reversed", ["leave", "ask", "hide", "open"])):
                for part, verb in zip((2, 3, 10, 11), sequence, strict=True):
                    vault.ingest(db, work, str(part), verb)
            old = vault.ingest(db, "Short", "1", "hide")
            current = vault.ingest(db, "Short", "1", "ask")
            result = story_search.search(db, TokenIndex(), "Query")
            ranked = {r["work"]: r for r in result["ranked"]}
            self.assertEqual(result["ranked"][0]["work"], "Ordered")
            self.assertEqual([r["score"] for r in (ranked["Ordered"], ranked["Reversed"])], [1, 0])
            self.assertEqual(ranked["Short"]["revisions"], [current])
            self.assertNotIn(old, result["query_revisions"])
            self.assertNotIn("Query", ranked)
            self.assertEqual(len(ranked["Short"]["evidence"]), 1)
            for link, verb in zip(ranked["Ordered"]["evidence"], ("open", "hide", "ask", "leave"), strict=True):
                for side, work in (("query_passage", "Query"), ("target_passage", "Ordered")):
                    rev = db.execute("SELECT r.work,r.source FROM revision r JOIN passage p ON r.id=p.rev WHERE p.id=?",
                                     (link[side],)).fetchone()
                    self.assertEqual(tuple(rev), (work, verb))
            with self.assertRaises(ValueError):
                story_search.search(db, TokenIndex(), "Query", ["Query"])


if __name__ == "__main__":
    unittest.main()
