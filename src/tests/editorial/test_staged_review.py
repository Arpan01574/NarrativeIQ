"""Fixed local examples for shortlist boundaries, editing safety and revision metrics."""
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.core import editorial, editorial_review, example, intelligence, reranking, vault
from src.scripts.benchmarks.benchmark_reranking import metrics


class StagedReview(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = vault.connect(temp.name)
        self.addCleanup(self.db.close)
        self.index = intelligence.WordingIndex()

    def add(self, name, *parts):
        return intelligence.import_parts(self.db, name, [(str(i), p) for i, p in enumerate(parts, 1)],
                                         language="en", fmt="Prose")

    def sample(self):
        revisions, scope = example.prepare(self.db)
        return intelligence.analyze(self.db, self.index, example.DRAFT, revisions=revisions, scope=scope)

    def test_shortlist_can_promote_a_low_ranked_story(self):
        refs = {f"R{i:02}": self.add(f"R{i:02}", f"An ordinary morning {i}.") for i in range(25)}
        draft = self.add("Draft", "An ordinary morning.")
        with patch.object(reranking, "_model") as load:
            model = load.return_value
            model.score.side_effect = lambda _, docs: ({n: float(n == "R16") for n in docs}, 0)
            report = intelligence.analyze(self.db, self.index, "Draft", revisions=draft, scope=refs, reranker="neural")
            model.score.assert_called_once()
        trace = report["retrieval"]["candidates"]
        self.assertEqual((report["candidates_searched"], len(trace), report["shortlist_size"],
                          len(report["ranked"])), (25, 20, 10, 5))
        self.assertEqual(len({r["work"] for r in trace}), 20)
        promoted = next(c for c in trace if c["work"] == "R16")
        self.assertGreater(promoted["hybrid_rank"], 10)
        self.assertTrue(promoted["selected"])
        self.assertEqual(promoted["neural_rank"], 1)
        self.assertFalse(report["editorial_summary"]["roadmap"])
        self.assertIn("No substantial", report["editorial_summary"]["conclusion"])
        self.assertIsNone(report["ranked"][0]["dimensions"]["character"])
        self.assertIsNone(report["ranked"][0]["dimensions"]["overall"])

    def test_wide_selection_uses_phrases_and_context(self):
        titles = [(1-i/30, f"R{i}") for i in range(30)]
        chosen, trace, ranks = reranking.select(None, [], {}, titles, [], {}, {"R29": {("p",)}},
                                               {("p",): 1}, {"R28": 1.0}, [], None, 5, "hybrid")
        self.assertTrue({"R28", "R29"} <= chosen)
        self.assertFalse(ranks)
        self.assertEqual(len(trace["candidates"]), 20)

    def test_keep_beginning_decision_and_ending(self):
        revs = self.add("First", "An opening.", "A corridor.", "Mira betrayed Ravi.",
                        "More scenery.", "A distant shore.")
        excerpt = reranking.representative(self.db, revs, [{"span": [revs[2], 0, 19]}])
        self.assertEqual(excerpt, "An opening.\nMira betrayed Ravi.\nA distant shore.")
        tokens = reranking.compact_tokens(list(range(10000)))
        self.assertEqual((len(tokens), tokens[0], tokens[-1]), (112, 0, 9999))
        self.assertIn(5000, tokens)

    def test_hybrid_checks_consistency_of_disguised_roles(self):
        def cast(a, b):
            return [dict(index=0, actor=a, affected=b), dict(index=1, actor=b, affected=a)]
        chain = dict(pairs=[(0, 0), (1, 1)])
        draft = cast("A", "B")
        match = cast("C", "D")
        self.assertEqual(reranking.role_consistency(draft, match, chain), 1)
        match[1].update(actor="C", affected="D")
        self.assertEqual(reranking.role_consistency(draft, match, chain), -1)
        self.assertIsNone(reranking.role_consistency(draft, cast("unknown", "unknown"), chain))

    def test_one_reference_skips_the_neural_model(self):
        self.add("Draft", "The dog ran home.")
        refs = {"One": self.add("One", "A kitten slept downstairs.")}
        with patch.object(reranking, "_model") as load:
            report = intelligence.analyze(self.db, self.index, "Draft", scope=refs, reranker="neural")
            load.assert_not_called()
        self.assertIsNone(report["retrieval"]["model"])
        self.assertEqual(len(report["ranked"]), 1)

    def test_repeated_sequences_and_top_three_priorities(self):
        draft = self.add("Draft", "Lena betrayed Paul.", "Paul protected Lena.", "Lena confronted Paul.")
        refs = {f"Archive {i}": self.add(f"Archive {i}", "Iris betrayed Jack.",
                                        "Jack protected Iris.", "Iris confronted Jack.") for i in range(6)}
        report = intelligence.analyze(self.db, self.index, "Draft", revisions=draft, scope=refs)
        summary = report["editorial_summary"]
        self.assertEqual(len(summary["roadmap"]), 3)
        recurring = summary["recurring"][0]
        self.assertEqual(len(recurring["references"]), 5)
        self.assertEqual(recurring["catalogue_count"], 6)
        self.assertEqual(recurring["draft"][0]["revision"], draft[0])
        self.assertEqual(len(report["ranked"][0]["suggestions"]), 3)
        self.assertEqual(report["measurements"]["predictability"], 1.)
        self.assertTrue(summary["predictable"])

    def test_check_proposal_across_past_and_future_without_saving(self):
        draft = self.add("Draft", "Ruth works as a doctor.", "Ruth betrayed Jonah.", "Jonah confronted Ruth.")
        refs = {"Book": self.add("Book", "Asha betrayed Nila. Nila confronted Asha.")}
        report = intelligence.analyze(self.db, self.index, "Draft", revisions=draft, scope=refs)
        option = report["ranked"][0]["suggestions"][0]
        before = self.db.total_changes
        check = editorial_review.preview(report, option, "Ruth works as a banker. Ruth protected Jonah.",
                                         ["Ruth works as a banker. Ruth protected Jonah!"])
        self.assertEqual(before, self.db.total_changes)
        review = check["edit_review"]
        self.assertEqual(review["parts_checked"], 3)
        self.assertEqual(review["earlier"][0]["revision"], draft[0])
        self.assertEqual(review["later"][-1]["revision"], draft[2])
        self.assertEqual(review["closest_alternative"], 1.)
        self.assertTrue(any("occupation" in n for n in check["review_notes"]))
        self.assertEqual(review["continuity_flags"], 1)
        new_role = editorial_review.preview(report, option, "The assistant stopped Ruth before she could confess.")
        self.assertTrue(any("assistant" in warning for warning in new_role["review_notes"]))
        with self.assertRaises(ValueError):
            editorial_review.preview(report, option, "  ")

    def test_local_brief_saved_once_and_rescan_keeps_measurements(self):
        report = self.sample()
        rid = intelligence.save_run(self.db, report)
        fake = {k: "Check the earlier promise." for k in
                ("first_revision", "character_choice", "twist_and_hook", "continuity_check")}
        fake["continuity_check"] = "Why would the other character forgive the lead?"
        with patch.object(editorial, "generate", return_value=json.dumps(fake)) as generate:
            intelligence.generate_brief(self.db, rid, "local", editor="reviewer")
            intelligence.generate_brief(self.db, rid, "local")
            generate.assert_called_once()
        saved = intelligence.export_run(self.db, rid)
        self.assertEqual(saved["editorial_brief"]["sections"], fake)
        row = saved["ranked"][0]
        intelligence.decide(self.db, rid, row["work"], 0, "The council called a new vote.")
        revised = intelligence.accepted_revisions(self.db, rid, saved["query_revisions"])
        after = intelligence.analyze(self.db, self.index, saved["query"], revisions=revised,
                                     scope=saved["reference_scope"], baseline=saved)
        result = next(c for c in after["comparison_to_baseline"] if c["work"] == row["work"])
        self.assertEqual(len(result["changes"]), 6)
        self.assertEqual(result["changes"]["originality"]["before"], saved["measurements"]["originality"])
        self.assertEqual(result["changes"]["continuity"]["after"], after["measurements"]["continuity"])
        self.assertNotIn("editorial_brief", after)

    def test_measure_top_three_top_five_and_review_separately(self):
        case = dict(query="example", ranked=[dict(work=str(i)) for i in range(5)],
                    retrieval={"candidates": [dict(work="3", selected=True)]})
        data = metrics([case], {"example": {"is_retelling": True}}, {"example": "3"})
        self.assertEqual(data["retellings"], dict(total=1, top1=0, top3=0, top5=1, reviewed=0, wide=1, deep=1))

    def test_brief_rejects_repeating_the_original_and_does_not_persist_it(self):
        report = self.sample()
        rid = intelligence.save_run(self.db, report)
        fake = dict(first_revision=report["editorial_summary"]["roadmap"][0]["source"]["quote"],
                    character_choice="Make a choice.", twist_and_hook="Change the ending.",
                    continuity_check="Does it follow?")
        with patch.object(editorial, "generate", return_value=json.dumps(fake)) as generate:
            with self.assertRaises(ValueError):
                intelligence.generate_brief(self.db, rid, "local")
            self.assertEqual(generate.call_count, 2)
        self.assertNotIn("editorial_brief", intelligence.export_run(self.db, rid))
