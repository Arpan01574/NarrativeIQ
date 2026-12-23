"""Regression checks for serial evidence, forecasting and local edit repair."""
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.core import compare, editorial_review, episode_alignment, narrative, option_review, story_signals
from src.scripts.studies import archive_forecast, forecast_study, transfer_study


class EpisodeEvidence(unittest.TestCase):
    def setUp(self):
        self.source = np.eye(10)

    def test_separate_a_fork_from_a_complete_arc(self):
        changed = self.source.copy()
        changed[6:9] = np.roll(changed[6:9], 1, axis=0)
        full = episode_alignment.compare(self.source, self.source)
        fork = episode_alignment.compare(self.source, changed)
        self.assertTrue(full["corroborated"])
        self.assertIsNone(full["shift"])
        self.assertEqual(fork["shift"]["draft_part"], 7)
        self.assertFalse(fork["corroborated"])
        self.assertEqual(episode_alignment.review_candidates({"a": full, "b": fork}), (["a"], "b"))
        json.dumps(fork)

    def test_a_shared_setting_or_short_opening_is_insufficient(self):
        repeated = np.ones((10, 1))
        shared = episode_alignment.compare(repeated, repeated)
        self.assertIsNone(shared["shift"])
        self.assertFalse(shared["corroborated"])
        early = self.source.copy()
        early[3:] = 0
        self.assertIsNone(episode_alignment.compare(self.source, early)["shift"])
        self.assertIsNone(episode_alignment.compare(self.source, self.source[:6]))
        self.assertIsNone(episode_alignment.compare(self.source[:5], self.source[:5]))

    def test_template_comparison_discards_working_vectors(self):
        changed = self.source.copy()
        changed[6:9] = 0
        rows = {key: episode_alignment.compare(self.source, ref, retain_positions=True)
                for key, ref in {"a": changed, "b": self.source,
                                 "c": -self.source, "d": -self.source}.items()}
        self.assertTrue(episode_alignment.resolve_templates(rows))
        self.assertGreater(rows["b"]["decision_margin"], 0)
        json.dumps(rows)

    def test_selection_remains_bounded_with_a_reserved_place(self):
        trace = {"candidates": [dict(work=x, selected=i < 3) for i, x in enumerate("abcde")]}
        chosen = episode_alignment.retain_candidates(trace, ["e", "absent"])
        self.assertEqual(chosen, set("abe"))
        self.assertEqual([r["work"] for r in trace["candidates"][:3]], list("abe"))
        self.assertEqual([r["shortlist_rank"] for r in trace["candidates"]], list(range(1, 6)))

    def test_ending_reduces_overall_even_with_identical_section_scores(self):
        serial = episode_alignment.compare(self.source, self.source)
        row = dict(order_evidence=dict(aligned=[1.]), section_similarity=.9, serial_support=serial)
        before = editorial_review.dimensions(row)["overall"]
        row["serial_support"] = dict(serial, sustained=.2, progression=.1, payoff_support=0.)
        self.assertLess(editorial_review.dimensions(row)["overall"], before)
        row["serial_support"] = {"sustained": .7}
        self.assertEqual(editorial_review.dimensions(row)["semantic"], .9)


class StudyDesign(unittest.TestCase):
    def test_independent_scripts_and_complete_negative_labels(self):
        used = set()
        for name in ("transfer", "holdout"):
            refs, queries, keys = transfer_study.inputs(name)
            self.assertEqual(len(refs), 12)
            self.assertEqual(len(queries), 36)
            self.assertEqual(len({k["group"] for k in keys.values()}), 12)
            self.assertEqual(len({b.lang for b in refs.values()}), 4)
            self.assertEqual(len({b.fmt for b in refs.values()}), 5)
            self.assertFalse(used.intersection(refs.keys() | queries.keys()))
            used.update(refs.keys() | queries.keys())
            predictions = {q: dict(pool=list(refs), ranked=[], citations=0) for q in queries}
            negative = next(q for q, k in keys.items() if k["kind"] == "negative")
            unrelated = next(n for n in refs if n != keys[negative]["target"])
            predictions[negative]["ranked"] = [dict(id=unrelated, rank=1, reason="flag")]
            run = dict(split=name, predictions=predictions)
            result = transfer_study.summary(transfer_study.score(run))
            self.assertEqual(result["negative_target_flags"], 0)
            self.assertEqual(result["negative_queries_with_flags"], 1)
            predictions[negative]["pool"].pop()
            with self.assertRaises(ValueError):
                transfer_study.score(run)

    @staticmethod
    def sequence(name, *events):
        return [dict(digest=name, keys=[], observed=x) for x in (None, *events)]

    def test_exclusions_apply_to_both_models(self):
        prefix = self.sequence("draft", "stay")
        refs = dict(copy=self.sequence("draft", "leave"), one=self.sequence("one", "stay"),
                    two=self.sequence("two", "stay"), withheld=self.sequence("three", "leave", "leave"))
        out = story_signals.continuation(prefix, refs, {"withheld"})
        self.assertEqual(out["works"], 2)
        self.assertEqual(out["alternatives"][0]["action"], "stay")
        self.assertEqual(forecast_study.frequency(prefix, refs, {"withheld"}), "stay")
        self.assertIsNone(story_signals.continuation(prefix, refs, {"withheld", "one"}))

    def test_forecast_is_invariant_to_unseen_ending(self):
        with patch.object(archive_forecast, "development", side_effect=lambda name: name != "draft"):
            refs = dict(one=self.sequence("a", "risk"), two=self.sequence("b", "hide"))
            early, late = [list(archive_forecast.collect(dict(refs, draft=self.sequence("c", "risk", last))))
                           for last in ("hide", "risk")]
        self.assertNotEqual(early[-1]["actual"], late[-1]["actual"])
        self.assertEqual(early[-1]["guess"], late[-1]["guess"])
        self.assertEqual(early[-1]["guess"], "risk")


class LocalChecks(unittest.TestCase):
    def test_parse_batches_skip_reviewed_or_oversize_passages(self):
        nlp = Mock(max_length=8)
        nlp.pipe.side_effect = lambda texts, **kwargs: (SimpleNamespace(text=t, sents=[]) for t in texts)
        rows = [dict(id=i, text=t) for i, t in enumerate(("a", "b", "too long!", "c"))]
        with patch.object(narrative, "_spacy_nlp", return_value=nlp):
            self.assertEqual(narrative._episode_events(rows, {1}, "rev", "part"), {0: [], 3: []})
        nlp.pipe.assert_called_once()

    def test_repeated_lines_keep_individual_embedding_ids(self):
        index = SimpleNamespace(lock=threading.Lock(), model_name="minilm", collection="test",
                                encoder=Mock(max_seq_length=128), client=Mock(),
                                models=SimpleNamespace(PointStruct=SimpleNamespace))
        index.encoder.tokenizer.num_special_tokens_to_add.return_value = 2
        index.encoder.tokenizer.encode.return_value = []
        index.client.retrieve.return_value = []
        index.encode = Mock(return_value=np.eye(2))
        rows = [dict(id=i, text=text, rev=str(i), channel="body")
                for i, text in enumerate(("same", "other", "same"))]
        out = compare.LocalIndex.vectors(index, rows)
        index.encode.assert_called_once_with(["same", "other"])
        self.assertEqual([p.id for p in index.client.upsert.call_args.kwargs["points"]], [0, 1, 2])
        np.testing.assert_array_equal(out[0], out[2])

    def test_local_repair_preserves_scope_and_rejects_borrowed_passages(self):
        item = dict(draft=dict(quote="Lou left."), archive=dict(quote="A different resolution."),
                    replacement="Kim left.", requires_revision=True, edit_review=dict(
                        possible_new_names=["Kim"], protected_at_risk=[dict(action="leave")]))
        answer = dict(title="Pause", replacement="Lou waited before leaving.",
                      suggestion="Delay it.", continuity_check="Does the timing still work?", work="fake")
        with patch.object(option_review.editorial, "generate", return_value=json.dumps(answer)) as writer:
            edit = option_review.propose_repair([item], 0, "local")
            self.assertNotIn("work", edit)
            payload = writer.call_args.args[2]
            self.assertEqual(payload["preserve"], ["leave"])
            self.assertEqual(payload["remove"], ["Kim"])
            self.assertNotIn("A different resolution.", json.dumps(payload))
            writer.return_value = json.dumps(dict(answer, replacement=item["archive"]["quote"]))
            with self.assertRaises(ValueError):
                option_review.propose_repair([item], 0, "local")
        self.assertEqual(item["replacement"], "Kim left.")
