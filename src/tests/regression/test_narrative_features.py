"""Coreference, moved scenes, exposition, conflict density and sentence retrieval."""

import tempfile
import unittest

from src.core import intelligence, vault
from src.core.intelligence import detect_moved_scenes
from src.core.editorial import exposition_overload, conflict_density
from src.engine.character_analysis import resolve_coreferences


def regression(cls):
    """Mark a test class as a @regression test (documentary only)."""
    cls._regression = True
    return cls


# ---------------------------------------------------------------------------
# E5 — Coreference chain merger
# ---------------------------------------------------------------------------

@regression
class TestE5CoreferenceChainMerger(unittest.TestCase):
    """resolve_coreferences() builds chains and unresolved lists."""

    def _passages(self, texts):
        return [{"text": t, "speaker": "", "episode": "1"} for t in texts]

    def test_masculine_pronoun_resolved_to_last_named_entity(self):
        passages = self._passages([
            "Ravi entered the room. He sat down quietly."
        ])
        result = resolve_coreferences(passages)
        self.assertEqual(len(result), 1)
        chains = result[0]["resolved_chains"]
        self.assertTrue(len(chains) >= 1, "Expected at least one resolved pronoun chain")
        he_chain = next((c for c in chains if c["pronoun"].lower() == "he"), None)
        self.assertIsNotNone(he_chain, "Expected 'he' to be resolved")
        self.assertEqual(he_chain["anchor"], "Ravi")

    def test_feminine_pronoun_resolved_to_last_named_entity(self):
        passages = self._passages([
            "Mira walked into the office. She picked up the report."
        ])
        # Provide character gender hint.
        characters = [{"name": "Mira", "text_snippets": ["She arrived."]}]
        result = resolve_coreferences(passages, characters)
        chains = result[0]["resolved_chains"]
        she_chain = next((c for c in chains if c["pronoun"].lower() == "she"), None)
        self.assertIsNotNone(she_chain, "Expected 'she' to be resolved")
        self.assertEqual(she_chain["anchor"], "Mira")

    def test_plural_pronoun_unresolved_when_no_anchor(self):
        passages = self._passages([
            "They decided to leave the city at dawn."
        ])
        result = resolve_coreferences(passages)
        unresolved = result[0]["unresolved_pronouns"]
        texts = [u["text"].lower() for u in unresolved]
        self.assertIn("they", texts, "Ambiguous 'they' should be in unresolved_pronouns")

    def test_string_input_returned_unchanged(self):
        result = resolve_coreferences("plain text string")
        self.assertEqual(result, "plain text string")

    def test_empty_passage_list_returns_empty(self):
        result = resolve_coreferences([])
        self.assertEqual(result, [])

    def test_resolved_chains_key_always_present(self):
        passages = self._passages(["No pronouns here at all."])
        result = resolve_coreferences(passages)
        self.assertIn("resolved_chains", result[0])
        self.assertIn("unresolved_pronouns", result[0])
        self.assertIn("resolved_text", result[0])


# ---------------------------------------------------------------------------
# D15 — Moved-scene detection
# ---------------------------------------------------------------------------

@regression
class TestD15MovedSceneDetection(unittest.TestCase):
    """detect_moved_scenes() identifies events at different positions."""

    def _make_event(self, ev_type, pos):
        return {
            "type": ev_type,
            "normalized_position": pos,
            "polarity": "affirmed",
            "status": "text cue",
            "source": {"work": "TestWork", "part": "ep1", "passage": 1,
                       "start": 0, "end": 10, "quote": f"{ev_type} event"},
        }

    def test_same_position_not_flagged(self):
        draft = [self._make_event("betrayal", 0.60)]
        ref   = [self._make_event("betrayal", 0.62)]
        moved = detect_moved_scenes(draft, ref, position_tolerance=0.25)
        self.assertEqual(moved, [], "Events within tolerance should not be flagged")

    def test_distant_event_flagged_as_moved(self):
        draft = [self._make_event("protection", 0.10)]
        ref   = [self._make_event("protection", 0.80)]
        moved = detect_moved_scenes(draft, ref, position_tolerance=0.25)
        self.assertEqual(len(moved), 1)
        self.assertEqual(moved[0]["event_type"], "protection")
        self.assertGreater(moved[0]["position_delta"], 0.25)

    def test_different_event_types_not_matched(self):
        draft = [self._make_event("betrayal", 0.10)]
        ref   = [self._make_event("protection", 0.90)]
        moved = detect_moved_scenes(draft, ref, position_tolerance=0.25)
        self.assertEqual(moved, [], "Different event types must not be matched")

    def test_missing_position_skipped(self):
        draft = [{"type": "betrayal", "source": {}}]  # no normalized_position
        ref   = [self._make_event("betrayal", 0.80)]
        moved = detect_moved_scenes(draft, ref, position_tolerance=0.25)
        self.assertEqual(moved, [], "Events without normalized_position must be skipped")

    def test_empty_inputs_return_empty(self):
        self.assertEqual(detect_moved_scenes([], []), [])
        self.assertEqual(detect_moved_scenes([], [self._make_event("betrayal", 0.5)]), [])

    def test_results_sorted_by_descending_delta(self):
        draft = [self._make_event("betrayal", 0.05), self._make_event("protection", 0.10)]
        ref   = [self._make_event("betrayal", 0.95), self._make_event("protection", 0.90)]
        moved = detect_moved_scenes(draft, ref, position_tolerance=0.25)
        self.assertEqual(len(moved), 2)
        self.assertGreaterEqual(moved[0]["position_delta"], moved[1]["position_delta"])


# ---------------------------------------------------------------------------
# N4 — Exposition overload
# ---------------------------------------------------------------------------

@regression
class TestN4ExpositionOverload(unittest.TestCase):
    """exposition_overload() flags episodes dominated by setup cues."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = vault.connect(self.tmp.name)
        self.addCleanup(self.db.close)

    def test_exposition_heavy_episode_flagged(self):
        # Build an episode with mostly exposition-cue text.
        parts = [
            ("Episode 1",
             "The narrator introduces the background. "
             "This establishes the setting and describes the protagonist's context. "
             "The narrator explains the history of the family in detail. "
             "Introduction to all the key characters follows."),
        ]
        intelligence.import_parts(self.db, "ExpoStory", parts)
        revs = list(vault.latest(self.db))
        rev_ids = [r["id"] for r in revs if r["work"] == "ExpoStory"]
        result = exposition_overload(self.db, rev_ids, overload_threshold=0.30)
        self.assertGreaterEqual(result["total_episodes"], 1)
        # At least one episode should be flagged.
        self.assertGreater(len(result["overloaded_episodes"]), 0,
                           "High-exposition episode should be flagged")

    def test_action_heavy_episode_not_flagged(self):
        parts = [("Episode 1",
                  "Mira fought back and confronted the enemy. "
                  "She attacked with full force and threatened to reveal the truth.")]
        intelligence.import_parts(self.db, "ActionStory", parts)
        revs = list(vault.latest(self.db))
        rev_ids = [r["id"] for r in revs if r["work"] == "ActionStory"]
        result = exposition_overload(self.db, rev_ids, overload_threshold=0.60)
        self.assertEqual(result["overloaded_episodes"], [],
                         "Action-heavy episode must not be flagged for exposition overload")

    def test_result_has_required_keys(self):
        intelligence.import_parts(self.db, "KeyStory", [("Episode 1", "Some text.")])
        revs = list(vault.latest(self.db))
        rev_ids = [r["id"] for r in revs if r["work"] == "KeyStory"]
        result = exposition_overload(self.db, rev_ids)
        for key in ("total_episodes", "overloaded_episodes", "threshold"):
            self.assertIn(key, result)


# ---------------------------------------------------------------------------
# N5 — Conflict density
# ---------------------------------------------------------------------------

@regression
class TestN5ConflictDensity(unittest.TestCase):
    """conflict_density() computes conflict cues per 1 000 words."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = vault.connect(self.tmp.name)
        self.addCleanup(self.db.close)

    def test_high_conflict_episode_has_nonzero_density(self):
        parts = [
            ("Episode 1",
             "He fought the attacker and threatened to kill the guard. "
             "She confronted the enemy directly and challenged his authority. "
             "The rival attacked and tried to betray her. "
             "Violence erupted as the conflict reached its peak."),
        ]
        intelligence.import_parts(self.db, "ConflictStory", parts)
        revs = list(vault.latest(self.db))
        rev_ids = [r["id"] for r in revs if r["work"] == "ConflictStory"]
        result = conflict_density(self.db, rev_ids)
        self.assertGreater(result["mean_density"], 0.0,
                           "Conflict-heavy text must have non-zero density")

    def test_peaceful_episode_has_lower_density(self):
        parts = [
            ("Episode 1",
             "She walked through the garden. The flowers were in bloom. "
             "He sat by the pond and read quietly. Peace surrounded them."),
        ]
        intelligence.import_parts(self.db, "PeacefulStory", parts)
        revs = list(vault.latest(self.db))
        rev_ids_peace = [r["id"] for r in revs if r["work"] == "PeacefulStory"]
        parts2 = [
            ("Episode 1",
             "He fought and attacked the rival. The enemy threatened and assaulted. "
             "Violence and conflict erupted everywhere."),
        ]
        intelligence.import_parts(self.db, "ViolentStory", parts2)
        revs2 = list(vault.latest(self.db))
        rev_ids_viol = [r["id"] for r in revs2 if r["work"] == "ViolentStory"]
        peace = conflict_density(self.db, rev_ids_peace)["mean_density"]
        violent = conflict_density(self.db, rev_ids_viol)["mean_density"]
        self.assertLess(peace, violent,
                        "Peaceful episode must have lower conflict density than violent episode")

    def test_result_has_required_keys(self):
        intelligence.import_parts(self.db, "KeyStory2", [("Episode 1", "Some text here.")])
        revs = list(vault.latest(self.db))
        rev_ids = [r["id"] for r in revs if r["work"] == "KeyStory2"]
        result = conflict_density(self.db, rev_ids)
        self.assertIn("episodes", result)
        self.assertIn("mean_density", result)
        for ep in result["episodes"]:
            for key in ("revision", "words", "conflict_cue_count", "density_per_1k"):
                self.assertIn(key, ep)


# ---------------------------------------------------------------------------
# B18 — Sentence-level similarity search
# ---------------------------------------------------------------------------

@regression
class TestB18SentenceLevelSearch(unittest.TestCase):
    """sentence_similarity_search() returns sentence-level hits above threshold."""

    def test_wording_index_returns_empty_list(self):
        """WordingIndex has no encoder: B18 must return [] gracefully."""
        from src.core.story_search import sentence_similarity_search
        from src.core import intelligence
        idx = intelligence.WordingIndex()
        # WordingIndex has no .encoder attribute; function must return [] without error.
        result = sentence_similarity_search(None, idx, "test query", [])
        self.assertEqual(result, [])

    def test_function_signature_accepts_all_params(self):
        """B18 function exists and accepts the documented keyword arguments."""
        from src.core.story_search import sentence_similarity_search
        import inspect
        sig = inspect.signature(sentence_similarity_search)
        for param in ("db", "index", "query_text", "target_revisions", "limit", "min_cosine"):
            self.assertIn(param, sig.parameters,
                          f"B18 sentence_similarity_search is missing parameter: {param}")

    def test_empty_revisions_returns_empty(self):
        """When no target revisions are given, return an empty list."""
        from src.core.story_search import sentence_similarity_search
        from src.core import intelligence

        class FakeEncoder:
            def encode(self, texts, **kw):
                import numpy as np
                return np.ones((len(texts), 10))

        class FakeIndex:
            encoder = FakeEncoder()

        result = sentence_similarity_search(None, FakeIndex(), "query text", [])
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
