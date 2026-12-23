"""Regression coverage for legacy layouts, narrative cues, comparisons and evaluation."""

import os
import unittest
import numpy as np
import networkx as nx

from src.engine.preprocessing import detect_narrative_format, clean_text, split_sentences, chunk_episodes
from src.engine.semantic_analysis import compare_chunks, best_matches
from src.engine.character_analysis import extract_characters, build_character_graph, role_signature, extract_relationships
from src.engine.event_analysis import extract_events, lcs_event_alignment
from src.engine.bio_scores import dopamine_score, curiosity_index, classify_emotional_arc, cliffhanger_score
from src.engine.comparison import weighted_15dim_score
from src.engine.evaluation import evaluate_against_negatives, full_ablation_suite

from src import cli as main


class TestPreprocessing(unittest.TestCase):
    def test_format_detector_screenplay(self):
        text = "INT. LIVING ROOM - DAY\nACTION: Kabir enters the hall looking for his documents."
        self.assertEqual(detect_narrative_format(text), "vertical_screenplay")

    def test_format_detector_audio_fiction(self):
        text = "Format: Audio Fiction\nNARRATOR: The night was dark and full of tension."
        self.assertEqual(detect_narrative_format(text), "audio_fiction")

    def test_clean_text(self):
        dirty = "\ufeffHello world   \n\n\n\n\nNext line"
        cleaned = clean_text(dirty)
        self.assertNotIn("\ufeff", cleaned)
        self.assertNotIn("\n\n\n", cleaned)

    def test_sentence_splitter(self):
        text = "This is sentence one. This is sentence two! Is this three? हाँ यह चौथा है।"
        s = split_sentences(text)
        self.assertGreaterEqual(len(s), 3)

    def test_chunking(self):
        passages = [
            {"text": f"Line {i} of the manuscript.", "episode": "1"}
            for i in range(12)
        ]
        chunks = chunk_episodes(passages, chunk_size=4)
        self.assertEqual(len(chunks), 3)


class TestSemanticAnalysis(unittest.TestCase):
    def test_cosine_similarity(self):
        a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        b = np.array([[1.0, 0.0], [0.7071, 0.7071]], dtype=np.float32)
        mat = compare_chunks(a, b)
        self.assertEqual(mat.shape, (2, 2))
        self.assertAlmostEqual(mat[0, 0], 1.0, places=4)
        matches = best_matches(mat)
        self.assertEqual(len(matches), 2)
        self.assertEqual(matches[0]["chunk_b"], 0)


class TestCharacterAnalysis(unittest.TestCase):
    def test_character_extraction_and_roles(self):
        passages = [
            {"speaker": "Rahul", "text": "Rahul told Priya that his father betrayed him.", "episode": "1"},
            {"speaker": "Priya", "text": "Priya warned Rahul about his enemy Vikram.", "episode": "1"},
        ]
        chars = extract_characters(passages)
        names = {c["name"] for c in chars}
        self.assertIn("Rahul", names)
        self.assertIn("Priya", names)

        rels = extract_relationships(passages, chars)
        g = build_character_graph(rels)
        self.assertIsInstance(g, nx.MultiDiGraph)

    def test_role_signature(self):
        c = {"power_level": "high", "alignment": "protagonist", "family_role": "child", "arc": "rises"}
        sig = role_signature(c)
        self.assertEqual(sig, ("high", "protagonist", "child", "rises"))


class TestEventAnalysis(unittest.TestCase):
    def test_source_grounded_event_extraction(self):
        passages = [
            {"id": 101, "episode": "1", "speaker": "Arjun",
             "text": "Arjun discovered that Rajesh was his biological father and real owner of the estate."}
        ]
        events = extract_events(passages)
        self.assertEqual(len(events), 1)
        ev = events[0]
        # SemEval 2026 requirements
        self.assertEqual(ev["source_passage_id"], 101)
        self.assertIn("biological father", ev["source_text"])
        self.assertEqual(ev["event_type"], "identity_revelation")

    def test_lcs_event_alignment(self):
        events_a = [{"event_type": "discovery"}, {"event_type": "betrayal"}, {"event_type": "revenge"}]
        events_b = [{"event_type": "discovery"}, {"event_type": "conflict"}, {"event_type": "betrayal"}, {"event_type": "revenge"}]
        pairs = lcs_event_alignment(events_a, events_b)
        self.assertEqual(len(pairs), 3)


class TestBiologyScores(unittest.TestCase):
    def test_dopamine_score_schultz(self):
        # Schultz 1997: high similarity = low dopamine
        novel_scene = dopamine_score(0.10)
        cliche_scene = dopamine_score(0.90)
        self.assertEqual(novel_scene, 90.0)
        self.assertEqual(cliche_scene, 10.0)
        self.assertGreater(novel_scene, cliche_scene)

    def test_curiosity_index_loewenstein(self):
        # Loewenstein 1994: revealed = 0.2 -> curiosity = 80
        self.assertEqual(curiosity_index(0.2), 80.0)
        self.assertEqual(curiosity_index(0.8), 20.0)

    def test_emotional_arc_reagan(self):
        # Reagan 2016 6 canonical arcs
        rising = [0.1, 0.3, 0.5, 0.7, 0.9]
        arc = classify_emotional_arc(rising)
        self.assertEqual(arc, "rags_to_riches")

    def test_cliffhanger_score_zeigarnik(self):
        # Zeigarnik 1927
        score = cliffhanger_score(episode_end_sentiment=-0.8, next_arc_novelty=75.0)
        self.assertGreater(score, 0)


class TestFinalScoringAndAblation(unittest.TestCase):
    def test_15_dimension_scoring(self):
        result = weighted_15dim_score(
            sentence_sim=0.8, episode_sim=0.7, plot_sim=0.9, arc_sim=0.85,
            char_role_sim=0.75, char_rel_sim=0.7, char_motiv_sim=0.6,
            event_sim=0.8, chrono_sim=0.75, twist_sim=0.7, theme_sim=0.85,
            conflict_sim=0.8, narrative_arc_sim=0.85, setting_sim=0.5, ending_sim=0.6
        )
        self.assertIn("overall", result)
        self.assertIn("dimensions", result)
        self.assertIn("groups", result)
        self.assertEqual(len(result["dimensions"]), 15)
        self.assertGreater(result["overall"], 70.0)

    def test_arn_negative_evaluation(self):
        q = np.array([[1.0, 0.0]], dtype=np.float32)
        true_match = np.array([[0.95, 0.05]], dtype=np.float32)
        negs = {"same_genre_different_plot": np.array([[0.1, 0.9]], dtype=np.float32)}
        eval_res = evaluate_against_negatives(q, true_match, negs)
        self.assertTrue(eval_res["true_retelling_ranked_first"])
        self.assertGreater(eval_res["margin"], 0.5)

    def test_ablation_suite(self):
        metrics = {"sentence_sim": 0.8, "episode_sim": 0.7, "event_sim": 0.75}
        suite = full_ablation_suite(metrics)
        self.assertEqual(len(suite), 6)
        self.assertEqual(suite[0]["step"], 1)
        self.assertEqual(suite[5]["step"], 6)


class TestEndToEndPipeline(unittest.TestCase):
    @unittest.skipUnless(os.getenv("NARRATIVEIQ_TEST_MODEL") == "1", "requires local multilingual MiniLM")
    def test_run_comparison_on_passages(self):
        # Test full pipeline with mock passages
        passages_a = [
            {"id": 1, "episode": "1", "speaker": "Aarav", "text": "Aarav discovered his true identity as the heir.", "channel": "dialogue"},
            {"id": 2, "episode": "2", "speaker": "Kabir", "text": "Kabir betrayed Aarav out of sheer revenge and anger.", "channel": "action"},
            {"id": 3, "episode": "3", "speaker": "Aarav", "text": "Aarav became rich and confronted his enemy in court.", "channel": "dialogue"},
        ]
        passages_b = [
            {"id": 10, "episode": "1", "speaker": "Dev", "text": "Dev discovered his real father was the king.", "channel": "dialogue"},
            {"id": 20, "episode": "2", "speaker": "Rohan", "text": "Rohan deceived Dev and took his family wealth.", "channel": "action"},
            {"id": 30, "episode": "3", "speaker": "Dev", "text": "Dev rose to power and took revenge against his enemies.", "channel": "dialogue"},
        ]
        report = main.run_comparison(passages_a, passages_b, model_name="minilm")
        self.assertIn("overall_similarity", report)
        self.assertIn("scores_15dim", report)
        self.assertIn("bio_scores", report)
        self.assertIn("explanation", report)
        self.assertGreaterEqual(report["overall_similarity"], 0.0)


if __name__ == "__main__":
    unittest.main()
