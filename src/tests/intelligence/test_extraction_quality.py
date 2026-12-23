"""
Extraction quality regression tests.
Tests character, relationship and event extraction against labeled examples.
These are minimum quality gates — they do not establish production accuracy.
"""
import unittest
import sys
sys.path.insert(0, ".")

from src.engine.character_analysis import extract_names, extract_relationships
from src.engine.event_analysis import extract_events
from src.engine.preprocessing import split_sentences


class TestNameExtraction(unittest.TestCase):

    def test_english_names_extracted(self):
        text = "Alice arrived at the airport. Bob greeted her warmly."
        names = extract_names(text)
        self.assertIn("Alice", names, "English name Alice not extracted")
        self.assertIn("Bob", names, "English name Bob not extracted")

    def test_hindi_names_extracted(self):
        text = "राम ने श्याम को बुलाया। सीता भी वहाँ थी।"
        names = extract_names(text)
        # At least one name should be found
        self.assertGreater(len(names), 0,
            "Hindi name extraction returned zero results")

    def test_marathi_names_extracted(self):
        text = "रामने श्यामला भेटले. सीता तिथे होती."
        names = extract_names(text)
        self.assertGreater(len(names), 0,
            "Marathi name extraction returned zero results")


class TestRelationshipExtraction(unittest.TestCase):

    def test_romantic_direction(self):
        text = "Alice loves Bob deeply."
        rels = extract_relationships(["Alice", "Bob"], text)
        romantic = [r for r in rels if r["type"] == "romantic"]
        self.assertTrue(any(r["source"] == "Alice" for r in romantic),
            "Romantic relationship direction incorrect — Alice should be source")

    def test_betrayal_direction(self):
        text = "Bob betrayed Alice's trust."
        rels = extract_relationships(["Alice", "Bob"], text)
        betrayal = [r for r in rels if r["type"] == "betrayal"]
        self.assertTrue(any(r["source"] == "Bob" for r in betrayal),
            "Betrayal direction incorrect — Bob should be source")

    def test_no_self_relationship(self):
        text = "Alice loves Alice." # Unusual but should not create self-loop
        rels = extract_relationships(["Alice"], text)
        self.assertFalse(
            any(r["source"] == r["target"] for r in rels),
            "Self-relationship should not be created"
        )


class TestEventExtraction(unittest.TestCase):

    def test_english_betrayal(self):
        text = "He betrayed her trust after years of friendship."
        events = extract_events(text)
        types = [e.get("type", e.get("event_type", "")) for e in events]
        self.assertIn("betrayal", types, "English betrayal event not extracted")

    def test_hindi_betrayal(self):
        text = "राम ने श्याम को धोखा दिया।"
        events = extract_events(text, lang="hindi")
        self.assertGreater(len(events), 0,
            "Hindi betrayal event extraction returned zero results")

    def test_marathi_betrayal(self):
        text = "रामने श्यामला फसवले."
        events = extract_events(text, lang="marathi")
        self.assertGreater(len(events), 0,
            "Marathi betrayal event extraction returned zero results")

    def test_english_romance(self):
        text = "She fell in love with him at the airport."
        events = extract_events(text)
        types = [e.get("type", e.get("event_type", "")) for e in events]
        self.assertTrue(
            any(t in ("romance", "romantic") for t in types),
            "English romance event not extracted"
        )


class TestSentenceSplitting(unittest.TestCase):

    def test_english_split(self):
        text = "He was happy. She smiled back."
        sentences = split_sentences(text)
        self.assertEqual(len(sentences), 2,
            f"Expected 2 English sentences, got {len(sentences)}: {sentences}")

    def test_hindi_danda_split(self):
        text = "वह बहुत खुश था। उसने मुस्कुराया।"
        sentences = split_sentences(text)
        self.assertEqual(len(sentences), 2,
            f"Expected 2 Hindi sentences, got {len(sentences)}: {sentences}"
            "\n(Danda '।' split may still be broken)")

    def test_mixed_script_split(self):
        text = "He said, 'Main theek hoon.' She replied, 'Mujhe khushi hai.'"
        sentences = split_sentences(text)
        self.assertGreater(len(sentences), 0,
            "Mixed script sentence splitting returned empty")


if __name__ == "__main__":
    unittest.main()
