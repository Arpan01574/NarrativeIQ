"""Study integrity checks. Reserved queries are never ranked in this suite."""
import unittest
from src.scripts.studies.family_study import inventory, verify_design, compose, aligned, load_book
from src.core.parser import parse, format_name
from src.core.story_cases import corpus


class StudyIntegrity(unittest.TestCase):
    def test_partition(self):
        data = inventory()
        self.assertEqual(len(data), 2)
        for split in data.values():
            self.assertEqual(len(split["manuscripts"]), 120)
            self.assertEqual(len(split["directions"]), 16)
            self.assertNotIn("untested",split["directions"].values())
            self.assertEqual(sum(split["controls"]["negative"].values()),20)
            self.assertEqual(set(split["labels"].values()), {20})
            self.assertEqual(set(split["formats"].values()), {16})

    def test_two_directions(self):
        for row in verify_design():
            if row["split"] != "development":
                continue
            source = compose(row)
            results = list(aligned(row))
            self.assertEqual({v["language"] for v in results}, {row["language"],row["alternate"]})
            self.assertTrue(all(v["source"] == source.key for v in results))
        with self.assertRaises(ValueError):
            load_book(["a"],"en","Prose",2)


    def test_layout_matrix(self):
        from collections import Counter
        counts = Counter()
        for story in corpus():
            expected = {"WITNESS", "REPORTER"} if story.format == "Dialogue Drama" else set()
            for mode in ("Auto", format_name(story.format), story.format):
                lines, speakers = [], set()
                for _, body in story.parts:
                    spans = parse(body, mode)[1]
                    self.assertTrue(spans)
                    lines.extend(body[p.start:p.end] for p in spans)
                    speakers.update(p.speaker for p in spans if p.speaker)
                self.assertEqual(tuple(lines), story.beats)
                self.assertEqual(speakers, expected)
                counts[story.language, story.format] += 1
        self.assertEqual(len(counts),36)
        self.assertEqual(set(counts.values()),{15})
