"""Check frozen reference sets, annotation packets and evaluation workflows."""

import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.core import audience, intelligence, scene_comparison, story_search, vault
from src.scripts.benchmarks import character_benchmark, editorial_benchmark, full_work_retrieval
from src.scripts.studies import recommendation_ratings
from src.scripts.verification import verify_handoff

ROOT = Path(__file__).resolve().parents[3]


class HandoffWorkflows(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.db = vault.connect(self.folder)
        self.addCleanup(self.db.close)
        self.index = intelligence.WordingIndex()

    def test_raw_overlap_and_genre_reranking(self):
        parts = [("1", "Mira protected Ravi. Mira betrayed Ravi.")]
        for work, genre in (("Draft", "romance"), ("A-untagged", ""), ("Z-tagged", "romance")):
            intelligence.import_parts(self.db, work, parts, genre=genre)
        report = intelligence.analyze(self.db, self.index, "Draft", 2)
        tagged, plain = report["ranked"]
        self.assertEqual(tagged["work"], "Z-tagged")
        self.assertEqual(tagged["event_overlap"], plain["event_overlap"])
        self.assertGreater(tagged["ranking_score"], plain["ranking_score"])

    def test_stable_title_sentence_offsets_and_roles(self):
        parts = [("1", "Mira is Ravi's mentor. Mira feared the dark.\n\nMira protected Ravi.")]
        revs = intelligence.import_parts(self.db, "Original", parts, external_id="draft-1")
        self.assertEqual(intelligence.import_parts(self.db, "New title", parts, external_id="draft-1"), revs)
        intelligence.import_parts(self.db, "Reference", [("1", "Tara is Neha's mentor. Tara protected Neha.")])
        report = intelligence.analyze(self.db, self.index, "Original")
        structure = report["draft"]["structure"]
        self.assertEqual(structure["declared_relationships"][0]["type"], "mentor")
        self.assertEqual(structure["character_facts"][0]["kind"], "vulnerability")
        self.assertEqual(report["ranked"][0]["plot_comparison"]["cast"]["edge_overlap"], 1)
        hit = story_search.search_sentences(self.db, self.index, "Mira feared the dark.", revs)[0]
        self.assertEqual(hit["quote"], parts[0][1][hit["start"]:hit["end"]])
        self.assertEqual(hit["quote"], "Mira feared the dark.")

    def test_scene_readings_validate_before_persistence(self):
        revs = {}
        for work, prefix in (("Draft", "Mira"), ("Reference", "Ravi")):
            revs[work] = intelligence.import_parts(self.db, work, [("1", f"{prefix} arrived.\n\n{prefix} returned.")])
        rid = intelligence.save_run(self.db, intelligence.analyze(self.db, self.index, "Draft"))
        pids = [p["id"] for name in revs for p in vault.passages(self.db, revs[name][0])]
        chosen = dict(zip(scene_comparison.SLOTS, pids, strict=True))
        reply = dict(judgment="mixed", explanation="Both returns follow arrivals.",
                     citations=dict(zip(chosen, ["Mira arrived.", "Mira returned.", "Ravi arrived.", "Ravi returned."])))
        with patch("src.core.editorial.generate", return_value=json.dumps(reply)) as generate:
            for _ in range(2):
                scene_comparison.compare_scenes(self.db,rid,"Reference","Plot and causality",chosen,"local")
            self.assertEqual(generate.call_count, 1)
            reply["citations"]["draft_setup"] = "Absent quote."
            generate.return_value = json.dumps(reply)
            with self.assertRaises(ValueError):
                scene_comparison.compare_scenes(self.db,rid,"Reference","Emotion and pacing",chosen,"local")
        self.assertEqual(len(intelligence.export_run(self.db,rid)["ranked"][0]["scene_readings"]),1)

    def test_occupation_difference_uses_profession(self):
        for work, name, profession in (("Draft", "Mira", "doctor"), ("Similar", "Tara", "doctor"),
                                       ("Different", "Leela", "lawyer")):
            intelligence.import_parts(self.db, work, [("1", f"{name} worked as a {profession}.")])
        ranked = intelligence.analyze(self.db, self.index, "Draft", 2)["ranked"]
        differences = {r["work"]: [d["kind"] for d in r["plot_comparison"]["surface_differences"]] for r in ranked}
        self.assertNotIn("occupation", differences["Similar"])
        self.assertIn("occupation", differences["Different"])

    def test_reader_import_retries_and_rolls_back_invalid_batch(self):
        rev, = intelligence.import_parts(self.db, "Pilot", [("1", "Mira returned.")])
        def sheet(rows):
            stream = StringIO()
            writer = csv.writer(stream)
            writer.writerow(audience.READER_FIELDS)
            writer.writerows(rows)
            return stream.getvalue()
        row = [rev, "group", "week-1", "reader-a", 1, 0, "", "", 4, "", ""]
        for _ in range(2):
            audience.import_reader_episodes(self.db, sheet([row]))
        with self.assertRaises(ValueError):
            audience.import_reader_episodes(self.db, sheet([row[:3]+["reader-b"]+row[4:], row[:4]+[3]+row[5:]]))
        result, = audience.reader_outcomes(self.db)
        self.assertEqual((result["readers"], result["timed_readers"], result["mean_seconds"]), (1, 1, 0))
        self.assertIsNone(result["total_replays"])

    def test_romance_blind_packet_joins_and_gate(self):
        base = ROOT / "evaluation/fixtures/editorial-v2"
        definition = editorial_benchmark.read(base / "definition_freeze.json")
        def predict(works, searches, k, *, genres, report_dir):
            self.assertTrue(all(genre == "romance" for genre in genres.values()))
            cases = []
            for q, refs in searches:
                designated = definition["designated_pairs"][q]
                others = [r for r in refs if r != designated]
                top = ([designated] + others)[:3] if definition["queries"][q]["is_retelling"] else others[:3]
                cases.append(dict(query=q, scope=refs, ranked=[dict(work=r) for r in top]))
            return dict(cases=cases)
        folder = self.folder / "freeze"
        with patch.object(editorial_benchmark, "run", side_effect=predict):
            editorial_benchmark.freeze(base / "definition_freeze.json", folder)
        with (folder / "blind/worksheet.csv").open(encoding="utf-8", newline="") as f:
            frozen = list(csv.DictReader(f))
        with (base / "blind/worksheet.csv").open(encoding="utf-8", newline="") as f:
            self.assertEqual(list(csv.DictReader(f)), frozen)
        files = []
        for editor in ("a", "b"):
            path = self.folder / (editor + ".csv")
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(frozen[0]))
                writer.writeheader()
                for row in frozen:
                    relevant = definition["queries"][row["query"]]["is_retelling"]
                    writer.writerow(dict(row, editor=editor, grade=2 if relevant else 0, rationale="Fixture vote."))
            files.append(path)
        self.assertIsNone(editorial_benchmark.evaluate(folder, files[:1])["romance_gate"]["passed"])
        gate = editorial_benchmark.evaluate(folder, files)["romance_gate"]
        self.assertEqual((gate["positive_pairs"],gate["negative_pairs"],gate["passed"]),(12,12,True))
        self.assertEqual(verify_handoff.check_romance_packet(base, folder), frozen[0]["packet"])
        (folder / "blind/worksheet.csv").write_text("packet,query\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Worksheet rows"):
            verify_handoff.check_romance_packet(base, folder)

    def test_rating_packet_rejects_mixed_versions_even_with_identical_rows(self):
        reports = []
        for version in ("first", "second"):
            path = self.folder / f"{version}.json"
            path.write_text(json.dumps(dict(algorithm=version, model="local", ranked=[])), encoding="utf-8")
            reports.append(path)
        with self.assertRaisesRegex(ValueError, "same algorithm"):
            recommendation_ratings.prepare(reports, self.folder / "ratings")

    def test_character_coverage_requires_both_language_and_episode_distance(self):
        stories = {str(i): dict(language="English" if i == 0 else "hi",
                   episodes=[dict(part=f"Episode {n}", text="Sample.") for n in (1, 2, 9)],
                   characters=[dict(implicit_aliases=["the doctor"])], subplots=[dict(characters=["A", "B"])],
                   moved_scenes=[]) for i in range(10)}
        for story in list(stories.values())[:2]:
            story["moved_scenes"] = [dict(reference="9", draft_part="Episode 2", reference_part="Episode 9")]
        self.assertTrue(character_benchmark.dataset_coverage(stories)["minimum_met"])
        stories["1"]["moved_scenes"][0]["reference_part"] = "Episode 2"
        self.assertFalse(character_benchmark.dataset_coverage(stories)["minimum_met"])

    def test_rating_reliability_and_noise(self):
        self.assertEqual(recommendation_ratings.ordinal_alpha([[1,1,1], [5,5,5]]), 1)
        self.assertIsNone(recommendation_ratings.ordinal_alpha([[4,4,4], [4,4,4]]))
        self.assertLess(recommendation_ratings.ordinal_alpha([[1,5,5], [5,1,1]]), 0)
        parts = [("1", " ".join(["naam"]*20))]
        changed, counts = full_work_retrieval.noisy_parts(parts, "fixed")
        self.assertEqual(counts, {"tokens":20,"changed":2})
        self.assertEqual(changed[0][1].split().count("naamm"), 2)
        self.assertEqual(changed, full_work_retrieval.noisy_parts(parts, "fixed")[0])


if __name__ == "__main__":
    unittest.main()
