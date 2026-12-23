"""Protect family isolation, real manuscript layouts and blind evaluation."""
from collections import Counter
from contextlib import closing
import csv
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.core import collector, intelligence, story_cases as data, vault
from src.core.parser import INPUT_FORMATS, STORY_FORMATS, parse
from src.interface import case_browser
from src.scripts.catalogue import catalogue_metrics as metrics, materialize_archive
from src.scripts.studies import story_assessment
from src.scripts.catalogue.frozen_catalogue import json_output


def predictions(split):
    refs, drafts = data.groups(split)
    scope = sorted(r.id for r in refs.values())
    result = {}
    for q in drafts:
        target = refs[q.family].id
        candidates = [target] + [sid for sid in scope if sid != target][:4]
        result[q.id] = [dict(id=sid, flagged=False, scores=dict(similarity=.75 if q.label else .25))
                        for sid in candidates]
    return dict(references=scope, model="wording", split=split, predictions=result, fingerprint="test",
                collection="example", algorithm="fixture")


class StoryCases(unittest.TestCase):
    def test_public_choices_keep_cues_out_of_character_names(self):
        self.assertEqual(INPUT_FORMATS, ("Auto", "Screenplay", "Audio Script", "Prose",
                                         "Dialogue or Transcript", "Mixed Script"))
        text = ("शीर्षक: कमरा १३०७\r\nकड़ी: 001\r\nअध्याय: वही दरवाज़ा\r\n"
                "[SCENE BEAT 1: होटल]\r\n[SFX: घंटी]\r\nNARRATION (VO): कोई बाहर था।\r\n"
                "नूर: (धीरे) कौन है?\r\n[TO BE CONTINUED IN EPISODE 002]")
        for fmt in ("Auto", "Mixed Script", "Hybrid Serial"):
            spans = parse(text, fmt)[1]
            self.assertEqual({p.speaker for p in spans if p.speaker}, {"नूर"})
            self.assertEqual([text[p.start:p.end] for p in spans],
                             ["[SFX: घंटी]", "कोई बाहर था।", "(धीरे)", "कौन है?"])
            self.assertTrue(all(p.scene == "SCENE BEAT 1: होटल" for p in spans))
        self.assertEqual(parse(text)[0], "Mixed Script")
        audio = "[AUDIO TRACK START]\n[MUSIC: rain]\nNARRATOR:\nNight fell.\nIRA: Anyone here?"
        self.assertEqual(parse(audio)[0], "Audio Script")
        self.assertEqual([p.speaker for p in parse(audio)[1]], ["", "", "IRA"])
        for alias, public in (("Timed Vertical Screenplay", "Screenplay"), ("Vertical Screenplay", "Screenplay"),
                              ("Serialized Prose", "Prose"), ("Dialogue Drama", "Dialogue or Transcript")):
            from src.core.example import SAMPLES
            sample = SAMPLES[alias][2][0]
            self.assertEqual(parse(sample, public)[1], parse(sample, alias)[1])

    def test_script_cues_and_dialogue_after_cast_list(self):
        script = ("TITLE: Dinner\nCHARACTERS:\n- RAJ, a cook\n[SCENE START]\n"
                  "RAJ\n(aside)\nThe dinner is cold.\n[SCENE END]")
        for fmt in ("Auto", "Dialogue or Transcript"):
            _, spans = parse(script, fmt)
            self.assertEqual([(p.speaker, script[p.start:p.end]) for p in spans if p.speaker],
                             [("RAJ", "The dinner is cold.")])
        marathi = "भाग क्रमांक: १\nलॉगलाइन: तणाव\nदृश्य १\nआत. घर\nकृती: दार उघडते.\nसुनंदा\n(हळूच)\nघरी चल."
        self.assertEqual({p.speaker for p in parse(marathi)[1] if p.speaker}, {"सुनंदा"})
        timed = ("--- SCRIPT START ---\nSCENE 01\n**SOUND FX (phone):**\nA ring.\n"
                 "**IRA:**\nStart: (00:00.00) | End: (00:02.00)\nWait!\n--- SCRIPT END ---")
        spans = parse(timed, "Screenplay")[1]
        self.assertEqual([(p.speaker, p.channel) for p in spans], [("", "sound"), ("IRA", "dialogue")])
        self.assertTrue(spans[-1].timing)

    def test_balanced_families_and_genuine_parsing(self):
        cases = data.corpus()
        self.assertEqual(len(cases), 180)
        self.assertEqual(len(set(s.id for s in cases)), 180)
        self.assertEqual(set(Counter((s.language, s.format) for s in cases).values()), {5})
        self.assertEqual(len(case_browser.names()), 180)
        self.assertFalse(set(data.groups("calibration")[0]) & set(data.groups("test")[0]))
        for split in data.SPLITS:
            refs, drafts = data.groups(split)
            self.assertEqual((len(refs), len(drafts)), (18, 72))
            self.assertEqual(sum(s.language != refs[s.family].language for s in drafts), 36)
            self.assertEqual(Counter((q.family, q.language, q.format) for q in drafts if q.label),
                             Counter((q.family, q.language, q.format) for q in drafts if not q.label))
            for story in [*refs.values(), *drafts]:
                spans = [p for _, part in story.parts for p in data.parse(part, story.format)[1]]
                self.assertEqual(len(spans), 3)
                if story.format == "Timed Vertical Screenplay":
                    self.assertTrue(all(p.timing for p in spans))
                if story.format == "Dialogue Drama":
                    self.assertTrue(all(p.speaker for p in spans))
                if story.format == "Audio Fiction":
                    self.assertTrue(all(not p.speaker and p.channel == "prose" for p in spans))

    def test_manuscript_and_family_leakage_rejected(self):
        rows = json.loads(data.SOURCE.read_text(encoding="utf8"))
        rows[1]["original"] = rows[0]["original"]
        with self.assertRaisesRegex(ValueError, "Duplicate manuscript"):
            data.decode(json.dumps(rows))
        rows[1]["title"] = rows[0]["title"]
        with self.assertRaisesRegex(ValueError, "unique name"):
            data.decode(json.dumps(rows))

    def test_user_work_is_never_reclassified_as_sample(self):
        with closing(vault.in_memory()) as db:
            draft = data.groups("test")[1][0]
            base = "Sample · " + case_browser.names()[draft.id]
            intelligence.import_parts(db, base, [("1", "A different work.")], role="reference")
            first = case_browser.prepare(db, draft)
            self.assertEqual(first, case_browser.prepare(db, draft))
            self.assertNotEqual(first[0], base)
            self.assertEqual(len(first[2]), 18)
            self.assertEqual(set(intelligence.catalogue_scope(db, "")), {base})

    def test_select_language_format_and_reveal(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_string("from src.interface.case_browser import show\nshow(None, None)").run()
        self.assertFalse(app.exception)
        app.segmented_control(key="case_language").set_value("mr").run()
        self.assertEqual(app.selectbox(key="case_format").options, list(STORY_FORMATS))
        app.selectbox(key="case_format").set_value("Audio Script").run()
        self.assertFalse(app.exception)
        selector = app.selectbox(key="case_story_mr_1")
        self.assertEqual(len(selector.options), 5)
        self.assertFalse(app.get("download_button"))
        selector.select_index(0).run()
        self.assertTrue(app.get("download_button"))
        self.assertIn("NARRATOR", app.code[0].value)
        app.checkbox[0].check().run()
        self.assertTrue(any("Key decision in the reference" in c.value for c in app.caption))


class Assessment(unittest.TestCase):
    def test_calibration_denominators_and_absence(self):
        values: list[dict] = [dict(rank=1, positive=label, scores={"similarity": score})
                  for label, score in [(True, .8), (True, .7), (False, .6), (False, .2)]]
        values.append(dict(rank=None, positive=True, scores={}))
        rule = metrics.calibrate(values)
        self.assertEqual(rule, {"signal": "similarity", "threshold": .7})
        result = metrics.summary(values, rule)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (2, 0, 1))
        self.assertEqual(result["same_topic"]["top3"], 2)
        self.assertEqual(result["recall"], 2 / 3)
        with self.assertRaises(ValueError):
            metrics.calibrate(values[:1])

    def test_scope_and_score_integrity(self):
        for change in ("foreign", "missing", "nan", "duplicate"):
            batch = predictions("test")
            candidate = next(iter(batch["predictions"].values()))
            if change == "foreign":
                candidate[1]["id"] = "from development"
            if change == "missing":
                candidate.pop()
            if change == "nan":
                candidate[0]["scores"]["similarity"] = float("nan")
            if change == "duplicate":
                candidate[2] = candidate[1]
            with self.assertRaises(ValueError):
                metrics.records(batch, "wording", "test")

    def test_selection_frozen_before_test_is_read(self):
        with TemporaryDirectory() as temp, patch("builtins.print"):
            root = Path(temp)
            for split in data.SPLITS:
                json_output(root / f"wording-{split}.json", predictions(split))
            report = metrics.evaluate(root, ["wording"])
            changed = predictions("test")
            for ranked in changed["predictions"].values():
                ranked[0]["scores"]["similarity"] = .1
            json_output(root / "wording-test.json", changed)
            second = metrics.evaluate(root, ["wording"])
            self.assertEqual(report["selection"], second["selection"])
            self.assertEqual(second["test"]["wording"]["calibrated"]["tp"], 0)
            changed = predictions("calibration")
            changed["collection"] = "foreign"
            json_output(root / "wording-calibration.json", changed)
            with self.assertRaisesRegex(ValueError, "changed after selection"):
                metrics.evaluate(root, ["wording"])

    def test_reviews_are_blind_and_require_consensus(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "panel"
            story_assessment.prepare(root)
            sheet = root / "worksheet.csv"
            blank = story_assessment.assess(root, [sheet])
            self.assertEqual((blank["pairs"], blank["editors"], blank["agreement"]), (72, 0, None))
            with sheet.open(encoding="utf8", newline="") as stream:
                rows = list(csv.reader(stream))
            files = []
            for editor in ("E1", "E2"):
                path = root / f"{editor}.csv"
                rows[1][3:] = [editor, "2", "Both give up the prize."]
                rows[2][3:] = [editor, "insufficient", ""]
                with path.open("w", encoding="utf8", newline="") as stream:
                    csv.writer(stream).writerows(rows)
                files.append(path)
            result = story_assessment.assess(root, files)
            self.assertEqual((result["editors"], result["unresolved"], result["abstentions"]), (2, 71, 2))
            self.assertEqual(result["agreement"], 1)
            with self.assertRaises(ValueError):
                story_assessment.assess(root, [files[0]]*2)
            (root / "readings.md").write_text("changed", encoding="utf8")
            with self.assertRaises(ValueError):
                story_assessment.assess(root, files)

    def test_machine_assessment_is_balanced_and_blinded(self):
        trials = list(story_assessment.trial_order())
        self.assertEqual(len(trials), 36)
        self.assertEqual(sum(bool(a.label) for _, a, _ in trials), 18)
        for source, a, b in trials:
            self.assertEqual(a.family, source.family)
            self.assertEqual((a.language, a.format), (b.language, b.format))
            self.assertNotEqual(a.label, b.label)
