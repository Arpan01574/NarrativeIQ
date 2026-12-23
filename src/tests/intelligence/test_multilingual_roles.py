import unittest
from contextlib import closing

from src.core import decision_chain, narrative, intelligence, story_structure, vault


class Participants(unittest.TestCase):
    def test_profile_versions_and_alternate_parsing(self):
        from unittest.mock import patch
        with closing(vault.in_memory()) as db:
            intelligence._ensure_cache(db)
            parts = [("1","Asha protected Dev.")]
            a, b = [intelligence.import_parts(db, "Same", parts, "en", fmt)
                    for fmt in ("Prose","Screenplay")]
            self.assertNotEqual(a, b)
            left, right = intelligence.WordingIndex(), intelligence.WordingIndex()
            right.collection = "alternative-encoder"
            for index in (left, right):
                intelligence.profile(db, index, "Same", a, 4)
            for version in ("v1", "v1", "v2"):
                with patch("src.core.narrative.english_pipeline_version",return_value=version):
                    intelligence._reference_patterns(db, "Same", a, 0)
            self.assertEqual(db.execute("select count(*) from catalogue_patterns").fetchone()[0],2)
            self.assertEqual(db.execute("select count(*) from analysis_profile").fetchone()[0],8)

    def test_action_hints_are_separate_from_source(self):
        from src.core import story_search, catalogue_ranking
        original = "A bachaaya. B ne dhamkee di. A ने धोखा दिया।"
        cues = story_search.cue_sequence([original])
        self.assertEqual(cues, ["protect", "threat", "betray"])
        other = story_search.cue_sequence(["He protected. She threatened. He betrayed."])
        self.assertEqual(catalogue_ranking.action_agreement(cues, other), 1.)
        self.assertEqual(catalogue_ranking.action_agreement(cues[:2], other), 0.)
        self.assertEqual(story_search.cue_sequence(["B ne nhi bachaya."]), [])
        self.assertIn("bachaaya", original)

    def test_distant_key_requires_assignment_use_and_a_matching_exit(self):
        from src.core.scene_evidence import decisions
        def trace(*lines):
            return decisions([dict(quote=t, start=i*100, end=i*100+len(t), passage=i)
                              for i,t in enumerate(lines)])["dependencies"]
        for first, use, escape in (
                ("अदा ने राज को चाबी दी", "राज ने चाबी से दरवाजा खोला", "नील दरवाजे से निकला"),
                ("अदाने राजला किल्ली दिली", "राजने किल्लीने दरवाजा उघडला", "नील दारातून निसटला"),
                ("Ada handed the key to Raj", "Raj used the key to open the gate", "Neel fled through the gate")):
            link, = trace(first, "Rain.", "Someone coughed.", use, escape)
            self.assertEqual([link[k]["start"] for k in ("earlier", "bridge", "later")], [0,300,400])
            self.assertFalse(trace(use, first, escape))
            self.assertFalse(trace("A witness claimed "+first, use, escape))
            self.assertFalse(trace(first, use, "Neel fled through the tunnel"))
        self.assertFalse(trace(first, use, "Ira locked the gate", escape))
        self.assertFalse(trace(first, "Raj gave the key to Ada", use, escape))

    def test_changed_aim_is_cited_even_after_renaming(self):
        def event(name, action):
            return dict(actor=name, source={"quote": f"{name} lied to {action} the guard."})
        def assess(action):
            return decision_chain.assess({"pairs": [(0, 0)]}, ({}, None), ({}, None),
                                         [event("Ada", "save")], [event("Tim", action)], {"contrary": []})
        self.assertFalse(assess("protect")["cautions"])
        change, = assess("hurt")["intention_changes"]
        self.assertIn("Tim lied", change["archive"]["quote"])
        self.assertEqual(change["purposes"], ["protect", "harm"])

    def test_controlled_roles(self):
        cases = [
            ("Asha protected Dev.", "Asha", "Dev"),
            ("Dev was protected by Asha.", "Asha", "Dev"),
            ("रीमा जी ने श्री कबीर को धोखा दिया।", "रीमा", "कबीर"),
            ("मीरा ने रवि को बचाया।", "मीरा", "रवि"),
            ("मीराने सोहमला वाचवले.", "मीरा", "सोहम"),
            ("नीलने मीराला धमकी दिली.", "नील", "मीरा"),
            ("Sana ji ne Shri Kunal ko dhamkee di.", "Sana", "Kunal"),
            ("Ira ne Nikhil ko bachaya.", "Ira", "Nikhil"),
        ]
        for text, actor, target in cases:
            with self.subTest(text=text):
                events = list(narrative.rule_events(dict(quote=text, start=0)))
                self.assertEqual([(e["actor"], e["affected"]) for e in events], [(actor, target)])
                self.assertTrue(all(text[e["source"]["start"]:e["source"]["end"]] == e["source"]["quote"]
                                    for e in events))

    def test_pronoun_is_not_a_named_actor(self):
        for text in ("She protected Dev.", "Usne ne Ravi ko dhamki di.", "उसने रवि को बचाया।"):
            event = next(narrative.rule_events(dict(quote=text, start=0)))
            self.assertIsNone(event["actor"])

    def test_uncertain_identification_never_merges(self):
        with closing(vault.in_memory()) as db:
            parts = [("1","Rita urf Ritu? Mira urf मीरा. Kiran urf Kiru."),
                     ("2","Kishan urf Kiru. मीरा ने रवि को बचाया।")]
            ids = intelligence.import_parts(db, "Names", parts, "mixed")
            story = narrative.extract("Names", ids, db)
            self.assertEqual([(a["name"],a["alias"]) for a in story["aliases"] if a["resolved"]],
                             [("Mira","मीरा")])
            self.assertEqual(story["events"][-1]["actor"], "Mira")
            self.assertIn("Mira",story_structure.role_history(story)[0])
