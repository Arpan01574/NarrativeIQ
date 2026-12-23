"""Contrast pairs for the editor's evidence, including missing evidence."""
from unittest import TestCase
from src.core import intelligence, vault


class StoryEvidence(TestCase):
    def compare(self, draft, archive=("Paul left.",)):
        db = vault.in_memory()
        self.addCleanup(db.close)

        def save(name, parts):
            return intelligence.import_parts(db, name, [(str(i),p) for i,p in enumerate(parts,1)])
        return intelligence.analyze(db, intelligence.WordingIndex(),"Draft",
                                    revisions=save("Draft",draft),scope={"Archive":save("Archive",archive)})

    def test_identity(self):
        story = self.compare(["Victor rescued Anna.","Victor is actually Mr. Neil.","Neil protected Anna."])["draft"]
        self.assertEqual(story["events"][0]["actor"],"Neil")
        self.assertEqual(story["events"][0]["surface_actor"],"Victor")
        self.assertEqual(story["aliases"][0]["revealed_in"],"2")
        self.assertTrue(story["aliases"][0]["audience_only"])
        other = self.compare(["Doctor is actually Anita.","Doctor is actually Maria."])["draft"]["aliases"]
        self.assertEqual(len(other),2)
        self.assertFalse(any(x["resolved"] for x in other))


    def test_time(self):
        death = "Kabir died in the crash."
        past = "Years earlier, Kabir betrayed Dev."
        for parts in ([death,past],[past,death]):
            story = self.compare(parts)["draft"]
            self.assertIn("earlier",[e["story_time"] for e in story["events"]])
            self.assertFalse(story["coherence"]["coherence_flags"])
        story = self.compare([death,"Kabir betrayed Dev."])["draft"]
        self.assertIn("post_loss_agency",[x["kind"] for x in story["coherence"]["coherence_flags"]])
        other = self.compare(["Meanwhile, Paul protected Rita.","In the future, Paul betrayed Dev."])["draft"]
        self.assertEqual([x["story_time"] for x in other["events"]],["concurrent","later"])


    def test_indirect(self):
        for action,state in (("surrendered","observed"), ("threatened to surrender","plan"),
                             ("never surrendered","denial"), ("surrendered","claim")):
            cue = "Rumour says " if state=="claim" else ""
            info = self.compare([f"{cue}Nina {action} her key.","Nina was denied entry."])["draft"]["indirect"]
            self.assertEqual(info["evidence"][0]["state"],state)
            self.assertEqual(len(info["hypotheses"]),int(state=="observed"))


    def test_responsibility(self):
        for action,direction in (("Fred rescued Sam.","preserved"), ("Sam rescued Fred.","reversed")):
            result = self.compare(["Eva betrayed Joan.","Joan rescued Eva."],["Sam betrayed Fred.",action])
            item = result["ranked"][0]["plot_comparison"]["cast"]["responsibility"][-1]
            self.assertEqual(item["beneficiary"],"Eva")
            self.assertEqual(item["direction"],direction)
            self.assertEqual(item["draft"]["part"],item["archive"]["part"])


    def test_history(self):
        story = self.compare(["Anna rescued Carl.","Anna betrayed Carl.","Fred rescued Sara.",
                              "Carl forgave Anna."])["draft"]
        histories = {tuple(row["pair"]):row["changes"] for row in story["relationship_history"]}
        self.assertEqual(len(histories),2)
        self.assertEqual([r["action"] for r in histories["Anna","Carl"]],["protection","betrayal","reconciliation"])


    def test_knowledge(self):
        story = self.compare(["Eva did not know the password.","John did not know the password.",
                              "Carl privately told Eva the password.","Eva used the password.",
                              "John used the password.","Sara overheard the password.",
                              "Anna lied to Sara about the owner."])["draft"]
        self.assertEqual([e["character"] for e in story["fact_history"]["checks"]],["John"])
        self.assertEqual(story["fact_history"]["updates"][-1]["state"],"deception")


    def test_obligation(self):
        parts = ["Leela promised to protect Sara.","Sara was jailed.","Leela gave up her job.","Sara was released."]
        case = self.compare(parts)["draft"]["reasoning"]["motives"][0]
        self.assertEqual((case["setup"]["part"],case["result"]["part"]),("1","4"))
        self.assertTrue(case["alternative"])
        self.assertFalse(self.compare(parts[1:])["draft"]["reasoning"]["motives"])

    def test_consequence(self):
        steps = ["Anna handed the key to Simon.","Simon used the key to unlock the gate.",
                 "Tara escaped through the gate."]
        filler = ["Rain fell."]*8
        def evidence(parts):
            return self.compare(parts)["draft"]["reasoning"]
        chain = evidence([steps[0],*filler,*steps[1:]])
        self.assertEqual(chain["dependencies"][0]["later"]["part"],"11")
        self.assertEqual(chain["major"][0]["part"],"1")
        for start in ("Simon handed the key to Anna.","Anna never handed the key to Simon."):
            self.assertFalse(evidence([start,*steps[1:]])["dependencies"])
        self.assertFalse(evidence(steps[::2])["dependencies"])
        self.assertFalse(evidence(steps[:1])["major"])
        self.assertEqual([s["part"] for s in evidence(["Rita arrived.","Rita refused the inheritance."])["major"]],["2"])

    def test_choice(self):
        for action,label in [("refused the fortune.","declined"),("gave the fortune to Ruth.","transferred")]:
            report = self.compare(["Rita rescued Carl.","Rita took the fortune."],
                                  ["Ruby rescued Fred.","Ruby "+action])
            fork = report["ranked"][0]["plot_comparison"]["divergence"]
            self.assertEqual([s["part"] for s in fork["shared"]],["1","1"])
            self.assertEqual(fork["ending"][1]["action"],label)


    def test_frequencies(self):
        db = vault.in_memory()
        self.addCleanup(db.close)
        def add(name, lines):
            return intelligence.import_parts(db,name,[(str(i),s) for i,s in enumerate(lines)])
        premise = "Lena concealed her identity. Paul rejected Lena."
        payoff = "Lena rescued Paul. Paul betrayed Lena. Lena forgave Paul."
        scope = {str(i):add(str(i),[premise]*3) for i in range(6)}
        scope["Conclusion"] = add("Conclusion",[premise,payoff])
        result = intelligence.analyze(db,intelligence.WordingIndex(),"Draft",
                                      revisions=add("Draft",[premise,payoff]),scope=scope)
        self.assertEqual(result["originality"]["action_works"]["rejection"],7)
        self.assertEqual(result["originality"]["action_works"]["betrayal"],1)
        self.assertEqual(result["ranked"][0]["work"],"Conclusion")
        self.assertTrue(result["ranked"][0]["review_reason"])
        self.assertFalse(any(r["review_reason"] for r in result["ranked"][1:]))


    def test_confidence(self):
        def explain(a,b):
            return self.compare(a,b)["ranked"][0]["interpretation"]
        sparse = explain(["The sun was red."],["The sun was red."])
        self.assertEqual(sparse["label"],"Uncertain")
        self.assertIsNone(sparse["decision"])
        self.assertTrue(explain(["Rita took the estate."],["Anna refused the estate."])["conflicts"])
        self.assertTrue(explain(["Eva betrayed Joan.","Joan rescued Eva."],
                                ["Sam betrayed Fred.","Sam rescued Fred."])["conflicts"])
        self.assertEqual(explain(["He was arrested.","She signed.","He was freed."],
                                 ["He was accused.","He surrendered.","She was released."])["label"],
                         "Supported parallel")


    def test_continuity(self):
        from src.core.editorial_review import preview
        lines = ["Mona broke her leg.","Rita kept the only letter.","Mona ran home.",
                 "No one can enter the tower.","Rita entered the tower."]+["The tide turned."]*14+["Nina read the letter."]
        result = self.compare(lines)
        flags = result["draft"]["coherence"]["coherence_flags"]
        self.assertEqual({i["kind"] for i in flags},{"running_check","exception_check"})
        source = result["draft"]["continuity"]["objects"]
        letter = next(i["source"] for i in source if i["name"]=="letter")
        option = dict(draft=letter,archive=dict(quote="The letter."),kind="sequence")
        for suffix,errors in (("",1),(" Rita recovered a copy of the letter.",0)):
            change = preview(result,option,"Rita destroyed the letter."+suffix)["edit_review"]
            self.assertEqual(change["new_conflicts"],errors)
            self.assertEqual(change["removed_conflicts"],0)
            self.assertEqual(change["parts_checked"],20)

    def test_explanations(self):
        lines = ["Mina claimed to be at the bank at 7pm.","Mina was seen at the port at 7pm.",
                 "Fred promised to protect Mona.","Fred betrayed Mona.","Nina did not know the password.",
                 "Nina used the password.","Flashback, Fred betrayed Mona."]
        issues = self.compare(lines)["draft"]["coherence"]["coherence_flags"]
        self.assertEqual({x["kind"] for x in issues},{"alibi_check","betrayal_check","unexplained_knowledge"})
        self.assertTrue(all(x["earlier_source"] and x["later_source"] and x["message"] for x in issues))
