from unittest import TestCase
from unittest.mock import patch

from src.core import intelligence, vault, edit_locations, editorial_review


class RevisionPlan(TestCase):
    def setUp(self):
        self.db = vault.in_memory()
        self.addCleanup(self.db.close)
        self.index = intelligence.WordingIndex()

    def save(self,name,parts):
        return intelligence.import_parts(self.db,name,[(f"Episode {i}",p) for i,p in enumerate(parts,1)])

    def report(self,parts):
        scope = {name:self.save(name,parts) for name in ("One","Two")}
        return intelligence.analyze(self.db,self.index,"Story",revisions=self.save("Story",parts),scope=scope)

    def test_locations(self):
        targets = [2,5,9,14,21,28,30]
        actions = ["Ava rescued John.","John betrayed Ava.","Ava forgave John.","Ava defended Ruth.",
                   "Ruth betrayed Carl.","Carl confronted Ruth.","Ava protected Carl."]
        scenes = dict(zip(targets,actions))
        result = self.report([scenes.get(i,"A quiet night.") for i in range(1,31)])
        locations = {loc["source"]["part"]:loc for loc in result["edit_locations"]}
        rid = intelligence.save_run(self.db,result)
        ids = []
        for i in targets:
            loc = locations[f"Episode {i}"]
            self.assertEqual(set(loc["support"]),{"One","Two"})
            self.assertEqual(len(loc["suggestions"]),3)
            ids.append(loc["work"])
        with patch.object(intelligence,"generate_for_saved") as generate:
            completed = edit_locations.generate_batch(self.db,rid,ids,lambda *_:None,lambda:generate.call_count>1)
            self.assertEqual(completed,ids[:2])
        for key in ids:
            intelligence.decide(self.db,rid,key,1,"Ava kept her promise.")
        saved = intelligence.export_run(self.db,rid)
        self.assertEqual(len(saved["editorial_decisions"]),7)
        self.assertEqual({r["work"] for r in saved["editorial_decisions"]},set(ids))


    def preview(self,lines,text):
        q = self.save("Manuscript",lines)
        ref = self.save("Reference",["Martin read the news."])
        r = intelligence.analyze(self.db,self.index,"Manuscript",revisions=q,scope={"Reference":ref})
        opt = dict(draft=r["draft"]["episodes"][-1]["ending"],kind="sequence",archive={"quote":"Martin read the news."})
        return editorial_review.preview(r,opt,text)["edit_review"],r

    def test_protection(self):
        changes,report = self.preview(["Rita arrived.","Rita rescued Carl."],"Rita left town.")
        self.assertTrue(changes["protected_at_risk"][0]["closing"])
        self.assertEqual(report["protected_choices"][-1]["choice"],"Keep")

    def test_voice(self):
        for growth in (False,True):
            lines = ["Rita refused to testify.","Rita accepted responsibility." if growth else "It was noon.","Rita waited."]
            changes,r = self.preview(lines,"Rita confessed to the judge.")
            self.assertEqual(bool(changes["voice_checks"]),not growth)
            self.assertTrue(r["draft"]["profiles"]["Rita"]["limits"])

    def test_inventions(self):
        changes,_ = self.preview(["Rita waited."],"Martin had secretly injured her brother in London in 1984.")
        self.assertIn("Martin",changes["possible_new_names"])
        self.assertIn("London",changes["possible_new_names"])
        self.assertTrue({"brother","physical harm","1984"}<=set(changes["unsupported_details"]))
        future,_ = self.preview(["Rita waited."],"Rita will go to the desk.")
        self.assertNotIn("unverified backstory",future["possible_new_names"])

    def test_growth(self):
        _,r = self.preview(["Leela promised to protect Sara.","Sara was jailed.","Leela gave up her job.",
                            "Sara was released."],"Sara was released at noon.")
        advice = r["editorial_summary"]["development"][0]
        self.assertEqual([advice[k]["part"] for k in ("setup","choice","response")],["Episode 1","Episode 3","Episode 4"])
        self.assertIn("Leela",advice["advice"])


    def test_directions(self):
        target = dict(source={"quote":"Leela took the estate."},support={"Ref":{"quote":"X"}},kind="sequence")
        plans = edit_locations.directions(target)
        self.assertEqual([p["title"] for p in plans],["Refuse the inheritance","Accept on condition","Protect someone else"])
        for lang in ("hi","mr","mixed","en"):
            for kind in ("wording","sequence"):
                options = edit_locations.directions(dict(target,language=lang,kind=kind))
                self.assertEqual(len({x["suggestion"] for x in options}),3)
                self.assertTrue(all(p["draft"]==target["source"] for p in options))

    def test_clues(self):
        r = self.report(["Iris saved the letter.","There was a key.","Noah read the letter."])
        hook, = r["clue_payoffs"]
        self.assertEqual(hook["object"],"letter")
        self.assertNotEqual(hook["dilemma"],hook["twist"])
        self.assertEqual(hook["payoff"]["part"],"Episode 3")
        opt = dict(draft=hook["clue"],archive={"quote":"A letter."},kind="sequence")
        change = editorial_review.preview(r,opt,"Iris shut the door.")
        self.assertEqual(change["edit_review"]["object_dependencies"][0]["part"],"Episode 3")
        for text in ("A sudden accident interrupted them.","The new villain appeared.",
                     "Iris revealed the letter.","Iris exposed the recording."):
            self.assertTrue(editorial_review.preview(r,opt,text)["review_notes"])
        supported = editorial_review.preview(r,dict(opt,draft=hook["payoff"]),"Noah showed the letter to Iris.")
        self.assertFalse(supported["edit_review"]["new_conflicts"])


    def test_forecast(self):
        common = ["Nora betrayed Leo.","Who saw it?"]
        scope = {n:self.save(n,[f"{n} betrayed Carl.",last]) for n,last in
                 [("Anna","Carl forgave Anna."),("Paul","Carl confronted Paul."),("Duplicate",common[1])]}
        scope["Variant"] = self.save("Variant",common+["Nora died."])
        def guess(name,ending):
            ids = self.save(name,common+[ending])
            result = intelligence.analyze(self.db,self.index,name,revisions=ids,scope=scope)
            return result["engagement"]["episodes"][1]["forecast"]
        a,b = guess("Trial","Paul died."),guess("Test","Leo rescued Carl.")
        self.assertEqual(a,b)
        self.assertEqual(len(a["alternatives"]),2)
        self.assertEqual(a["works"],2)
        scope.pop("Paul")
        self.assertIsNone(guess("Sparse","Leo died."))


    def test_replacement(self):
        import json
        from src.core import editorial
        r = self.report(["Rita locked the door.","Rita returned the key."])
        rid = intelligence.save_run(self.db,r)
        raw = json.dumps(dict(replacement="Rita left the door open and hid the key.",
                              check="Can she still return the key?",effect="A choice carries a cost."))
        with patch.object(editorial,"generate",return_value=raw):
            plan = intelligence.suggest_ending(self.db,rid,0,"local",replace_scene=True)
        self.assertEqual(plan["next_opening"],"Rita returned the key.")
        self.assertNotIn("locked",plan["replacement"])
        self.assertIn("edit_review",plan["preview"])
        intelligence.decide(self.db,rid,"Story",0,plan["replacement"],ending=True)
        ids = intelligence.accepted_revisions(self.db,rid,r["query_revisions"])
        update = intelligence.analyze(self.db,self.index,"Story",revisions=ids,baseline=r,scope=r["reference_scope"])
        self.assertIn("comparison",update["engagement"])
        self.assertTrue(all(update["rescan_basis"][k] for k in ("same_references","same_encoder","same_algorithm","same_mode")))
        self.assertEqual(intelligence.export_run(self.db,rid)["draft"]["episodes"][0]["ending"]["quote"],
                         "Rita locked the door.")


    def test_quality(self):
        from src.core import option_review, editorial
        r = self.report(["Rita kept the letter.","Sara read the letter."])
        source = r["draft"]["episodes"][0]["ending"]
        texts = ["Rita destroyed the letter.","Rita rescued Sara.","Rita saved Sara."]
        plans = [dict(draft=source,archive=source,kind="sequence",replacement=t,method="local") for t in texts]
        editorial_review.check_plans(r,dict(suggestions=plans))
        q = plans[0]["edit_review"]
        self.assertEqual(q["disposition"],"Repair first")
        self.assertTrue(q["tradeoff"])
        self.assertEqual(q["downstream"][0]["source"]["part"],"Episode 2")
        self.assertTrue(plans[-1]["edit_review"]["repeated_direction"])
        self.assertTrue(all(len(p["edit_review"]["rubric"])==7 for p in plans))
        with patch.object(editorial,"generate",return_value='{"position":1,"reason":"Clear choice"}'):
            self.assertFalse(option_review.judge("local",plans)["stable"])
        plans[1]["citation_valid"] = False
        with patch.object(editorial,"generate",return_value='{"position":2,"reason":"Clear choice"}'):
            verdict = option_review.judge("local",plans)
            self.assertIsNone(verdict["choice"])
            self.assertTrue(verdict["self_review"])
        with patch.object(editorial,"generate",side_effect=RuntimeError()):
            self.assertEqual(option_review.judge("local",plans)["status"],"Local judge unavailable")

    def test_distinct_choices(self):
        r = self.report(["Rita met Sara.","Sara protected Rita."])
        src = r["draft"]["episodes"][0]["ending"]
        for lines,duplicate in [(["Rita saved Sara.","Rita rescued Sara.","Rita protected Sara."],True),
                                (["Rita betrayed Sara.","Sara forgave Rita.","Rita confronted Sara."],False)]:
            plans = [dict(draft=src,archive=src,kind="sequence",replacement=s) for s in lines]
            editorial_review.check_plans(r,dict(suggestions=plans))
            self.assertEqual([p["edit_review"]["repeated_direction"] for p in plans],[duplicate]*3)


    def test_combined(self):
        parts = ["Ava betrayed Sara." if i in (2,9,28) else "Fog settled." for i in range(1,31)]
        parts[8] = "Sara confronted Ava."
        parts[27] = "Ava protected Sara."
        r = self.report(parts)
        rid = intelligence.save_run(self.db,r)
        locations = {loc["source"]["part"]:loc["work"] for loc in r["edit_locations"]}
        one,two,three = [locations[f"Episode {i}"] for i in (2,9,28)]
        with self.assertRaisesRegex(ValueError,"Overlapping"):
            edit_locations.apply_plan(self.db,rid,[(one,0,"Rain."),(one,1,"Fog.")])
        with self.assertRaisesRegex(ValueError,"Combined edits"):
            edit_locations.apply_plan(self.db,rid,[(one,0,"Ava destroyed the letter."),(three,0,"Sara read the letter.")])
        self.assertFalse(intelligence.export_run(self.db,rid)["editorial_decisions"])
        new = edit_locations.apply_plan(self.db,rid,[(one,0,"Ava kept the letter."),(two,0,"Sara waited."),
                                                     (three,0,"Sara read the letter.")])
        with self.assertRaises(ValueError):
            edit_locations.apply_plan(self.db,rid,[(one,1,"Rain.")])
        scan = intelligence.analyze(self.db,self.index,"Story",revisions=new,scope=r["reference_scope"],baseline=r)
        self.assertEqual(len(scan["query_revisions"]),30)
        self.assertEqual(intelligence.export_run(self.db,rid)["query_revisions"],r["query_revisions"])

    def test_retention(self):
        _,r = self.preview(["Rita saved Sara."],"Rita left.")
        unique = r["draft"]["events"][0]["source"]
        erased = dict(draft=dict(events=[]))
        lost = edit_locations.retention(r,erased)
        self.assertEqual((lost["fraction"],lost["unplanned"]),(0,1))
        self.assertEqual(edit_locations.retention(r,r)["fraction"],1)
        self.assertEqual(edit_locations.retention(r,erased,[edit_locations.location_id(unique)])["unplanned"],0)


    def test_errors(self):
        from src.interface.input_page import _index
        from src.core import manuscript_upload
        from io import BytesIO
        with self.assertRaisesRegex(ValueError,"valid"):
            manuscript_upload.read_uploads([BytesIO(b"bad")],True)
        with self.assertRaisesRegex(ValueError,"Empty episode"):
            self.save("Bad",["Text"," "])
        ids = self.save("Trial",["A narrow bridge."])
        with self.assertRaisesRegex(ValueError,"Library"):
            intelligence.analyze(self.db,self.index,"Trial",revisions=ids,scope={})
        def locked(_):
            raise RuntimeError("Storage folder already accessed")
        with self.assertRaisesRegex(RuntimeError,"retry"):
            _index("minilm",locked)
        self.assertEqual(self.save("Trial",["A narrow bridge."]),ids)
        self.assertEqual(self.db.execute("SELECT count(*) FROM editorial_report").fetchone()[0],0)
        ref = self.save("Book",["The pot boiled."])
        ok = intelligence.analyze(self.db,_index("wording",locked),"Trial",revisions=ids,scope={"Book":ref})
        self.assertIsNone(ok["ranked"][0]["review_reason"])
        self.assertFalse(ok["ranked"][0]["suggestions"])
